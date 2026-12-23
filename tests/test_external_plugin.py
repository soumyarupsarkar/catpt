"""End-to-end external plugin conformance test touching ZERO ``catpt`` core source files.

Proves a third-party package can integrate a completely custom non-DeepSeek,
non-Transformers architecture (here, a 4-block gated-residual toy model carrying
TWO boundary tensors: ``hidden_states`` + ``aux_carry``) with its own custom
``BoundarySpec``, custom ``AdapterProfile``, custom ``BoundaryHarvester``, and
custom ``TailPlugin`` via ``catpt.register_harvester`` / ``catpt.register_tail``
and pass ``catpt.testing.assert_plugin_conformance`` end-to-end.
"""

from __future__ import annotations

from collections.abc import Iterable
import json
import math
from pathlib import Path
from typing import Any, Mapping

from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

import catpt
from catpt.adapter import StandardPEFTProfile, load_peft_adapter, save_peft_adapter
from catpt.cache import BoundaryCache
from catpt.spec import BoundarySample, BoundarySpec, PlanReport, TensorSpec
from catpt.testing import assert_plugin_conformance

TOY_MODEL_TYPE = "toy_dual_stream_lm"
TOY_SCHEMA_ID = "external.toy_dual_stream.v1"


# ---------------------------------------------------------------------------
# 1. External custom architecture (completely unknown to catpt core)
# ---------------------------------------------------------------------------


class _ToyDualStreamBlock(nn.Module):
    def __init__(self, hidden: int, carry_dim: int) -> None:
        super().__init__()
        self.proj_in = nn.Linear(hidden, hidden, bias=False)
        self.proj_out = nn.Linear(hidden, hidden, bias=False)
        self.carry_proj = nn.Linear(hidden, carry_dim, bias=False)
        self.carry_mix = nn.Linear(carry_dim, hidden, bias=False)

    def forward(self, h: torch.Tensor, carry: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Simple causal running mean over carry + gated residual MLP
        new_carry = 0.5 * carry + 0.5 * torch.tanh(self.carry_proj(h))
        # Causal prefix average along sequence axis so positions interact causally
        t = new_carry.shape[0]
        csum = torch.cumsum(new_carry, dim=0)
        denom = torch.arange(1, t + 1, device=h.device, dtype=new_carry.dtype).unsqueeze(-1)
        causal_carry = csum / denom
        y = self.proj_out(F.silu(self.proj_in(h))) + self.carry_mix(causal_carry)
        return h + y, new_carry


class _ToyFullModel(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, carry_dim: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.blocks = nn.ModuleList([_ToyDualStreamBlock(hidden, carry_dim) for _ in range(num_layers)])
        self.head = nn.Linear(hidden, vocab, bias=False)
        self.carry_dim = carry_dim

    def forward_with_cut(
        self, input_ids: torch.Tensor, cut_layer: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.embed(input_ids.long())
        carry = torch.zeros((input_ids.shape[0], self.carry_dim), dtype=h.dtype, device=h.device)
        b_h = b_carry = None
        for idx, blk in enumerate(self.blocks):
            if idx == cut_layer:
                b_h, b_carry = h.clone(), carry.clone()
            h, carry = blk(h, carry)
        assert b_h is not None and b_carry is not None
        logits = self.head(h).float()
        return b_h, b_carry, logits


def _save_toy_checkpoint(out_dir: Path, *, num_layers: int = 4, hidden: int = 32, carry_dim: int = 16, vocab: int = 64) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(123)
    m = _ToyFullModel(vocab=vocab, hidden=hidden, carry_dim=carry_dim, num_layers=num_layers).to(torch.bfloat16)
    cfg = {
        "model_type": TOY_MODEL_TYPE,
        "architectures": ["ToyDualStreamForCausalLM"],
        "num_hidden_layers": num_layers,
        "hidden_size": hidden,
        "carry_dim": carry_dim,
        "vocab_size": vocab,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file({k: v.detach().cpu().contiguous() for k, v in m.state_dict().items()}, str(out_dir / "model.safetensors"))
    return out_dir


def _toy_spec(cfg: Mapping[str, Any], cut_layer: int) -> BoundarySpec:
    return BoundarySpec(
        schema_id=TOY_SCHEMA_ID,
        schema_version=1,
        model_family=TOY_MODEL_TYPE,
        cut_layer=int(cut_layer),
        execution_site=f"block:{int(cut_layer)}:input",
        numerical_profile={"dtype": "BF16", "carry_mode": "causal_ema"},
        tensors={
            "input_ids": TensorSpec("I32", 1, ("T",)),
            "hidden_states": TensorSpec("BF16", 2, ("T", int(cfg["hidden_size"]))),
            "aux_carry": TensorSpec("BF16", 2, ("T", int(cfg["carry_dim"]))),
        },
        prefix_invariant=True,
    )


# ---------------------------------------------------------------------------
# 2. External AdapterProfile + LoRA wrapper + TailModel + TailPlugin + Harvester
# ---------------------------------------------------------------------------


TOY_ADAPTER_PROFILE = StandardPEFTProfile(
    name="toy_dual_stream_peft",
    layer_prefix="blocks",
    allowed_dtypes=("BF16",),
)


class _ToyLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, state: dict[str, bool], r: int, alpha: float) -> None:
        super().__init__()
        self.register_buffer("weight", base.weight.detach().contiguous(), persistent=False)
        self._state = state
        self.lora_r = r
        self.lora_alpha = alpha
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.bfloat16))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight)
        if self._state["enabled"]:
            y = y + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return y


class _ToyTailModel(nn.Module):
    def __init__(self, model_dir: Path, spec: BoundarySpec, *, lora_r: int = 4, lora_alpha: float = 8.0) -> None:
        super().__init__()
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.spec = spec
        self.cut_layer = spec.cut_layer
        self.num_layers = int(cfg["num_hidden_layers"])
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.supports_ep = False
        self.adapter_profile = TOY_ADAPTER_PROFILE
        self._state = {"enabled": True}

        sd = load_file(str(model_dir / "model.safetensors"), device="cpu")
        self.blocks = nn.ModuleDict()
        self._lora_mods: dict[str, _ToyLoRALinear] = {}
        for li in range(self.cut_layer, self.num_layers):
            blk = _ToyDualStreamBlock(int(cfg["hidden_size"]), int(cfg["carry_dim"])).to(torch.bfloat16)
            blk_sd = {k[len(f"blocks.{li}."):]: v for k, v in sd.items() if k.startswith(f"blocks.{li}.")}
            blk.load_state_dict(blk_sd)
            for p in blk.parameters():
                p.requires_grad_(False)
            blk.proj_out = _ToyLoRALinear(blk.proj_out, self._state, self.lora_r, self.lora_alpha)
            self._lora_mods[f"blocks.{li}.proj_out"] = blk.proj_out
            self.blocks[str(li)] = blk
        self.head = nn.Linear(int(cfg["hidden_size"]), int(cfg["vocab_size"]), bias=False).to(torch.bfloat16)
        self.head.weight.data.copy_(sd["head.weight"])
        self.head.weight.requires_grad_(False)

    def is_adapter_enabled(self) -> bool:
        return bool(self._state["enabled"])

    def set_adapter_enabled(self, enabled: bool) -> None:
        self._state["enabled"] = bool(enabled)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward_sample(
        self, sample: BoundarySample, *, logit_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        self.spec.validate_tensors(sample.all_boundary_tensors(), source=sample.sample_id)
        h = sample.tensors["hidden_states"].to(torch.bfloat16)
        carry = sample.tensors["aux_carry"].to(torch.bfloat16)
        if torch.is_grad_enabled() and not h.requires_grad:
            h = h.detach().requires_grad_(True)
        for li in range(self.cut_layer, self.num_layers):
            h, carry = self.blocks[str(li)](h, carry)
        if logit_indices is not None:
            h = h.index_select(0, logit_indices.long())
        return self.head(h).float()

    def save_peft(self, out_dir: str | Path, **kwargs: Any) -> Path:
        tensors: dict[str, torch.Tensor] = {}
        for logical, mod in sorted(self._lora_mods.items()):
            tensors[f"{logical}.lora_A"] = mod.lora_A.detach().to(torch.bfloat16).cpu()
            tensors[f"{logical}.lora_B"] = mod.lora_B.detach().to(torch.bfloat16).cpu()
        info = save_peft_adapter(
            out_dir,
            tensors,
            lora_r=self.lora_r,
            lora_alpha=self.lora_alpha,
            cut_layer=self.cut_layer,
            profile=self.adapter_profile,
            **kwargs,
        )
        return info.adapter_dir

    def load_peft(self, adapter_dir: str | Path, **kwargs: Any) -> Any:
        info, tensors = load_peft_adapter(adapter_dir, profile=self.adapter_profile)
        with torch.no_grad():
            for logical, mod in self._lora_mods.items():
                mod.lora_A.copy_(tensors[f"{logical}.lora_A"])
                mod.lora_B.copy_(tensors[f"{logical}.lora_B"])
        return info


class _ToyHarvester:
    name: str = "toy_dual_stream_harvester"
    version: str = "1.0.0"

    def supports_config(self, config: dict[str, Any]) -> bool:
        return config.get("model_type") == TOY_MODEL_TYPE

    def plan(self, model_dir: str | Path, *, cut_layer: int, num_tokens: int = 0, **kwargs: Any) -> PlanReport:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        n = int(cfg["num_hidden_layers"])
        valid = list(range(1, n))
        if cut_layer not in valid:
            return PlanReport(str(model_dir), TOY_MODEL_TYPE, cut_layer, False, valid, reason="out of range")
        spec = _toy_spec(cfg, cut_layer)
        bpt = 4 + (int(cfg["hidden_size"]) + int(cfg["carry_dim"])) * 2
        return PlanReport(
            model_dir=str(model_dir),
            model_family=TOY_MODEL_TYPE,
            cut_layer=cut_layer,
            valid=True,
            valid_cut_layers=valid,
            boundary_spec=spec,
            estimated_bytes_per_token=bpt,
            estimated_cache_gib=(num_tokens * bpt) / (1024**3),
            num_tokens=num_tokens,
        )

    def harvest(
        self,
        model_dir: str | Path,
        sequences: Iterable[dict[str, Any]],
        out_dir: str | Path,
        *,
        cut_layer: int,
        **kwargs: Any,
    ) -> BoundaryCache:
        mdir = Path(model_dir)
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        spec = _toy_spec(cfg, cut_layer)
        full = _ToyFullModel(
            vocab=int(cfg["vocab_size"]),
            hidden=int(cfg["hidden_size"]),
            carry_dim=int(cfg["carry_dim"]),
            num_layers=int(cfg["num_hidden_layers"]),
        ).to(torch.bfloat16)
        full.load_state_dict(load_file(str(mdir / "model.safetensors"), device="cpu"))
        full.eval()

        cache = BoundaryCache(out_dir)
        entries: list[dict[str, Any]] = []
        with torch.no_grad():
            for seq in sequences:
                sid = str(seq["id"])
                ids = torch.tensor(list(seq["ids"]), dtype=torch.int32)
                b_h, b_carry, full_logits = full.forward_with_cut(ids, cut_layer)
                ref_lg = full_logits[-1] if seq.get("dump_logits") else None
                ref_pos = torch.tensor([len(ids) - 1], dtype=torch.int32) if seq.get("dump_logits") else None
                entries.append(
                    cache.save_sample(
                        sid,
                        {"input_ids": ids, "hidden_states": b_h, "aux_carry": b_carry},
                        spec=spec,
                        reference_logits=ref_lg,
                        reference_positions=ref_pos,
                    )
                )
        cache.finalize_manifest(
            spec=spec,
            samples=entries,
            model_name=TOY_MODEL_TYPE,
            producer=f"{self.name}@{self.version}",
        )
        return cache


class _ToyTailPlugin:
    name: str = "toy_dual_stream_tail"
    version: str = "1.0.0"

    def supports_config(self, config: dict[str, Any]) -> bool:
        return config.get("model_type") == TOY_MODEL_TYPE

    def plan(self, model_dir: str | Path, *, cut_layer: int, num_tokens: int = 0, **kwargs: Any) -> PlanReport:
        return _ToyHarvester().plan(model_dir, cut_layer=cut_layer, num_tokens=num_tokens)

    def validate_spec(self, spec: BoundarySpec, config: dict[str, Any]) -> None:
        if spec.schema_id != TOY_SCHEMA_ID:
            raise ValueError(f"Unsupported schema_id {spec.schema_id!r}")

    def load_tail(self, model_dir: str | Path, *, spec: BoundarySpec, **kwargs: Any) -> _ToyTailModel:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        self.validate_spec(spec, cfg)
        return _ToyTailModel(Path(model_dir), spec, **kwargs)


def test_external_custom_architecture_plugin_conformance_and_auto_dispatch(tmp_path: Path) -> None:
    """Register a custom non-DeepSeek plugin with zero catpt edits and verify full conformance + facade API."""
    ckpt = _save_toy_checkpoint(tmp_path / "toy_ckpt", num_layers=4, hidden=32, carry_dim=16, vocab=64)
    seqs = [
        {"id": "p0", "ids": [2, 5, 11, 19, 3, 7, 13], "dump_logits": True},
        {"id": "p1", "ids": [4, 8, 12, 16, 20, 24], "dump_logits": True},
        {"id": "t0", "ids": [1, 2, 3, 4, 5, 6, 7, 8, 9]},
    ]
    harvester = _ToyHarvester()
    tail_plugin = _ToyTailPlugin()

    # 1. Direct plugin conformance test suite
    report = assert_plugin_conformance(
        harvester,
        tail_plugin,
        ckpt,
        seqs,
        cut_layer=2,
        tmp_path=tmp_path / "conf",
        tail_kwargs={"lora_r": 4, "lora_alpha": 8.0},
    )
    assert report["parity"]["top1_agreement"] == 1.0
    assert report["delta_parity"]["passed"] is True

    # 2. Runtime registration enables zero-config catpt.plan / catpt.harvest / catpt.load_tail / catpt.verify_parity!
    catpt.register_harvester(harvester)
    catpt.register_tail(tail_plugin)
    try:
        assert harvester.name in catpt.list_harvesters()
        assert tail_plugin.name in catpt.list_tails()

        plan_rep = catpt.plan(ckpt, cut_layer=2, num_tokens=22)
        assert plan_rep.valid and plan_rep.model_family == TOY_MODEL_TYPE
        assert plan_rep.boundary_spec is not None and "aux_carry" in plan_rep.boundary_spec.tensors

        cache = catpt.harvest(ckpt, seqs, tmp_path / "facade_cache", cut_layer=2)
        tail = catpt.load_tail(ckpt, cache, lora_r=4, lora_alpha=8.0)
        parity = catpt.verify_parity(tail, cache)
        assert parity.passed and parity.top1_agreement == 1.0
    finally:
        catpt.unregister_harvester(harvester.name)
        catpt.unregister_tail(tail_plugin.name)
