"""Self-contained runnable example: plug a custom architecture into ``catpt`` without editing ``catpt``.

Defines a tiny 4-block dual-stream model carrying TWO boundary tensors
(``hidden_states`` + ``aux_carry``), registers a custom ``BoundaryHarvester``
and ``TailPlugin`` at runtime, and runs the full workflow on CPU in ~1 second:
    plan -> harvest -> load_tail -> verify_parity -> 1 optimizer step -> save_peft

Run directly:
    uv run python examples/custom_plugin.py

To ship the same plugin as a third-party package, expose it via ``pyproject.toml``:

    [project.entry-points."catpt.harvesters"]
    my_engine = "my_pkg.catpt_plugin:MyHarvester"

    [project.entry-points."catpt.tails"]
    my_arch = "my_pkg.catpt_plugin:MyTailPlugin"
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import math
from pathlib import Path
import tempfile
from typing import Any

from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

import catpt
from catpt.adapter import StandardPEFTProfile, load_peft_adapter, save_peft_adapter
from catpt.cache import BoundaryCache
from catpt.spec import BoundarySample, BoundarySpec, PlanReport, TensorSpec

MODEL_TYPE = "demo_dual_stream"
SCHEMA_ID = "demo.dual_stream.v1"
ADAPTER_PROFILE = StandardPEFTProfile(name="demo_dual_stream_peft", layer_prefix="blocks", allowed_dtypes=("BF16",))


class DualStreamBlock(nn.Module):
    def __init__(self, hidden: int, carry_dim: int) -> None:
        super().__init__()
        self.proj_in = nn.Linear(hidden, hidden, bias=False)
        self.proj_out = nn.Linear(hidden, hidden, bias=False)
        self.carry_proj = nn.Linear(hidden, carry_dim, bias=False)
        self.carry_mix = nn.Linear(carry_dim, hidden, bias=False)

    def forward(self, h: torch.Tensor, carry: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        carry = 0.5 * carry + 0.5 * torch.tanh(self.carry_proj(h))
        t = carry.shape[0]
        denom = torch.arange(1, t + 1, device=h.device, dtype=carry.dtype).unsqueeze(-1)
        causal_carry = torch.cumsum(carry, dim=0) / denom
        return h + self.proj_out(F.silu(self.proj_in(h))) + self.carry_mix(causal_carry), carry


class DualStreamModel(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, carry_dim: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.blocks = nn.ModuleList([DualStreamBlock(hidden, carry_dim) for _ in range(num_layers)])
        self.head = nn.Linear(hidden, vocab, bias=False)
        self.carry_dim = carry_dim

    def forward_with_cut(self, input_ids: torch.Tensor, cut_layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.embed(input_ids.long())
        carry = torch.zeros((input_ids.shape[0], self.carry_dim), dtype=h.dtype, device=h.device)
        b_h = b_carry = None
        for idx, blk in enumerate(self.blocks):
            if idx == cut_layer:
                b_h, b_carry = h.clone(), carry.clone()
            h, carry = blk(h, carry)
        assert b_h is not None and b_carry is not None
        return b_h, b_carry, self.head(h).float()


def make_spec(cfg: Mapping[str, Any], cut_layer: int) -> BoundarySpec:
    return BoundarySpec(
        schema_id=SCHEMA_ID,
        schema_version=1,
        model_family=MODEL_TYPE,
        cut_layer=int(cut_layer),
        execution_site=f"block:{int(cut_layer)}:input",
        numerical_profile={"dtype": "BF16"},
        tensors={
            "input_ids": TensorSpec("I32", 1, ("T",)),
            "hidden_states": TensorSpec("BF16", 2, ("T", int(cfg["hidden_size"]))),
            "aux_carry": TensorSpec("BF16", 2, ("T", int(cfg["carry_dim"]))),
        },
        prefix_invariant=True,
    )


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, state: dict[str, bool], r: int, alpha: float) -> None:
        super().__init__()
        self.register_buffer("weight", base.weight.detach().contiguous(), persistent=False)
        self._state = state
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.bfloat16))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight)
        if self._state["enabled"]:
            y = y + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return y


class DualStreamTail(nn.Module):
    def __init__(self, model_dir: Path, spec: BoundarySpec, *, lora_r: int = 4, lora_alpha: float = 8.0) -> None:
        super().__init__()
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.spec = spec
        self.cut_layer = spec.cut_layer
        self.num_layers = int(cfg["num_hidden_layers"])
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.supports_ep = False
        self.adapter_profile = ADAPTER_PROFILE
        self._state = {"enabled": True}

        sd = load_file(str(model_dir / "model.safetensors"), device="cpu")
        self.blocks = nn.ModuleDict()
        self._loras: dict[str, LoRALinear] = {}
        for li in range(self.cut_layer, self.num_layers):
            blk = DualStreamBlock(int(cfg["hidden_size"]), int(cfg["carry_dim"])).to(torch.bfloat16)
            blk.load_state_dict({k[len(f"blocks.{li}."):]: v for k, v in sd.items() if k.startswith(f"blocks.{li}.")})
            for p in blk.parameters():
                p.requires_grad_(False)
            blk.proj_out = LoRALinear(blk.proj_out, self._state, self.lora_r, self.lora_alpha)
            self._loras[f"blocks.{li}.proj_out"] = blk.proj_out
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

    def forward_sample(self, sample: BoundarySample, *, logit_indices: torch.Tensor | None = None) -> torch.Tensor:
        self.spec.validate_tensors(sample.all_boundary_tensors(), source=sample.sample_id)
        h = sample.tensors["hidden_states"].to(torch.bfloat16)
        carry = sample.tensors["aux_carry"].to(torch.bfloat16)
        for li in range(self.cut_layer, self.num_layers):
            h, carry = self.blocks[str(li)](h, carry)
        if logit_indices is not None:
            h = h.index_select(0, logit_indices.long())
        return self.head(h).float()

    def save_peft(self, out_dir: str | Path, **kwargs: Any) -> Path:
        tensors = {}
        for logical, mod in sorted(self._loras.items()):
            tensors[f"{logical}.lora_A"] = mod.lora_A.detach().to(torch.bfloat16).cpu()
            tensors[f"{logical}.lora_B"] = mod.lora_B.detach().to(torch.bfloat16).cpu()
        return save_peft_adapter(
            out_dir, tensors, lora_r=self.lora_r, lora_alpha=self.lora_alpha, cut_layer=self.cut_layer, profile=self.adapter_profile, **kwargs
        ).adapter_dir

    def load_peft(self, adapter_dir: str | Path, **kwargs: Any) -> Any:
        info, tensors = load_peft_adapter(adapter_dir, profile=self.adapter_profile)
        with torch.no_grad():
            for logical, mod in self._loras.items():
                mod.lora_A.copy_(tensors[f"{logical}.lora_A"])
                mod.lora_B.copy_(tensors[f"{logical}.lora_B"])
        return info


class DualStreamHarvester:
    name, version = "demo_dual_stream_harvester", "1.0.0"

    def supports_config(self, config: dict[str, Any]) -> bool:
        return config.get("model_type") == MODEL_TYPE

    def plan(self, model_dir: str | Path, *, cut_layer: int, num_tokens: int = 0, **kwargs: Any) -> PlanReport:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        valid = list(range(1, int(cfg["num_hidden_layers"])))
        if cut_layer not in valid:
            return PlanReport(str(model_dir), MODEL_TYPE, cut_layer, False, valid, reason="cut_layer out of range")
        bpt = 4 + (int(cfg["hidden_size"]) + int(cfg["carry_dim"])) * 2
        return PlanReport(
            str(model_dir), MODEL_TYPE, cut_layer, True, valid,
            boundary_spec=make_spec(cfg, cut_layer),
            estimated_bytes_per_token=bpt,
            estimated_cache_gib=(num_tokens * bpt) / (1024**3),
            num_tokens=num_tokens,
        )

    def harvest(
        self, model_dir: str | Path, sequences: Iterable[dict[str, Any]], out_dir: str | Path, *, cut_layer: int, **kwargs: Any
    ) -> BoundaryCache:
        mdir = Path(model_dir)
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        spec = make_spec(cfg, cut_layer)
        full = DualStreamModel(cfg["vocab_size"], cfg["hidden_size"], cfg["carry_dim"], cfg["num_hidden_layers"]).to(torch.bfloat16)
        full.load_state_dict(load_file(str(mdir / "model.safetensors"), device="cpu"))
        full.eval()

        cache = BoundaryCache(out_dir)
        entries = []
        with torch.no_grad():
            for seq in sequences:
                ids = torch.tensor(list(seq["ids"]), dtype=torch.int32)
                b_h, b_carry, logits = full.forward_with_cut(ids, cut_layer)
                entries.append(
                    cache.save_sample(
                        str(seq["id"]),
                        {"input_ids": ids, "hidden_states": b_h, "aux_carry": b_carry},
                        spec=spec,
                        reference_logits=logits[-1] if seq.get("dump_logits") else None,
                        reference_positions=torch.tensor([len(ids) - 1], dtype=torch.int32) if seq.get("dump_logits") else None,
                    )
                )
        cache.finalize_manifest(spec=spec, samples=entries, model_name=MODEL_TYPE, producer=f"{self.name}@{self.version}")
        return cache


class DualStreamTailPlugin:
    name, version = "demo_dual_stream_tail", "1.0.0"

    def supports_config(self, config: dict[str, Any]) -> bool:
        return config.get("model_type") == MODEL_TYPE

    def plan(self, model_dir: str | Path, *, cut_layer: int, num_tokens: int = 0, **kwargs: Any) -> PlanReport:
        return DualStreamHarvester().plan(model_dir, cut_layer=cut_layer, num_tokens=num_tokens)

    def validate_spec(self, spec: BoundarySpec, config: dict[str, Any]) -> None:
        if spec.schema_id != SCHEMA_ID:
            raise ValueError(f"Unsupported schema_id {spec.schema_id!r}")

    def load_tail(self, model_dir: str | Path, *, spec: BoundarySpec, **kwargs: Any) -> DualStreamTail:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        self.validate_spec(spec, cfg)
        return DualStreamTail(Path(model_dir), spec, **kwargs)


def main() -> None:
    harvester = DualStreamHarvester()
    tail_plugin = DualStreamTailPlugin()
    catpt.register_harvester(harvester)
    catpt.register_tail(tail_plugin)
    try:
        with tempfile.TemporaryDirectory(prefix="catpt_custom_plugin_") as td:
            root = Path(td)
            ckpt = root / "checkpoint"
            ckpt.mkdir()
            torch.manual_seed(0)
            model = DualStreamModel().to(torch.bfloat16)
            cfg = {"model_type": MODEL_TYPE, "num_hidden_layers": 4, "hidden_size": 32, "carry_dim": 16, "vocab_size": 64}
            (ckpt / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt / "model.safetensors"))

            sequences = [
                {"id": "probe_0", "ids": [2, 5, 11, 19, 3, 7, 13], "dump_logits": True},
                {"id": "train_0", "ids": [1, 2, 3, 4, 5, 6, 7, 8, 9]},
            ]
            plan = catpt.plan(ckpt, cut_layer=2, num_tokens=16)
            cache = catpt.harvest(ckpt, sequences, root / "boundary_cache", cut_layer=2)
            tail = catpt.load_tail(ckpt, cache, lora_r=4, lora_alpha=8.0)
            parity = catpt.verify_parity(tail, cache)
            assert parity.passed

            opt = torch.optim.AdamW(tail.trainable_parameters(), lr=1e-3)
            sample = cache.load_sample("train_0")
            logits = tail.forward_sample(sample)
            loss = F.cross_entropy(logits[:-1].float(), sample.input_ids[1:].long())
            loss.backward()
            opt.step()

            peft_dir = tail.save_peft(root / "peft_adapter", overwrite=True)
            print(f"Plan valid={plan.valid} | tensors={sorted(plan.boundary_spec.tensors)}")
            print(f"Step-0 parity passed={parity.passed} (top1={parity.top1_agreement:.0%}, max_abs_diff={parity.max_abs_diff:.2e})")
            print(f"Trained 1 step (loss={loss.item():.4f}) and exported PEFT adapter -> {peft_dir.name}/")
    finally:
        catpt.unregister_harvester(harvester.name)
        catpt.unregister_tail(tail_plugin.name)


if __name__ == "__main__":
    main()
