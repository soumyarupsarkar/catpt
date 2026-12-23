"""Self-contained runnable example: plug a custom layer-streamed architecture into ``catpt``.

Defines a tiny 4-block dual-stream model carrying TWO boundary tensors
(``hidden_states`` + ``aux_carry``), streams the frozen prefix one block at a
time via ``catpt.LayerStreamRunner`` (unloading each group before loading the
next), registers a custom ``BoundaryHarvester`` and ``TailPlugin`` with zero
edits to ``catpt`` core, and runs end-to-end on CPU in ~1 second:
    plan -> harvest (2-slot layer stream) -> load_tail -> verify_parity -> train -> save_peft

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

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

import catpt
from catpt.adapter import StandardPEFTProfile, load_peft_adapter, save_peft_adapter
from catpt.cache import BoundaryCache
from catpt.spec import BoundarySample, BoundarySpec, PlanReport, TensorSpec
from catpt.streaming import LayerStreamRunner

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


def _load_prefix_tensors(ckpt_path: Path, prefix: str) -> dict[str, torch.Tensor]:
    """Read ONLY keys matching ``prefix`` from safetensors without loading the full model."""
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(prefix):
                out[k[len(prefix):]] = f.get_tensor(k)
    return out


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
        self.lora_r = int(r)
        self.lora_alpha = float(alpha)
        self.scale = self.lora_alpha / self.lora_r
        self.lora_A = nn.Parameter(torch.empty((self.lora_r, base.in_features), dtype=torch.bfloat16))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.lora_r), dtype=torch.bfloat16))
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

        ckpt_file = model_dir / "model.safetensors"
        self.blocks = nn.ModuleDict()
        self._loras: dict[str, LoRALinear] = {}
        for li in range(self.cut_layer, self.num_layers):
            blk = DualStreamBlock(int(cfg["hidden_size"]), int(cfg["carry_dim"])).to(torch.bfloat16)
            blk.load_state_dict(_load_prefix_tensors(ckpt_file, f"blocks.{li}."))
            for p in blk.parameters():
                p.requires_grad_(False)
            blk.proj_out = LoRALinear(blk.proj_out, self._state, self.lora_r, self.lora_alpha)
            self._loras[f"blocks.{li}.proj_out"] = blk.proj_out
            self.blocks[str(li)] = blk
        self.head = nn.Linear(int(cfg["hidden_size"]), int(cfg["vocab_size"]), bias=False).to(torch.bfloat16)
        self.head.load_state_dict(_load_prefix_tensors(ckpt_file, "head."))
        self.head.weight.requires_grad_(False)

    def is_adapter_enabled(self) -> bool:
        return bool(self._state["enabled"])

    def set_adapter_enabled(self, enabled: bool) -> None:
        self._state["enabled"] = bool(enabled)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward_sample(self, sample: BoundarySample, *, logit_indices: torch.Tensor | None = None) -> torch.Tensor:
        if sample.spec is not None and sample.spec.spec_sha256() != self.spec.spec_sha256():
            raise ValueError(
                f"BoundarySpec mismatch on sample {sample.sample_id!r}: "
                f"sample cut_layer={sample.spec.cut_layer} != tail cut_layer={self.cut_layer}"
            )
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
        if info.cut_layer != self.cut_layer:
            raise ValueError(f"LoRA cut_layer mismatch: got {info.cut_layer}, expected {self.cut_layer}")
        if info.r != self.lora_r:
            raise ValueError(f"LoRA rank mismatch: got {info.r}, expected {self.lora_r}")
        expected_keys = {f"{logical}.lora_{ab}" for logical in self._loras for ab in ("A", "B")}
        if set(tensors.keys()) != expected_keys:
            raise ValueError(f"LoRA key set mismatch in {adapter_dir}")
        for logical, mod in self._loras.items():
            ka, kb = f"{logical}.lora_A", f"{logical}.lora_B"
            if tuple(tensors[ka].shape) != tuple(mod.lora_A.shape) or tuple(tensors[kb].shape) != tuple(mod.lora_B.shape):
                raise ValueError(f"LoRA shape mismatch for {logical!r} in {adapter_dir}")
        with torch.no_grad():
            for logical, mod in self._loras.items():
                mod.lora_A.copy_(tensors[f"{logical}.lora_A"].to(mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(tensors[f"{logical}.lora_B"].to(mod.lora_B.device, dtype=mod.lora_B.dtype))
                mod.lora_alpha = float(info.lora_alpha)
                mod.scale = float(info.scale)
            self.lora_alpha = float(info.lora_alpha)
        return info


class DualStreamHarvester:
    """Streams frozen prefix blocks via ``LayerStreamRunner`` without holding the full model."""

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
        self,
        model_dir: str | Path,
        sequences: Iterable[dict[str, Any]],
        out_dir: str | Path,
        *,
        cut_layer: int,
        layers_per_group: int = 1,
        store_mode: str = "ram",
        **kwargs: Any,
    ) -> BoundaryCache:
        mdir = Path(model_dir)
        ckpt_file = mdir / "model.safetensors"
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        spec = make_spec(cfg, cut_layer)
        hidden, carry_dim, vocab = int(cfg["hidden_size"]), int(cfg["carry_dim"]), int(cfg["vocab_size"])
        num_layers = int(cfg["num_hidden_layers"])

        seq_list = [(str(s["id"]), torch.tensor(list(s["ids"]), dtype=torch.int32), bool(s.get("dump_logits"))) for s in sequences]
        probe_ids = {sid for sid, _, dl in seq_list if dl}

        # Stage 0: load ONLY embeddings; unload before first layer group.
        embed_holder: list[nn.Embedding | None] = [nn.Embedding(vocab, hidden).to(torch.bfloat16)]
        embed_holder[0].load_state_dict(_load_prefix_tensors(ckpt_file, "embed."))
        embed_holder[0].eval()

        def embed_fn(input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
            assert embed_holder[0] is not None
            h = embed_holder[0](input_ids.long())
            carry = torch.zeros((input_ids.shape[0], carry_dim), dtype=h.dtype)
            return {"hidden_states": h, "aux_carry": carry}

        def load_group(start: int, end: int) -> list[DualStreamBlock]:
            embed_holder[0] = None  # release embeddings before loading blocks
            blocks: list[DualStreamBlock] = []
            for li in range(start, end):
                blk = DualStreamBlock(hidden, carry_dim).to(torch.bfloat16)
                blk.load_state_dict(_load_prefix_tensors(ckpt_file, f"blocks.{li}."))
                blk.eval()
                blocks.append(blk)
            return blocks

        def forward_group(blocks: list[DualStreamBlock], state: dict[str, torch.Tensor], _ids: torch.Tensor) -> dict[str, torch.Tensor]:
            h, carry = state["hidden_states"], state["aux_carry"]
            for blk in blocks:
                h, carry = blk(h, carry)
            return {"hidden_states": h, "aux_carry": carry}

        def unload_group(blocks: list[DualStreamBlock]) -> None:
            blocks.clear()

        cache = BoundaryCache(out_dir)
        entries_by_id: dict[str, dict[str, Any]] = {}
        probe_boundaries: dict[str, tuple[torch.Tensor, dict[str, torch.Tensor]]] = {}

        def on_complete(sid: str, ids: torch.Tensor, st: dict[str, torch.Tensor]) -> None:
            if sid in probe_ids:
                probe_boundaries[sid] = (ids, st)
            else:
                entries_by_id[sid] = cache.save_sample(
                    sid,
                    {"input_ids": ids, "hidden_states": st["hidden_states"], "aux_carry": st["aux_carry"]},
                    spec=spec,
                )

        runner = LayerStreamRunner(cut_layer=cut_layer, layers_per_group=layers_per_group, store_mode=store_mode)
        runner.run(
            [(sid, ids) for sid, ids, _ in seq_list],
            embed_fn=embed_fn,
            load_group=load_group,
            forward_group=forward_group,
            unload_group=unload_group,
            on_sample_complete=on_complete,
        )

        # Stream ONLY probe sequences through remaining blocks [cut_layer..L-1] + head for reference logits.
        probe_logits: dict[str, torch.Tensor] = {}
        if probe_ids:
            p_states = {sid: dict(probe_boundaries[sid][1]) for sid in probe_ids}
            with torch.no_grad():
                for start in range(cut_layer, num_layers, layers_per_group):
                    group = load_group(start, min(num_layers, start + layers_per_group))
                    for sid in probe_ids:
                        p_states[sid] = forward_group(group, p_states[sid], probe_boundaries[sid][0])
                    unload_group(group)
                head = nn.Linear(hidden, vocab, bias=False).to(torch.bfloat16)
                head.load_state_dict(_load_prefix_tensors(ckpt_file, "head."))
                for sid in probe_ids:
                    probe_logits[sid] = head(p_states[sid]["hidden_states"][-1:]).float().squeeze(0)

        for sid in probe_ids:
            ids, st = probe_boundaries[sid]
            entries_by_id[sid] = cache.save_sample(
                sid,
                {"input_ids": ids, "hidden_states": st["hidden_states"], "aux_carry": st["aux_carry"]},
                spec=spec,
                reference_logits=probe_logits[sid],
                reference_positions=torch.tensor([len(ids) - 1], dtype=torch.int32),
            )
        entries = [entries_by_id[sid] for sid, _, _ in seq_list]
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
            cache = catpt.harvest(ckpt, sequences, root / "boundary_cache", cut_layer=2, layers_per_group=1, store_mode="disk")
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
