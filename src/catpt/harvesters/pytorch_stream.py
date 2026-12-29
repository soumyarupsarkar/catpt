"""Native PyTorch layer-streamed activation harvester (zero full-trunk residency).

Streams frozen trunk layers ``0 .. cut_layer - 1`` in bounded groups of
``layers_per_group`` using ``LayerStreamRunner``'s 2-slot alternating store
(in RAM or on disk), unloading each group before loading the next.

For probe sequences marked ``dump_logits=True``, streams ONLY those probes
through the remaining frozen layers ``cut_layer .. L - 1`` + norm + lm_head in
bounded groups and writes separate ``{id}.logits.safetensors`` files for step-0
parity verification.
"""

from __future__ import annotations

from collections.abc import Iterable
import gc
import json
from pathlib import Path
from typing import Any

import torch

from .. import __version__
from ..cache import BoundaryCache, _validate_sample_id
from ..models.hf_tail import (
    HFTransformerTailPlugin,
    _ShardTensorLoader,
    _assert_no_meta_tensors,
    _build_layer_attention_mask,
    _build_meta_hf_causal_lm,
    _compute_position_embeddings,
    _get_final_norm,
    _get_rotary_emb,
    _inspect_hf_architecture,
    _layer_is_non_attention,
    _layer_uses_sliding_window,
    _materialize_module_from_shards,
    _reconstruct_rotary_embeddings,
    _run_hf_decoder_layer,
    _select_layer_position_embeddings,
    _st_dtype_to_torch,
    _validate_hf_cut_invariance,
)
from ..registry import resolve_model_dir
from ..spec import PlanReport, standard_hidden_spec, torch_dtype_to_st
from ..streaming import LayerStreamRunner


def _normalize_sequences(sequences: Iterable[dict[str, Any]]) -> list[tuple[str, torch.Tensor, bool, list[int] | None]]:
    out: list[tuple[str, torch.Tensor, bool, list[int] | None]] = []
    seen: set[str] = set()
    for item in sequences:
        sid = _validate_sample_id(str(item["id"]))
        if sid in seen:
            raise ValueError(f"Duplicate sequence id {sid!r} in harvest request")
        seen.add(sid)
        raw_ids = item["ids"]
        if isinstance(raw_ids, torch.Tensor):
            ids = raw_ids.detach().to(device="cpu", dtype=torch.int32).reshape(-1).contiguous()
        else:
            ids = torch.tensor(list(raw_ids), dtype=torch.int32)
        if ids.numel() == 0:
            raise ValueError(f"Empty token sequence for {sid!r}")
        dump_logits = bool(item.get("dump_logits", False))
        raw_pos = item.get("logit_positions")
        pos_list = [int(p) for p in raw_pos] if raw_pos is not None else None
        out.append((sid, ids, dump_logits, pos_list))
    if not out:
        raise ValueError("Cannot harvest an empty sequence list")
    return out


class _LayerGroupHandle:
    def __init__(
        self,
        layer_indices: list[int],
        layers: list[torch.nn.Module],
        rotary_emb: torch.nn.Module | None,
        hf_cfg: Any,
    ) -> None:
        self.layer_indices = layer_indices
        self.layers = layers
        self.rotary_emb = rotary_emb
        self.hf_cfg = hf_cfg


class PyTorchStreamHarvester:
    """Built-in ``catpt.harvesters`` plugin streaming HF CausalLM layers in bounded groups."""

    name: str = "pytorch_stream"
    version: str = __version__

    def supports_config(self, config: dict[str, Any]) -> bool:
        return HFTransformerTailPlugin().supports_config(config)

    def plan(
        self,
        model_dir: str | Path,
        *,
        cut_layer: int,
        num_tokens: int = 0,
        layers_per_group: int = 4,
        dtype: str = "BF16",
        trust_remote_code: bool = False,
        **kwargs: Any,
    ) -> PlanReport:
        rep = HFTransformerTailPlugin().plan(
            model_dir,
            cut_layer=cut_layer,
            num_tokens=num_tokens,
            dtype=dtype,
            trust_remote_code=bool(trust_remote_code),
        )
        if rep.valid:
            n_groups = (int(cut_layer) + max(1, int(layers_per_group)) - 1) // max(1, int(layers_per_group))
            est_io = 2 * n_groups * int(num_tokens) * rep.estimated_bytes_per_token / (1024**3)
            rep.extra["harvester"] = self.name
            rep.extra["layers_per_group"] = int(layers_per_group)
            rep.extra["num_trunk_groups"] = n_groups
            rep.extra["estimated_intermediate_io_gib"] = round(est_io, 3)
        return rep

    def harvest(
        self,
        model_dir: str | Path,
        sequences: Iterable[dict[str, Any]],
        out_dir: str | Path,
        *,
        cut_layer: int,
        layers_per_group: int = 4,
        store_mode: str = "ram",
        spill_dir: str | Path | None = None,
        device: str | torch.device = "cpu",
        dtype: str | torch.dtype = "BF16",
        model_name: str | None = None,
        provenance: dict[str, Any] | None = None,
        run_fingerprint: str | None = None,
        overwrite: bool = False,
        trust_remote_code: bool = False,
        **kwargs: Any,
    ) -> BoundaryCache:
        """Harvest frozen trunk ``0 .. cut_layer - 1`` activations into a canonical `.safetensors` cache."""
        mdir = resolve_model_dir(model_dir)
        raw_cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        arch = _inspect_hf_architecture(raw_cfg)
        _validate_hf_cut_invariance(arch, int(cut_layer))
        non_attn_types = tuple(arch["non_attention_layer_types"])
        final_norm_attr = str(arch["final_norm_attr"])
        trust_rc = bool(trust_remote_code)

        if isinstance(dtype, str):
            torch_dtype = _st_dtype_to_torch(dtype)
            dtype_str = dtype
        else:
            torch_dtype = dtype
            dtype_str = torch_dtype_to_st(dtype)
        dev = torch.device(device)

        spec = standard_hidden_spec(
            cut_layer=int(cut_layer),
            hidden_size=arch["hidden_size"],
            dtype=dtype_str,
            model_family="hf_causal_lm",
            quantization="none",
            extra_numerical={"model_type": arch["model_type"]},
        )

        norm_seqs = _normalize_sequences(sequences)
        runner_seqs = [(sid, ids) for sid, ids, _, _ in norm_seqs]
        probe_meta = {sid: (dl, pos) for sid, _, dl, pos in norm_seqs if dl}

        cache = BoundaryCache(out_dir)
        if cache.manifest_path.is_file() and not overwrite:
            raise FileExistsError(
                f"BoundaryCache at {out_dir} already has a finalized manifest.json; "
                "pass overwrite=True or harvest into a fresh directory"
            )
        probe_boundaries: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        entries_by_id: dict[str, dict[str, Any]] = {}

        with _ShardTensorLoader(mdir) as loader:
            # Stage 0: load ONLY embed_tokens (kept ONLY in embed_holder so clearing releases it completely!).
            _, meta_embed_model = _build_meta_hf_causal_lm(mdir, trust_remote_code=trust_rc)
            embed_holder: list[torch.nn.Module | None] = [meta_embed_model.model.embed_tokens]
            embed_scale = float(getattr(meta_embed_model.model, "embed_scale", 1.0) or 1.0)
            del meta_embed_model
            assert embed_holder[0] is not None
            _materialize_module_from_shards(
                embed_holder[0], "model.embed_tokens", loader, device=dev, dtype=torch_dtype
            )
            embed_holder[0].eval()
            _assert_no_meta_tensors(embed_holder[0], context="PyTorchStreamHarvester(embed_tokens)")

            def embed_fn(input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
                mod = embed_holder[0]
                assert mod is not None
                ids_dev = input_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
                h = mod(ids_dev).squeeze(0)
                if embed_scale != 1.0:
                    h = h * embed_scale
                return {"hidden_states": h.to(dtype=torch_dtype)}

            def load_group(start: int, end: int) -> _LayerGroupHandle:
                # Unload embed_tokens right before loading the first trunk group.
                if embed_holder[0] is not None:
                    embed_holder[0] = None
                    gc.collect()
                    if dev.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                g_cfg, meta_m = _build_meta_hf_causal_lm(mdir, trust_remote_code=trust_rc)
                group_indices = list(range(start, end))
                group_layers: list[torch.nn.Module] = [meta_m.model.layers[i] for i in group_indices]
                rot = _get_rotary_emb(meta_m.model)
                del meta_m

                holder = torch.nn.Module()
                holder.layers = torch.nn.ModuleList(group_layers)
                if rot is not None:
                    holder.rotary_emb = rot
                for idx, ly in zip(group_indices, group_layers):
                    _materialize_module_from_shards(
                        ly, f"model.layers.{idx}", loader, device=dev, dtype=torch_dtype
                    )
                _reconstruct_rotary_embeddings(g_cfg, holder, device=dev)
                holder.eval()
                _assert_no_meta_tensors(holder, context=f"PyTorchStreamHarvester(layers[{start}:{end}])")
                return _LayerGroupHandle(
                    layer_indices=group_indices,
                    layers=list(holder.layers),
                    rotary_emb=getattr(holder, "rotary_emb", None),
                    hf_cfg=g_cfg,
                )

            def forward_group(
                handle: _LayerGroupHandle,
                state: dict[str, torch.Tensor],
                input_ids: torch.Tensor,
            ) -> dict[str, torch.Tensor]:
                h = state["hidden_states"].to(device=dev, dtype=torch_dtype).unsqueeze(0)
                t = int(h.shape[1])
                pos = torch.arange(t, dtype=torch.long, device=dev).unsqueeze(0)
                pe = _compute_position_embeddings(handle.rotary_emb, h, pos)
                mask_cache: dict[tuple[bool, int | None], torch.Tensor | None] = {}
                for li, ly in zip(handle.layer_indices, handle.layers):
                    is_non_attn = _layer_is_non_attention(handle.hf_cfg, li, non_attn_types)
                    sw_key = None if is_non_attn else _layer_uses_sliding_window(handle.hf_cfg, li)
                    cache_key = (is_non_attn, sw_key)
                    if cache_key not in mask_cache:
                        mask_cache[cache_key] = _build_layer_attention_mask(
                            handle.hf_cfg,
                            li,
                            t,
                            dtype=torch_dtype,
                            device=dev,
                            non_attention_layer_types=non_attn_types,
                        )
                    layer_pe = _select_layer_position_embeddings(pe, handle.hf_cfg, li)
                    h = _run_hf_decoder_layer(
                        ly,
                        h,
                        position_ids=pos,
                        position_embeddings=layer_pe,
                        attention_mask=mask_cache[cache_key],
                    )
                return {"hidden_states": h.squeeze(0).to(dtype=torch_dtype)}

            def unload_group(handle: _LayerGroupHandle) -> None:
                handle.layers.clear()
                handle.rotary_emb = None

            def on_complete(sid: str, ids: torch.Tensor, final_state: dict[str, torch.Tensor]) -> None:
                ids_cpu = ids.detach().to("cpu", dtype=torch.int32).contiguous()
                h_cpu = final_state["hidden_states"].detach().to("cpu", dtype=torch_dtype).contiguous()
                if sid in probe_meta:
                    probe_boundaries[sid] = (ids_cpu, h_cpu)
                else:
                    entries_by_id[sid] = cache.save_sample(
                        sid,
                        {"input_ids": ids_cpu, "hidden_states": h_cpu},
                        spec=spec,
                        overwrite=overwrite,
                    )

            runner = LayerStreamRunner(
                cut_layer=int(cut_layer),
                layers_per_group=int(layers_per_group),
                store_mode=store_mode,
                spill_dir=spill_dir,
                device=dev,
            )
            stats = runner.run(
                runner_seqs,
                embed_fn=embed_fn,
                load_group=load_group,
                forward_group=forward_group,
                unload_group=unload_group,
                on_sample_complete=on_complete,
            )
            # Ensure embed_tokens is released even if cut_layer == 0
            embed_holder[0] = None

            # Optional probe reference logits: stream ONLY probe sequences through layers[cut_layer:L] + norm + lm_head!
            probe_logits: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            if probe_meta:
                probe_states: dict[str, torch.Tensor] = {
                    sid: probe_boundaries[sid][1] for sid in probe_meta
                }
                for start in range(int(cut_layer), arch["num_layers"], max(1, int(layers_per_group))):
                    end = min(arch["num_layers"], start + max(1, int(layers_per_group)))
                    handle = load_group(start, end)
                    try:
                        with torch.no_grad():
                            for sid in probe_meta:
                                ids_cpu = probe_boundaries[sid][0]
                                out_st = forward_group(handle, {"hidden_states": probe_states[sid]}, ids_cpu)
                                probe_states[sid] = out_st["hidden_states"].detach().to("cpu").contiguous()
                    finally:
                        unload_group(handle)
                        del handle
                        gc.collect()
                        if dev.type == "cuda" and torch.cuda.is_available():
                            torch.cuda.empty_cache()

                # Load ONLY norm + lm_head to project probe positions
                p_cfg, meta_head = _build_meta_hf_causal_lm(mdir, trust_remote_code=trust_rc)
                norm, norm_prefix = _get_final_norm(meta_head.model, final_norm_attr)
                lm_head = meta_head.lm_head
                softcap = getattr(p_cfg, "final_logit_softcapping", None)
                del meta_head
                _materialize_module_from_shards(norm, norm_prefix, loader, device=dev, dtype=torch_dtype)
                lm_aliases = (
                    {"lm_head.weight": "model.embed_tokens.weight"} if arch["tie_word_embeddings"] else None
                )
                _materialize_module_from_shards(
                    lm_head, "lm_head", loader, device=dev, dtype=torch_dtype, aliases=lm_aliases
                )
                norm.eval()
                lm_head.eval()
                _assert_no_meta_tensors(norm, context="PyTorchStreamHarvester(norm)")
                _assert_no_meta_tensors(lm_head, context="PyTorchStreamHarvester(lm_head)")

                with torch.no_grad():
                    for sid, (_, pos_list) in probe_meta.items():
                        h_t = probe_states[sid].to(device=dev, dtype=torch_dtype)
                        t_len = int(h_t.shape[0])
                        if pos_list is None:
                            pos_t = torch.tensor([t_len - 1], dtype=torch.int32)
                        else:
                            pos_t = torch.tensor(pos_list, dtype=torch.int32)
                        h_norm = norm(h_t.unsqueeze(0)).squeeze(0)
                        h_sel = h_norm.index_select(0, pos_t.to(device=dev, dtype=torch.long))
                        lg = lm_head(h_sel).to(torch.float32)
                        if softcap is not None and float(softcap) > 0:
                            cap = float(softcap)
                            lg = torch.tanh(lg / cap) * cap
                        # Keep [V] for single-position probes or [K, V] for multi-position probes
                        if lg.shape[0] == 1 and pos_list is None:
                            lg = lg.squeeze(0)
                        probe_logits[sid] = (lg.detach().cpu().contiguous(), pos_t.contiguous())

                del norm, lm_head
                gc.collect()

        # Persist probe samples (non-probes were already written & released in on_complete), then finalize LAST!
        for sid in probe_meta:
            ids_t, h_t = probe_boundaries[sid]
            ref_lg, ref_pos = probe_logits[sid]
            entries_by_id[sid] = cache.save_sample(
                sid,
                {"input_ids": ids_t, "hidden_states": h_t},
                spec=spec,
                reference_logits=ref_lg,
                reference_positions=ref_pos,
                overwrite=overwrite,
            )
        probe_boundaries.clear()
        entries = [entries_by_id[sid] for sid, _, _, _ in norm_seqs]

        cache.finalize_manifest(
            spec=spec,
            samples=entries,
            model_name=model_name or mdir.name,
            producer=f"{self.name}@{self.version}",
            provenance=provenance,
            run_fingerprint=run_fingerprint,
            extra={
                "layers_per_group": stats.layers_per_group,
                "num_groups": stats.num_groups,
                "store_mode": stats.store_mode,
                "intermediate_io_bytes": stats.intermediate_io_bytes,
            },
        )
        return cache
