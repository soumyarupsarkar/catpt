"""Layer-streamed PyTorch harvester for Qwen4-MoE hybrid architectures (e.g. ``Qwen/Qwen4-35B-A3B``).

Streams frozen trunk layers ``0 .. cut_layer - 1`` in bounded groups using
``LayerStreamRunner``'s 2-slot alternating RAM/disk store without ever loading
the full checkpoint, vision encoder, or the ~41 GB PLE n-gram table into VRAM:
  - Stage 0 loads ONLY ``embed_tokens``, expands to ``hc_count`` hyper-connection
    streams ``[T, hc_count * hidden_size]``, and immediately unloads ``embed_tokens``.
  - PLE layers (e.g. ``layers.1.ple``) read only touched n-gram shards on demand
    on CPU (~320 MB peak per shard instead of 41 GB).
  - Probe sequences marked ``dump_logits=True`` stream through ``layers[cut_layer..L-1]``
    + ``hyper_connection_mixer`` + ``lm_head`` in bounded groups to emit separate
    ``{id}.logits.safetensors`` reference probes for step-0 parity verification.
"""

from __future__ import annotations

from collections.abc import Iterable
import gc
import json
from pathlib import Path
from typing import Any

import torch

from .. import __version__
from ..cache import BoundaryCache
from ..models.hf_tail import (
    _ShardTensorLoader,
    _assert_no_meta_tensors,
    _materialize_module_from_shards,
    _reconstruct_rotary_embeddings,
    _st_dtype_to_torch,
)
from ..models.qwen4_tail import (
    Qwen4MoeTailPlugin,
    _build_meta_qwen4_text_model,
    _build_qwen4_step_inputs,
    _inspect_qwen4_architecture,
    _materialize_qwen4_layer,
    _run_qwen4_decoder_layer,
    _validate_qwen4_cut_invariance,
    build_qwen4_boundary_spec,
)
from ..registry import resolve_model_dir
from ..spec import PlanReport, torch_dtype_to_st
from ..streaming import LayerStreamRunner
from .pytorch_stream import _normalize_sequences


class _Qwen4GroupHandle:
    def __init__(
        self,
        layer_indices: list[int],
        layers: list[torch.nn.Module],
        rotary_emb: torch.nn.Module,
        text_cfg: Any,
        text_model_type: str,
    ) -> None:
        self.layer_indices = layer_indices
        self.layers = layers
        self.rotary_emb = rotary_emb
        self.text_cfg = text_cfg
        self.text_model_type = text_model_type


class Qwen4StreamHarvester:
    """Built-in ``catpt.harvesters`` plugin streaming Qwen4-MoE layers with sharded CPU PLE lookup."""

    name: str = "qwen4_stream"
    version: str = __version__

    def supports_config(self, config: dict[str, Any]) -> bool:
        return Qwen4MoeTailPlugin().supports_config(config)

    def plan(
        self,
        model_dir: str | Path,
        *,
        cut_layer: int,
        num_tokens: int = 0,
        layers_per_group: int = 4,
        dtype: str = "BF16",
        **kwargs: Any,
    ) -> PlanReport:
        rep = Qwen4MoeTailPlugin().plan(
            model_dir, cut_layer=cut_layer, num_tokens=num_tokens, dtype=dtype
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
        **kwargs: Any,
    ) -> BoundaryCache:
        """Harvest frozen Qwen4 trunk ``0 .. cut_layer - 1`` activations into a canonical `.safetensors` cache."""
        mdir = resolve_model_dir(model_dir)
        raw_cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        arch = _inspect_qwen4_architecture(raw_cfg)
        _validate_qwen4_cut_invariance(arch, int(cut_layer))

        if isinstance(dtype, str):
            torch_dtype = _st_dtype_to_torch(dtype)
            dtype_str = dtype
        else:
            torch_dtype = dtype
            dtype_str = torch_dtype_to_st(dtype)
        dev = torch.device(device)

        spec = build_qwen4_boundary_spec(arch, int(cut_layer), dtype=dtype_str)
        norm_seqs = _normalize_sequences(sequences)
        runner_seqs = [(sid, ids) for sid, ids, _, _ in norm_seqs]
        probe_meta = {sid: (dl, pos) for sid, _, dl, pos in norm_seqs if dl}

        cache = BoundaryCache(out_dir)
        if cache.manifest_path.is_file() and not overwrite:
            raise FileExistsError(
                f"BoundaryCache at {out_dir} already has a finalized manifest.json; "
                "pass overwrite=True or harvest into a fresh directory"
            )

        text_prefix = str(arch["text_prefix"])
        layer_prefix = str(arch["layer_prefix"])
        hc_count = int(arch["hc_count"])
        # Save non-probe boundaries incrementally during streaming; retain ONLY probe states for logit streaming.
        entries_by_id: dict[str, dict[str, Any]] = {}
        probe_boundaries: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        with _ShardTensorLoader(mdir) as loader:
            # Stage 0: load ONLY embed_tokens (cleared right before group 0).
            _, meta_embed_text, _ = _build_meta_qwen4_text_model(mdir)
            embed_holder: list[torch.nn.Module | None] = [meta_embed_text.embed_tokens]
            del meta_embed_text
            assert embed_holder[0] is not None
            _materialize_module_from_shards(
                embed_holder[0], f"{text_prefix}.embed_tokens", loader, device=dev, dtype=torch_dtype
            )
            embed_holder[0].eval()
            _assert_no_meta_tensors(embed_holder[0], context="Qwen4StreamHarvester(embed_tokens)")

            def embed_fn(input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
                mod = embed_holder[0]
                assert mod is not None
                ids_dev = input_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
                h = mod(ids_dev).repeat(1, 1, hc_count).squeeze(0)
                return {"hidden_states": h.to(dtype=torch_dtype)}

            def load_group(start: int, end: int) -> _Qwen4GroupHandle:
                if embed_holder[0] is not None:
                    embed_holder[0] = None
                    gc.collect()
                    if dev.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                text_cfg, meta_text, tmt = _build_meta_qwen4_text_model(mdir)
                group_indices = list(range(start, end))
                group_layers: list[torch.nn.Module] = [meta_text.layers[i] for i in group_indices]
                rot = meta_text.rotary_emb
                del meta_text

                holder = torch.nn.Module()
                holder.layers = torch.nn.ModuleList(group_layers)
                holder.rotary_emb = rot
                for idx, ly in zip(group_indices, group_layers):
                    _materialize_qwen4_layer(
                        ly,
                        idx,
                        layer_prefix,
                        loader,
                        device=dev,
                        dtype=torch_dtype,
                        text_model_type=tmt,
                    )
                _reconstruct_rotary_embeddings(text_cfg, holder, device=dev)
                holder.eval()
                _assert_no_meta_tensors(holder, context=f"Qwen4StreamHarvester(layers[{start}:{end}])")
                return _Qwen4GroupHandle(
                    layer_indices=group_indices,
                    layers=list(holder.layers),
                    rotary_emb=holder.rotary_emb,
                    text_cfg=text_cfg,
                    text_model_type=tmt,
                )

            def forward_group(
                handle: _Qwen4GroupHandle,
                state: dict[str, torch.Tensor],
                input_ids: torch.Tensor,
            ) -> dict[str, torch.Tensor]:
                h = state["hidden_states"].to(device=dev, dtype=torch_dtype).unsqueeze(0)
                t = int(h.shape[1])
                pe, attn_mask, conv_mask = _build_qwen4_step_inputs(
                    handle.text_cfg,
                    handle.text_model_type,
                    handle.rotary_emb,
                    t,
                    device=dev,
                    dtype=torch_dtype,
                )
                ple_ids = input_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
                for ly in handle.layers:
                    h = _run_qwen4_decoder_layer(
                        ly,
                        h,
                        position_embeddings=pe,
                        attention_mask=attn_mask,
                        conv_mask=conv_mask,
                        ple_input_ids=ple_ids,
                    )
                return {"hidden_states": h.squeeze(0).to(dtype=torch_dtype)}

            def unload_group(handle: _Qwen4GroupHandle) -> None:
                handle.layers.clear()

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
            embed_holder[0] = None

            # Optional probe reference logits: stream ONLY probes through layers[cut_layer..L-1] + mixer + lm_head.
            probe_logits: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            if probe_meta:
                probe_states: dict[str, torch.Tensor] = {
                    sid: probe_boundaries[sid][1] for sid in probe_meta
                }
                tail_groups = [
                    (s, min(arch["num_layers"], s + max(1, int(layers_per_group))))
                    for s in range(int(cut_layer), arch["num_layers"], max(1, int(layers_per_group)))
                ]
                with torch.no_grad():
                    for start, end in tail_groups:
                        handle = load_group(start, end)
                        try:
                            for sid in probe_meta:
                                ids_cpu = probe_boundaries[sid][0]
                                out_st = forward_group(handle, {"hidden_states": probe_states[sid]}, ids_cpu)
                                probe_states[sid] = out_st["hidden_states"].detach().to("cpu", dtype=torch_dtype)
                        finally:
                            unload_group(handle)
                            del handle
                            gc.collect()
                            if dev.type == "cuda" and torch.cuda.is_available():
                                torch.cuda.empty_cache()

                    # Final hyper_connection_mixer + lm_head (no full layers resident!)
                    _, meta_head_text, _ = _build_meta_qwen4_text_model(mdir)
                    mixer = meta_head_text.hyper_connection_mixer
                    del meta_head_text
                    with torch.device("meta"):
                        lm_head = torch.nn.Linear(arch["hidden_size"], arch["vocab_size"], bias=False)
                    _materialize_module_from_shards(
                        mixer, f"{text_prefix}.hyper_connection_mixer", loader, device=dev, dtype=torch_dtype
                    )
                    lm_aliases = (
                        {"lm_head.weight": f"{text_prefix}.embed_tokens.weight"}
                        if arch["tie_word_embeddings"]
                        else None
                    )
                    _materialize_module_from_shards(
                        lm_head, "lm_head", loader, device=dev, dtype=torch_dtype, aliases=lm_aliases
                    )
                    mixer.eval()
                    lm_head.eval()
                    _assert_no_meta_tensors(mixer, context="Qwen4StreamHarvester(hyper_connection_mixer)")
                    _assert_no_meta_tensors(lm_head, context="Qwen4StreamHarvester(lm_head)")

                    for sid, (_, pos_list) in probe_meta.items():
                        h_dev = probe_states[sid].to(device=dev, dtype=torch_dtype).unsqueeze(0)
                        h_mixed = mixer(h_dev)
                        t = int(h_mixed.shape[1])
                        positions = pos_list if pos_list is not None else [t - 1]
                        idx = torch.tensor(positions, dtype=torch.long, device=dev)
                        lg = lm_head(h_mixed.index_select(1, idx)).squeeze(0).float().cpu()
                        probe_logits[sid] = (lg, torch.tensor(positions, dtype=torch.int32))
                    del mixer, lm_head
                    gc.collect()
                    if dev.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()

        for sid in probe_meta:
            ids_cpu, h_cpu = probe_boundaries[sid]
            ref_lg, ref_pos = probe_logits[sid]
            entries_by_id[sid] = cache.save_sample(
                sid,
                {"input_ids": ids_cpu, "hidden_states": h_cpu},
                spec=spec,
                reference_logits=ref_lg,
                reference_positions=ref_pos,
                overwrite=overwrite,
            )
        entries = [entries_by_id[sid] for sid, _, _, _ in norm_seqs]

        prov = dict(provenance or {})
        prov.setdefault("harvester", self.name)
        prov.setdefault("layers_per_group", int(layers_per_group))
        prov.setdefault("store_mode", store_mode)
        prov.setdefault("intermediate_io_bytes", stats.intermediate_io_bytes)
        prov.setdefault("model_type", arch["model_type"])
        prov.setdefault("ple_layer_indices", arch["ple_layer_indices"])

        cache.finalize_manifest(
            spec=spec,
            samples=entries,
            model_name=model_name or mdir.name,
            producer=f"{self.name}@{self.version}",
            provenance=prov,
            run_fingerprint=run_fingerprint,
        )
        return cache
