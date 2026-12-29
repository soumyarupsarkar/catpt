"""Memory-bounded PyTorch tail for Qwen4-MoE hybrid architectures (e.g. ``Qwen/Qwen4-35B-A3B``).

Materializes ONLY ``layers[cut_layer .. L - 1]`` + ``hyper_connection_mixer`` +
frozen ``lm_head`` using a ``torch.device("meta")`` text-only skeleton and
shard-filtered safetensors loading — completely excluding:
  - the vision encoder (``model.visual.*``),
  - the MTP drafter (``mtp.*``),
  - frozen trunk layers ``0 .. cut_layer - 1``, and
  - for any ``cut_layer > max(ple_layer_indices)`` (e.g. ``cut_layer >= 2`` on
    ``Qwen/Qwen4-35B-A3B``), the entire ~41 GB Per-Layer N-gram Embedding (PLE)
    table living at ``layers.1.ple``.

Supports both multimodal ``Qwen4MoeForConditionalGeneration`` (``qwen4_moe``,
prefix ``model.language_model.layers``) and text-only ``Qwen4MoeForCausalLM``
(``qwen4_moe_text``, prefix ``model.layers``), as well as ``qwen4_exp``
prototypes in ``transformers 5.24–5.25``.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import re
from typing import Any, Iterator, Mapping, Sequence

from safetensors import safe_open
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .. import __version__
from ..adapter import CATPT_CONFIG_FILENAME, StandardPEFTProfile, load_peft_adapter, save_peft_adapter
from ..registry import resolve_model_dir
from ..spec import (
    BoundarySample,
    BoundarySpec,
    PlanReport,
    TensorSpec,
    assert_prefix_invariant,
    torch_dtype_to_st,
)
from .hf_tail import (
    HFLoRALinear,
    _ShardTensorLoader,
    _assert_no_meta_tensors,
    _materialize_module_from_shards,
    _reconstruct_rotary_embeddings,
    _st_dtype_to_torch,
)

QWEN4_SCHEMA_ID = "catpt.qwen4_moe.hc_hidden.v1"
QWEN4_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset(
    {"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"}
)
DEFAULT_QWEN4_LORA_TARGETS: tuple[str, ...] = (
    # Qwen Sparse Attention (full_attention / indexed_attention) projections
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # Gated DeltaNet (linear_attention) projections
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)


def _inspect_qwen4_architecture(raw_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Validate Qwen4-MoE config and extract canonical prefix-invariance & structural metadata."""
    top_mt = str(raw_cfg.get("model_type") or "").lower()
    tc = raw_cfg.get("text_config")
    is_multimodal = isinstance(tc, Mapping)
    tc_map: Mapping[str, Any] = tc if is_multimodal else raw_cfg
    text_mt = str(tc_map.get("model_type") or top_mt).lower()

    if top_mt not in QWEN4_SUPPORTED_MODEL_TYPES and text_mt not in QWEN4_SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type={top_mt or text_mt!r} for Qwen4MoeTail "
            f"(supported: {sorted(QWEN4_SUPPORTED_MODEL_TYPES)})"
        )
    if raw_cfg.get("quantization_config") or tc_map.get("quantization_config"):
        raise ValueError(
            "Quantized Qwen4 checkpoints (`quantization_config` present) are not supported by the "
            "unquantized PyTorch Qwen4MoeTail plugin."
        )

    num_layers = int(tc_map["num_hidden_layers"])
    hidden_size = int(tc_map["hidden_size"])
    vocab_size = int(tc_map["vocab_size"])
    hc_count = int(tc_map.get("hc_count", 4))
    if hc_count < 1:
        raise ValueError(f"Invalid hc_count={hc_count} in Qwen4 config")

    tie_emb = bool(raw_cfg.get("tie_word_embeddings", tc_map.get("tie_word_embeddings", False)))
    raw_ple = tc_map.get("ple_layer_ids") or []
    # Qwen4 config uses 1-indexed ple_layer_ids (e.g. [2] -> decoder layer index 1).
    ple_layer_indices = sorted({int(x) - 1 for x in raw_ple if int(x) >= 1})
    raw_layer_types = tc_map.get("layer_types")
    if isinstance(raw_layer_types, list) and len(raw_layer_types) == num_layers:
        layer_types = [str(x) for x in raw_layer_types]
    else:
        interval = max(1, int(tc_map.get("full_attention_interval", 4)))
        full_name = "indexed_attention" if "exp" in text_mt else "full_attention"
        layer_types = [
            full_name if ((i + 1) % interval == 0) else "linear_attention" for i in range(num_layers)
        ]

    # Multimodal wrappers store text backbone under model.language_model.*; text-only under model.*
    text_prefix = "model.language_model" if is_multimodal else "model"
    layer_prefix = f"{text_prefix}.layers"

    return {
        "model_type": top_mt or text_mt,
        "text_model_type": text_mt,
        "is_multimodal": is_multimodal,
        "text_prefix": text_prefix,
        "layer_prefix": layer_prefix,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "hc_count": hc_count,
        "boundary_width": hc_count * hidden_size,
        "tie_word_embeddings": tie_emb,
        "ple_layer_indices": ple_layer_indices,
        "layer_types": layer_types,
        "valid_cut_layers": list(range(1, num_layers)),
        "text_config": dict(tc_map),
    }


def _validate_qwen4_cut_invariance(arch: Mapping[str, Any], cut_layer: int) -> None:
    num_layers = int(arch["num_layers"])
    if cut_layer < 1 or cut_layer >= num_layers:
        raise ValueError(f"cut_layer={cut_layer} out of valid range 1..{num_layers - 1}")
    lp = str(arch["layer_prefix"])
    trunk_modules = [f"{arch['text_prefix']}.embed_tokens"] + [f"{lp}.{i}" for i in range(cut_layer)]
    trainable_modules = [f"{lp}.{i}" for i in range(cut_layer, num_layers)]
    # lm_head stays strictly frozen even when tie_word_embeddings=True, so prefix invariance holds.
    assert_prefix_invariant(
        prefix_modules=set(trunk_modules),
        trainable_modules=set(trainable_modules),
        context=f"Qwen4Moe({arch['model_type']}, cut_layer={cut_layer})",
    )


def build_qwen4_boundary_spec(
    arch: Mapping[str, Any],
    cut_layer: int,
    *,
    dtype: str = "BF16",
) -> BoundarySpec:
    _validate_qwen4_cut_invariance(arch, int(cut_layer))
    return BoundarySpec(
        schema_id=QWEN4_SCHEMA_ID,
        schema_version=1,
        model_family="qwen4_moe",
        cut_layer=int(cut_layer),
        execution_site=f"layer:{int(cut_layer)}:input",
        numerical_profile={
            "dtype": str(dtype),
            "model_type": str(arch["model_type"]),
            "hc_count": int(arch["hc_count"]),
            "hidden_size": int(arch["hidden_size"]),
            "quantization": "none",
        },
        tensors={
            "input_ids": TensorSpec(dtype="I32", ndim=1, shape_hint=("T",)),
            "hidden_states": TensorSpec(
                dtype=str(dtype),
                ndim=2,
                shape_hint=("T", int(arch["boundary_width"])),
            ),
        },
        prefix_invariant=True,
    )


def _opt_int(mapping: Mapping[str, Any], key: str, default: int) -> int:
    val = mapping.get(key)
    return int(default) if val is None else int(val)


def _estimate_qwen4_tail_bytes_analytical(
    arch: Mapping[str, Any], cut_layer: int, elem_bytes: int
) -> tuple[int, int]:
    """Analytical ``(resident_gpu_tail_bytes, cpu_ple_table_bytes)`` estimate when shards are not local."""
    tc = arch["text_config"]
    h = int(arch["hidden_size"])
    hc = int(arch["hc_count"])
    hc_h = hc * h
    hc_lr = _opt_int(tc, "hc_lowrank", 256)
    vocab = int(arch["vocab_size"])
    n_experts = _opt_int(tc, "num_experts", 256)
    moe_inter = _opt_int(tc, "moe_intermediate_size", 512)
    shared_inter = _opt_int(tc, "shared_expert_intermediate_size", 512)

    moe_params = n_experts * (3 * moe_inter * h) + 3 * shared_inter * h + h * (n_experts + 1)
    hc_params = 2 * (hc_h + hc_h * hc_lr * 2 + hc_h * hc)

    tail_types = arch["layer_types"][int(cut_layer) :]
    has_full = any(t != "linear_attention" for t in tail_types)
    has_lin = any(t == "linear_attention" for t in tail_types)

    full_attn_params = 0
    if has_full:
        n_heads = _opt_int(tc, "num_attention_heads", 16)
        n_kv = _opt_int(tc, "num_key_value_heads", 2)
        head_dim = _opt_int(tc, "head_dim", 256)
        idx_n = _opt_int(tc, "indexer_n_heads", 0)
        idx_kv = _opt_int(tc, "indexer_kv_heads", 0)
        idx_d = _opt_int(tc, "indexer_head_dim", 0)
        full_attn_params = (
            h * (n_heads * head_dim * 2 + 2 * n_kv * head_dim)
            + (n_heads * head_dim) * h
            + h * (idx_n + idx_kv) * idx_d
        )

    lin_attn_params = 0
    if has_lin:
        lk = _opt_int(tc, "linear_num_key_heads", 16) * _opt_int(tc, "linear_key_head_dim", 128)
        lv = _opt_int(tc, "linear_num_value_heads", 32) * _opt_int(tc, "linear_value_head_dim", 128)
        nv = _opt_int(tc, "linear_num_value_heads", 32)
        conv_k = _opt_int(tc, "linear_conv_kernel_dim", 4)
        lin_attn_params = h * (2 * lk + 2 * lv + 2 * nv) + lv * h + (2 * lk + lv) * conv_k

    ple_indices = set(arch["ple_layer_indices"])
    ple_embed_dim = _opt_int(tc, "ple_embed_dim", h)
    ple_conv_k = _opt_int(tc, "ple_conv_kernel_size", 4)
    ple_proj_params = ple_embed_dim * (hc_h + h) + 3 * hc_h + hc_h * ple_conv_k
    ngram_size = _opt_int(tc, "ngram_size", 3)
    heads_per_ngram = _opt_int(tc, "heads_per_ngram", 8)
    ngram_base = _opt_int(tc, "ngram_vocab_size_base", 10_000_000)
    ngram_heads = max(1, (ngram_size - 1) * heads_per_ngram)
    ple_table_params = ngram_base * ple_embed_dim

    resident_params = 0
    cpu_ple_params = 0
    for li in range(int(cut_layer), int(arch["num_layers"])):
        ltype = arch["layer_types"][li]
        resident_params += moe_params + hc_params + (lin_attn_params if ltype == "linear_attention" else full_attn_params)
        if li in ple_indices:
            resident_params += ple_proj_params
            cpu_ple_params += ple_table_params

    # Final hyper_connection_mixer + lm_head
    resident_params += (hc_h + hc_h * hc_lr * 2) + h * vocab
    return int(resident_params) * int(elem_bytes), int(cpu_ple_params) * int(elem_bytes)


class _ShardedSafetensorsNGramEmbedding(nn.Module):
    """On-demand sharded PLE n-gram lookup reading one safetensors shard at a time on CPU.

    Avoids loading or concatenating the ~41 GB ``Qwen4-35B-A3B`` PLE table in GPU VRAM
    or host RAM: each ``shard_*.weight`` (~320 MB) is opened only when an input index
    falls in its row range, gathered vectorized on CPU, and immediately released.
    Works identically for unsharded single-tensor ``ngram_embedding.weight`` checkpoints.
    """

    def __init__(
        self,
        loader: _ShardTensorLoader,
        base_key: str,
        *,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        # Expose a tiny CPU buffer named `weight` so Qwen4MoeTextNGramEmbedding.forward
        # sees `self.ngram_embedding.weight.device == cpu` without allocating 41 GB.
        self.register_buffer("weight", torch.empty((1,), dtype=dtype, device="cpu"), persistent=False)

        single_key = f"{base_key}.weight"
        shard_re = re.compile(rf"^{re.escape(base_key)}\.shard_(\d+)\.weight$")
        shard_entries: list[tuple[int, str, Path]] = []
        for k in loader.keys():
            m = shard_re.match(k)
            if m:
                shard_entries.append((int(m.group(1)), k, loader._weight_map[k]))

        self._shards: list[tuple[Path, str, int, int]] = []
        offset = 0
        emb_dim: int | None = None

        if shard_entries:
            shard_entries.sort(key=lambda x: x[0])
            expected_indices = list(range(len(shard_entries)))
            got_indices = [idx for idx, _, _ in shard_entries]
            if got_indices != expected_indices:
                raise ValueError(
                    f"Non-contiguous PLE n-gram shards for {base_key!r}: "
                    f"expected 0..{len(shard_entries) - 1}, got {got_indices[:10]}"
                )
            for _, key, spath in shard_entries:
                with safe_open(str(spath), framework="pt", device="cpu") as f:
                    shape = tuple(int(d) for d in f.get_slice(key).get_shape())
                if len(shape) != 2:
                    raise ValueError(f"Expected 2D PLE shard {key!r}, got shape {shape}")
                rows, dim = shape
                if emb_dim is None:
                    emb_dim = dim
                elif emb_dim != dim:
                    raise ValueError(f"Inconsistent PLE shard dim for {key!r}: {dim} != {emb_dim}")
                self._shards.append((spath, key, offset, offset + rows))
                offset += rows
        elif loader.has_key(single_key):
            spath = loader._weight_map[single_key]
            with safe_open(str(spath), framework="pt", device="cpu") as f:
                shape = tuple(int(d) for d in f.get_slice(single_key).get_shape())
            if len(shape) != 2:
                raise ValueError(f"Expected 2D PLE embedding {single_key!r}, got shape {shape}")
            rows, emb_dim = shape
            self._shards.append((spath, single_key, 0, rows))
            offset = rows
        else:
            raise KeyError(
                f"Neither {single_key!r} nor '{base_key}.shard_*.weight' found in checkpoint under {loader.model_dir}"
            )

        assert emb_dim is not None
        self.total_rows = offset
        self.embedding_dim = emb_dim

    def _apply(self, fn: Any, recurse: bool = True) -> "_ShardedSafetensorsNGramEmbedding":
        # Keep the dummy routing buffer on CPU across parent `.cuda()` / `.to(...)` calls,
        # while tracking floating-point dtype conversions (e.g. `.float()` / `.bfloat16()`).
        super()._apply(fn, recurse=recurse)
        w = self._buffers.get("weight")
        if w is not None:
            if w.is_floating_point():
                self.dtype = w.dtype
            if w.device.type != "cpu":
                self._buffers["weight"] = torch.empty((1,), dtype=self.dtype, device="cpu")
        return self

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        orig_shape = indices.shape
        flat = indices.reshape(-1).to(device="cpu", dtype=torch.long)
        out = torch.empty((flat.numel(), self.embedding_dim), dtype=self.dtype, device="cpu")
        if flat.numel() == 0:
            return out.view(*orig_shape, self.embedding_dim)

        min_idx = int(flat.min().item())
        max_idx = int(flat.max().item())
        if min_idx < 0 or max_idx >= self.total_rows:
            raise IndexError(
                f"PLE n-gram index out of range [{min_idx}, {max_idx}] for table rows={self.total_rows}"
            )

        for spath, key, start, end in self._shards:
            if end <= min_idx or start > max_idx:
                continue
            mask = (flat >= start) & (flat < end)
            if not bool(mask.any()):
                continue
            local_idx = flat[mask] - start
            with safe_open(str(spath), framework="pt", device="cpu") as f:
                shard_w = f.get_tensor(key)
            out[mask] = shard_w.index_select(0, local_idx).to(dtype=self.dtype)
            del shard_w

        return out.view(*orig_shape, self.embedding_dim)


def _build_meta_qwen4_text_model(model_dir: str | Path) -> tuple[Any, nn.Module, str]:
    """Instantiate ONLY the Qwen4 text backbone skeleton on ``meta`` device (0 weight bytes, no vision encoder)."""
    try:
        from transformers import AutoConfig
    except ImportError as exc:
        raise ImportError(
            'Qwen4MoeTail requires `transformers` (install with `uv add "catpt[hf]"`).'
        ) from exc

    hf_cfg = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    tmt = str(getattr(text_cfg, "model_type", getattr(hf_cfg, "model_type", ""))).lower()

    if tmt in ("qwen4_moe", "qwen4_moe_text"):
        try:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel as TextModelCls
        except ImportError as exc:
            raise ImportError(
                "Qwen4-MoE (`qwen4_moe`) requires `transformers>=5.26` "
                '(upgrade via `uv add "transformers>=5.27"`).'
            ) from exc
    elif tmt in ("qwen4_exp", "qwen4_exp_text"):
        try:
            from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel as TextModelCls
        except ImportError as exc:
            raise ImportError(
                "Qwen4-Exp (`qwen4_exp`) requires a `transformers` build providing `qwen4_exp`."
            ) from exc
    else:
        raise ValueError(f"Unsupported Qwen4 text model_type {tmt!r}")

    with torch.device("meta"):
        meta_text = TextModelCls(text_cfg)
    return text_cfg, meta_text, tmt


def _materialize_qwen4_experts(
    experts_mod: nn.Module,
    experts_prefix: str,
    loader: _ShardTensorLoader,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Materialize Qwen4 MoE experts from either fused 3D Hub tensors or split per-expert tensors."""
    fused_gu = f"{experts_prefix}.gate_up_proj"
    fused_dn = f"{experts_prefix}.down_proj"
    if loader.has_key(fused_gu) and loader.has_key(fused_dn):
        gu = loader.get_tensor(fused_gu, device=device).to(dtype=dtype).contiguous()
        dn = loader.get_tensor(fused_dn, device=device).to(dtype=dtype).contiguous()
    else:
        n_exp = int(experts_mod.num_experts)
        gu_list: list[torch.Tensor] = []
        dn_list: list[torch.Tensor] = []
        for e in range(n_exp):
            g = loader.get_tensor(f"{experts_prefix}.{e}.gate_proj.weight", device="cpu")
            u = loader.get_tensor(f"{experts_prefix}.{e}.up_proj.weight", device="cpu")
            d = loader.get_tensor(f"{experts_prefix}.{e}.down_proj.weight", device="cpu")
            gu_list.append(torch.cat([g, u], dim=0))
            dn_list.append(d)
        gu = torch.stack(gu_list, dim=0).to(device=device, dtype=dtype).contiguous()
        dn = torch.stack(dn_list, dim=0).to(device=device, dtype=dtype).contiguous()
    experts_mod._parameters["gate_up_proj"] = nn.Parameter(gu, requires_grad=False)
    experts_mod._parameters["down_proj"] = nn.Parameter(dn, requires_grad=False)


def _materialize_qwen4_layer(
    layer: nn.Module,
    layer_idx: int,
    layer_prefix: str,
    loader: _ShardTensorLoader,
    *,
    device: torch.device,
    dtype: torch.dtype,
    text_model_type: str,
) -> None:
    """Materialize a single Qwen4 decoder layer, handling fused/split MoE experts and sharded CPU PLE lookup."""
    full_prefix = f"{layer_prefix}.{layer_idx}"
    ple_mod = getattr(layer, "ple", None)
    mlp_mod = getattr(layer, "mlp", None)
    experts_mod = getattr(mlp_mod, "experts", None) if mlp_mod is not None else None

    # Detach PLE embedding and MoE experts while materializing standard weights of this layer.
    ple_emb = ple_mod.ple_embedding if ple_mod is not None else None
    if ple_mod is not None:
        ple_mod._modules["ple_embedding"] = None  # type: ignore[assignment]
    if mlp_mod is not None and experts_mod is not None:
        mlp_mod._modules["experts"] = None  # type: ignore[assignment]
    try:
        _materialize_module_from_shards(layer, full_prefix, loader, device=device, dtype=dtype)
    finally:
        if ple_mod is not None:
            ple_mod._modules["ple_embedding"] = ple_emb
        if mlp_mod is not None and experts_mod is not None:
            mlp_mod._modules["experts"] = experts_mod

    if experts_mod is not None:
        _materialize_qwen4_experts(
            experts_mod,
            f"{full_prefix}.mlp.experts",
            loader,
            device=device,
            dtype=dtype,
        )

    if ple_mod is None:
        _assert_no_meta_tensors(layer, context=f"Qwen4Layer({layer_idx})")
        return

    assert ple_emb is not None
    # Reconstruct PLE n-gram index buffers on real device (preserving int64!) and attach sharded table.
    emb_prefix = f"{full_prefix}.ple.ple_embedding"
    mult_key = f"{emb_prefix}.layer_multipliers"
    if loader.has_key(mult_key):
        ple_emb._buffers["layer_multipliers"] = loader.get_tensor(mult_key, device=device).contiguous()
    else:
        if text_model_type in ("qwen4_moe", "qwen4_moe_text"):
            from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers
        else:
            from transformers.models.qwen4_exp.modeling_qwen4_exp import _build_layer_multipliers
        ple_emb._buffers["layer_multipliers"] = _build_layer_multipliers(
            ple_emb.unigram_vocab_size, ple_emb.ngram_size, ple_emb.ple_layer_index, ple_emb.seed
        ).to(device=device)

    ple_emb._buffers["ngram_heads_vocab_sizes"] = torch.tensor(
        ple_emb.head_vocab_sizes, dtype=torch.long, device=device
    )
    ple_emb._buffers["ngram_heads_offsets"] = torch.tensor(
        ple_emb.head_offsets, dtype=torch.long, device=device
    )
    ple_emb.ngram_embedding = _ShardedSafetensorsNGramEmbedding(
        loader, f"{emb_prefix}.ngram_embedding", dtype=dtype
    )
    _assert_no_meta_tensors(layer, context=f"Qwen4Layer({layer_idx}, with_ple)")


def _build_qwen4_step_inputs(
    text_cfg: Any,
    text_model_type: str,
    rotary_emb: nn.Module,
    seq_len: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
    """Build exact ``(position_embeddings, attention_mask, conv_mask)`` matching ``Qwen4MoeTextModel.forward``."""
    from transformers import masking_utils

    hidden_size = int(text_cfg.hidden_size)
    # 4-row position_ids convention from Qwen4TextModel: row 0 = text_position_ids, rows 1..3 = 3D mRoPE
    pos_4 = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, seq_len).expand(4, 1, seq_len)
    text_pos = pos_4[0]
    mrope_pos = pos_4[1:]

    dummy_embeds = torch.empty((1, seq_len, hidden_size), device=device, dtype=dtype)
    pe = rotary_emb(dummy_embeds, mrope_pos)

    if text_model_type in ("qwen4_moe", "qwen4_moe_text") and hasattr(masking_utils, "create_compression_mask"):
        mask_kwargs = {
            "config": text_cfg,
            "inputs_embeds": dummy_embeds,
            "attention_mask": None,
            "cache": None,
        }
        attn_mask = masking_utils.create_compression_mask(**mask_kwargs)
        conv_mask = masking_utils.create_recurrent_attention_mask(**mask_kwargs)
    else:
        mask_kwargs = {
            "config": text_cfg,
            "inputs_embeds": dummy_embeds,
            "attention_mask": None,
            "cache": None,
            "position_ids": text_pos,
            "allow_is_causal_skip": False,
        }
        attn_mask = masking_utils.create_causal_mask(**mask_kwargs)
        conv_mask = masking_utils.create_recurrent_attention_mask(**mask_kwargs)
    return pe, attn_mask, conv_mask


def _run_qwen4_decoder_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    *,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    ple_input_ids: torch.Tensor | None,
) -> torch.Tensor:
    out = layer(
        hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        conv_mask=conv_mask,
        cache=None,
        ple_input_ids=ple_input_ids,
    )
    if isinstance(out, tuple):
        return out[0]
    return out


class Qwen4MoeTail(nn.Module):
    """Differentiable Qwen4-MoE suffix tail (``layers[cut_layer .. L - 1]`` + ``hyper_connection_mixer`` + ``lm_head``)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        cut_layer: int,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        target_modules: Sequence[str] = DEFAULT_QWEN4_LORA_TARGETS,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        gradient_checkpointing: bool = False,
        boundary_spec: BoundarySpec | None = None,
    ) -> None:
        super().__init__()
        self.model_dir = resolve_model_dir(model_dir)
        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.arch = _inspect_qwen4_architecture(raw_cfg)
        _validate_qwen4_cut_invariance(self.arch, int(cut_layer))

        self.cut_layer = int(cut_layer)
        self.num_layers = int(self.arch["num_layers"])
        self.hc_count = int(self.arch["hc_count"])
        self.hidden_size = int(self.arch["hidden_size"])
        self.vocab_size = int(self.arch["vocab_size"])
        self.layer_prefix = str(self.arch["layer_prefix"])
        self.text_prefix = str(self.arch["text_prefix"])
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.target_modules = tuple(str(t) for t in target_modules)
        self.device = torch.device(device)
        self.dtype = dtype
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.supports_ep = False

        # Preserve incoming cache spec independently of compute dtype (e.g. BF16 cache + F32 compute override).
        self.spec = (
            boundary_spec
            if boundary_spec is not None
            else build_qwen4_boundary_spec(self.arch, self.cut_layer, dtype=torch_dtype_to_st(dtype))
        )
        self.adapter_profile = StandardPEFTProfile(
            name="qwen4_moe_peft",
            layer_prefix=self.layer_prefix,
            allowed_dtypes=("BF16", "F16", "F32"),
            forbidden_modules=frozenset({"lm_head", f"{self.text_prefix}.embed_tokens"}),
        )
        self._adapter_state: dict[str, bool] = {"enabled": True}

        text_cfg, meta_text, text_mt = _build_meta_qwen4_text_model(self.model_dir)
        self.text_cfg = text_cfg
        self.text_model_type = text_mt

        # Keep ONLY suffix layers under original integer IDs (never renumbered to 0!)
        self.layers = nn.ModuleDict()
        for li in range(self.cut_layer, self.num_layers):
            self.layers[str(li)] = meta_text.layers[li]
        self.rotary_emb = meta_text.rotary_emb
        self.hyper_connection_mixer = meta_text.hyper_connection_mixer
        with torch.device("meta"):
            self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        del meta_text

        with _ShardTensorLoader(self.model_dir) as loader:
            for li in range(self.cut_layer, self.num_layers):
                _materialize_qwen4_layer(
                    self.layers[str(li)],
                    li,
                    self.layer_prefix,
                    loader,
                    device=self.device,
                    dtype=self.dtype,
                    text_model_type=self.text_model_type,
                )
            _materialize_module_from_shards(
                self.hyper_connection_mixer,
                f"{self.text_prefix}.hyper_connection_mixer",
                loader,
                device=self.device,
                dtype=self.dtype,
            )
            lm_aliases = (
                {"lm_head.weight": f"{self.text_prefix}.embed_tokens.weight"}
                if self.arch["tie_word_embeddings"]
                else None
            )
            _materialize_module_from_shards(
                self.lm_head,
                "lm_head",
                loader,
                device=self.device,
                dtype=self.dtype,
                aliases=lm_aliases,
            )

        _reconstruct_rotary_embeddings(self.text_cfg, self, device=self.device)
        _assert_no_meta_tensors(self, context=f"Qwen4MoeTail(cut_layer={self.cut_layer})")

        for p in self.parameters():
            p.requires_grad_(False)

        self._lora_modules: dict[str, HFLoRALinear] = {}
        self._attach_loras()

    def _attach_loras(self) -> None:
        target_set = set(self.target_modules)
        for li in range(self.cut_layer, self.num_layers):
            layer = self.layers[str(li)]
            replacements: list[tuple[nn.Module, str, str, nn.Linear]] = []
            for mod_name, mod in layer.named_modules():
                if not mod_name or mod_name == "ple" or mod_name.startswith("ple."):
                    continue
                if isinstance(mod, nn.Linear):
                    leaf = mod_name.rsplit(".", 1)[-1]
                    if leaf in target_set:
                        parent_path = mod_name.rsplit(".", 1)[0] if "." in mod_name else ""
                        parent = layer.get_submodule(parent_path) if parent_path else layer
                        logical_path = f"{self.layer_prefix}.{li}.{mod_name}"
                        replacements.append((parent, leaf, logical_path, mod))
            for parent, attr, logical_path, lin in replacements:
                wrapped = HFLoRALinear(
                    lin,
                    adapter_state=self._adapter_state,
                    lora_r=self.lora_r,
                    lora_alpha=self.lora_alpha,
                ).to(device=self.device)
                setattr(parent, attr, wrapped)
                self._lora_modules[logical_path] = wrapped

        if not self._lora_modules:
            raise ValueError(
                f"No matching nn.Linear modules found in Qwen4 suffix layers {self.cut_layer}..{self.num_layers - 1} "
                f"for target_modules={self.target_modules!r}"
            )

    def is_adapter_enabled(self) -> bool:
        return bool(self._adapter_state["enabled"])

    def set_adapter_enabled(self, enabled: bool) -> None:
        self._adapter_state["enabled"] = bool(enabled)

    @contextlib.contextmanager
    def disable_adapter(self) -> Iterator[None]:
        prev = self._adapter_state["enabled"]
        self._adapter_state["enabled"] = False
        try:
            yield
        finally:
            self._adapter_state["enabled"] = prev

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def _exec_device_dtype(self) -> tuple[torch.device, torch.dtype]:
        """Derive live execution placement from resident frozen lm_head so `.cuda()` / `.to()` stay consistent."""
        w = self.lm_head.weight
        return w.device, w.dtype

    def forward_sample(
        self,
        sample: BoundarySample,
        *,
        logit_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sample.spec is not None and sample.spec.spec_sha256() != self.spec.spec_sha256():
            raise ValueError(
                f"BoundarySpec mismatch on sample {sample.sample_id!r}: "
                f"sample cut_layer={sample.spec.cut_layer} ({sample.spec.spec_sha256()[:12]}) != "
                f"tail cut_layer={self.spec.cut_layer} ({self.spec.spec_sha256()[:12]})"
            )
        self.spec.validate_tensors(sample.all_boundary_tensors(), source=sample.sample_id)
        exec_device, exec_dtype = self._exec_device_dtype()
        h = sample.tensors["hidden_states"].to(device=exec_device, dtype=exec_dtype).unsqueeze(0)
        if torch.is_grad_enabled() and self.gradient_checkpointing and not h.requires_grad:
            h = h.detach().requires_grad_(True)

        t = int(h.shape[1])
        pe, attn_mask, conv_mask = _build_qwen4_step_inputs(
            self.text_cfg,
            self.text_model_type,
            self.rotary_emb,
            t,
            device=exec_device,
            dtype=exec_dtype,
        )
        ple_ids = sample.input_ids.to(device=exec_device, dtype=torch.long).unsqueeze(0)

        for li in range(self.cut_layer, self.num_layers):
            layer = self.layers[str(li)]
            if self.gradient_checkpointing and torch.is_grad_enabled():
                h = grad_checkpoint(
                    lambda x, _ly=layer: _run_qwen4_decoder_layer(
                        _ly,
                        x,
                        position_embeddings=pe,
                        attention_mask=attn_mask,
                        conv_mask=conv_mask,
                        ple_input_ids=ple_ids,
                    ),
                    h,
                    use_reentrant=False,
                )
            else:
                h = _run_qwen4_decoder_layer(
                    layer,
                    h,
                    position_embeddings=pe,
                    attention_mask=attn_mask,
                    conv_mask=conv_mask,
                    ple_input_ids=ple_ids,
                )

        h = self.hyper_connection_mixer(h)
        if logit_indices is not None:
            idx = logit_indices.to(device=exec_device, dtype=torch.long)
            h = h.index_select(1, idx)
        logits = self.lm_head(h)
        return logits.squeeze(0)

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for logical, mod in sorted(self._lora_modules.items()):
            # Export actual LoRA parameter tensors without routing through frozen compute dtype (e.g. FP16).
            out[f"{logical}.lora_A"] = mod.lora_A.detach().cpu().contiguous()
            out[f"{logical}.lora_B"] = mod.lora_B.detach().cpu().contiguous()
        return out

    def save_peft(
        self,
        out_dir: str | Path,
        *,
        base_model_name_or_path: str | None = None,
        revision: str | None = None,
        catpt_metadata: dict[str, Any] | None = None,
        overwrite: bool = False,
        verify_bit_exact: bool = True,
    ) -> Path:
        meta = dict(catpt_metadata or {})
        meta.setdefault("model_family", "qwen4_moe")
        meta.setdefault("model_type", self.arch["model_type"])
        meta.setdefault("boundary_spec_sha256", self.spec.spec_sha256())
        info = save_peft_adapter(
            out_dir,
            self.lora_state_dict(),
            lora_r=self.lora_r,
            lora_alpha=self.lora_alpha,
            cut_layer=self.cut_layer,
            base_model_name_or_path=base_model_name_or_path,
            revision=revision,
            catpt_metadata=meta,
            profile=self.adapter_profile,
            overwrite=overwrite,
            verify_bit_exact=verify_bit_exact,
        )
        return info.adapter_dir

    def load_peft(self, adapter_dir: str | Path) -> Any:
        info, tensors = load_peft_adapter(adapter_dir, profile=self.adapter_profile)
        has_explicit_cut = "cut_layer" in (info.catpt_config or {})
        if has_explicit_cut and info.cut_layer != self.cut_layer:
            raise ValueError(
                f"LoRA cut_layer mismatch in {adapter_dir}: got {info.cut_layer}, expected {self.cut_layer}"
            )
        if not has_explicit_cut and info.cut_layer < self.cut_layer:
            raise ValueError(
                f"LoRA adapter in {adapter_dir} adapts layer {info.cut_layer} before cut_layer={self.cut_layer}"
            )
        if info.r != self.lora_r:
            raise ValueError(f"LoRA rank mismatch in {adapter_dir}: got {info.r}, expected {self.lora_r}")

        expected_keys = {f"{logical}.lora_{ab}" for logical in self._lora_modules for ab in ("A", "B")}
        extra = set(tensors.keys()) - expected_keys
        if extra:
            raise ValueError(f"Unexpected LoRA tensors in {adapter_dir}: {sorted(extra)[:5]}")
        for logical, mod in self._lora_modules.items():
            ka, kb = f"{logical}.lora_A", f"{logical}.lora_B"
            if ka not in tensors or kb not in tensors:
                raise ValueError(f"Missing LoRA pair ({ka}, {kb}) in {adapter_dir}")
            if tuple(tensors[ka].shape) != tuple(mod.lora_A.shape) or tuple(tensors[kb].shape) != tuple(mod.lora_B.shape):
                raise ValueError(f"LoRA shape mismatch for {logical!r} in {adapter_dir}")

        with torch.no_grad():
            for logical, mod in self._lora_modules.items():
                mod.lora_A.copy_(tensors[f"{logical}.lora_A"].to(mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(tensors[f"{logical}.lora_B"].to(mod.lora_B.device, dtype=mod.lora_B.dtype))
                mod.lora_alpha = float(info.lora_alpha)
                mod.scale = float(info.scale)
            self.lora_alpha = float(info.lora_alpha)
        return info


class Qwen4MoeTailPlugin:
    """Built-in ``catpt.tails`` plugin for Qwen4-MoE hybrid architectures (e.g. ``Qwen/Qwen4-35B-A3B``)."""

    name: str = "qwen4_moe"
    version: str = __version__

    def supports_config(self, config: dict[str, Any]) -> bool:
        top_mt = str(config.get("model_type") or "").lower()
        tc = config.get("text_config")
        text_mt = str(tc.get("model_type") or "").lower() if isinstance(tc, Mapping) else top_mt
        if top_mt not in QWEN4_SUPPORTED_MODEL_TYPES and text_mt not in QWEN4_SUPPORTED_MODEL_TYPES:
            return False
        if config.get("quantization_config") or (isinstance(tc, Mapping) and tc.get("quantization_config")):
            return False
        tmap = tc if isinstance(tc, Mapping) else config
        return "num_hidden_layers" in tmap and "hidden_size" in tmap and "vocab_size" in tmap

    def plan(
        self,
        model_dir: str | Path,
        *,
        cut_layer: int,
        num_tokens: int = 0,
        dtype: str = "BF16",
        **kwargs: Any,
    ) -> PlanReport:
        resolved = resolve_model_dir(model_dir, config_only=True)
        raw_cfg = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        try:
            arch = _inspect_qwen4_architecture(raw_cfg)
        except ValueError as exc:
            return PlanReport(
                model_dir=str(resolved),
                model_family="qwen4_moe",
                cut_layer=int(cut_layer),
                valid=False,
                valid_cut_layers=[],
                reason=str(exc),
                num_tokens=int(num_tokens),
            )

        valid_cuts = arch["valid_cut_layers"]
        if int(cut_layer) not in valid_cuts:
            return PlanReport(
                model_dir=str(resolved),
                model_family="qwen4_moe",
                cut_layer=int(cut_layer),
                valid=False,
                valid_cut_layers=valid_cuts,
                reason=f"cut_layer={cut_layer} is out of valid range (valid: {valid_cuts})",
                num_tokens=int(num_tokens),
            )

        spec = build_qwen4_boundary_spec(arch, int(cut_layer), dtype=dtype)
        elem_b = 4 if dtype == "F32" else 2
        bpt = 4 + int(arch["boundary_width"]) * elem_b

        lp = str(arch["layer_prefix"])
        tp = str(arch["text_prefix"])
        prefixes = [f"{lp}.{li}." for li in range(int(cut_layer), arch["num_layers"])] + [
            f"{tp}.hyper_connection_mixer.",
            "lm_head.",
        ]
        exact = [f"{tp}.embed_tokens.weight"] if arch["tie_word_embeddings"] else []
        ple_table_prefixes = [
            f"{lp}.{pi}.ple.ple_embedding.ngram_embedding"
            for pi in arch["ple_layer_indices"]
            if pi >= int(cut_layer)
        ]
        try:
            with _ShardTensorLoader(resolved) as loader:
                tail_bytes = loader.estimate_bytes_for_prefixes(
                    prefixes,
                    exact_keys=exact,
                    float_elem_bytes=elem_b,
                    exclude_substrings=("ple.ple_embedding.ngram_embedding",),
                )
                cpu_ple_bytes = (
                    loader.estimate_bytes_for_prefixes(ple_table_prefixes, float_elem_bytes=elem_b)
                    if ple_table_prefixes
                    else 0
                )
            weight_estimate_source = "checkpoint_shards"
        except (FileNotFoundError, OSError):
            try:
                _, meta_text, _ = _build_meta_qwen4_text_model(resolved)
                tail_bytes = 0
                cpu_ple_bytes = 0
                for li in range(int(cut_layer), len(meta_text.layers)):
                    for pname, p in meta_text.layers[li].named_parameters():
                        nb = p.numel() * (elem_b if p.is_floating_point() else p.element_size())
                        if "ple.ple_embedding.ngram_embedding" in pname:
                            cpu_ple_bytes += nb
                        else:
                            tail_bytes += nb
                for p in meta_text.hyper_connection_mixer.parameters():
                    tail_bytes += p.numel() * (elem_b if p.is_floating_point() else p.element_size())
                tail_bytes += int(arch["hidden_size"]) * int(arch["vocab_size"]) * int(elem_b)
                weight_estimate_source = "meta_skeleton"
            except Exception:
                tail_bytes, cpu_ple_bytes = _estimate_qwen4_tail_bytes_analytical(arch, int(cut_layer), elem_b)
                weight_estimate_source = "analytical"

        ple_indices = arch["ple_layer_indices"]
        tail_types = arch["layer_types"][int(cut_layer) :]
        return PlanReport(
            model_dir=str(resolved),
            model_family="qwen4_moe",
            cut_layer=int(cut_layer),
            valid=True,
            valid_cut_layers=valid_cuts,
            boundary_spec=spec,
            estimated_tail_weights_gib=tail_bytes / (1024**3),
            estimated_bytes_per_token=bpt,
            estimated_cache_gib=(int(num_tokens) * bpt) / (1024**3),
            num_tokens=int(num_tokens),
            extra={
                "model_type": arch["model_type"],
                "tail_layers": arch["num_layers"] - int(cut_layer),
                "hc_count": arch["hc_count"],
                "boundary_width": arch["boundary_width"],
                "ple_layer_indices": ple_indices,
                "ple_excluded_from_tail": all(pi < int(cut_layer) for pi in ple_indices),
                "estimated_cpu_ple_table_gib": round(cpu_ple_bytes / (1024**3), 3),
                "weight_estimate_source": weight_estimate_source,
                "linear_attention_tail_layers": sum(1 for t in tail_types if t == "linear_attention"),
                "full_attention_tail_layers": sum(1 for t in tail_types if t != "linear_attention"),
            },
        )

    def validate_spec(self, spec: BoundarySpec, config: dict[str, Any]) -> None:
        arch = _inspect_qwen4_architecture(config)
        _validate_qwen4_cut_invariance(arch, spec.cut_layer)
        if spec.model_family != "qwen4_moe":
            raise ValueError(f"Qwen4MoeTailPlugin cannot load spec with model_family={spec.model_family!r}")
        if not spec.prefix_invariant:
            raise ValueError("BoundarySpec must satisfy prefix_invariant=True")
        dtype_name = str(spec.numerical_profile.get("dtype", "BF16"))
        expected = build_qwen4_boundary_spec(arch, spec.cut_layer, dtype=dtype_name)
        if spec.spec_sha256() != expected.spec_sha256():
            raise ValueError(
                f"Qwen4Moe BoundarySpec mismatch for cut_layer={spec.cut_layer}: "
                f"got schema={spec.schema_id!r}, profile={spec.numerical_profile!r}"
            )

    def load_tail(
        self,
        model_dir: str | Path,
        *,
        spec: BoundarySpec,
        **kwargs: Any,
    ) -> Qwen4MoeTail:
        resolved = resolve_model_dir(model_dir)
        raw_cfg = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        self.validate_spec(spec, raw_cfg)
        dtype_name = str(spec.numerical_profile.get("dtype", "BF16"))
        dtype = kwargs.pop("dtype", _st_dtype_to_torch(dtype_name))
        kwargs.pop("cut_layer", None)
        kwargs.pop("trust_remote_code", None)
        if "grad_checkpointing" in kwargs and "gradient_checkpointing" not in kwargs:
            kwargs["gradient_checkpointing"] = bool(kwargs.pop("grad_checkpointing"))
        return Qwen4MoeTail(
            model_dir=resolved,
            cut_layer=spec.cut_layer,
            dtype=dtype,
            boundary_spec=spec,
            **kwargs,
        )
