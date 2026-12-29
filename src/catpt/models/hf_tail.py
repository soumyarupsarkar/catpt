"""Generic memory-bounded Hugging Face CausalLM tail for CAT-LoRA post-training.

Materializes ONLY ``model.layers[cut_layer:] + model.norm + lm_head`` using a
``torch.device("meta")`` skeleton and shard-filtered safetensors loading so the
frozen trunk (``layers[0:cut_layer]``) is never resident during tail training.

Key correctness invariants enforced here:
  1. **Original layer identity preserved:** tail layers are indexed under their
     true original layer IDs (``cut_layer .. L - 1``), never renumbered to ``0``,
     so attention metadata and exported PEFT LoRA keys load directly back into
     the unmodified full Hugging Face model via ``peft.PeftModel.from_pretrained``.
  2. **Non-persistent buffers reconstructed & verified:** ``rotary_emb`` buffers
     (``inv_freq``, ``original_inv_freq``) are reconstructed on the real device
     from ``config.json`` and asserted non-meta before any forward pass.
  3. **Prefix invariance enforced:** looped/shared-layer architectures that
     re-execute physical modules across a cut are rejected via
     ``assert_prefix_invariant``; tied ``lm_head`` weights resolve their alias
     from ``model.embed_tokens.weight`` and remain strictly frozen.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import __version__
from ..adapter import CATPT_CONFIG_FILENAME, StandardPEFTProfile, load_peft_adapter, save_peft_adapter
from ..registry import resolve_model_dir
from ..spec import (
    BoundarySample,
    BoundarySpec,
    PlanReport,
    assert_prefix_invariant,
    standard_hidden_spec,
    torch_dtype_to_st,
)

BF16 = torch.bfloat16
F32 = torch.float32

@dataclass(frozen=True)
class HFArchitectureSpec:
    """Declarative contract for a sequential Hugging Face CausalLM supported by ``hf_causal_lm``."""

    model_type: str
    final_norm_attr: str = "norm"
    default_target_projections: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    non_attention_layer_types: tuple[str, ...] = ()
    requires_remote_code: bool = False

    def __post_init__(self) -> None:
        if not self.model_type or not isinstance(self.model_type, str):
            raise ValueError("HFArchitectureSpec.model_type must be a non-empty string")
        if not self.final_norm_attr or not isinstance(self.final_norm_attr, str):
            raise ValueError("HFArchitectureSpec.final_norm_attr must be a non-empty string")
        if not self.default_target_projections:
            raise ValueError("HFArchitectureSpec.default_target_projections must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "final_norm_attr": self.final_norm_attr,
            "default_target_projections": list(self.default_target_projections),
            "non_attention_layer_types": list(self.non_attention_layer_types),
            "requires_remote_code": bool(self.requires_remote_code),
        }


_BUILTIN_HF_ARCHITECTURES: tuple[HFArchitectureSpec, ...] = (
    HFArchitectureSpec(model_type="llama"),
    HFArchitectureSpec(model_type="mistral"),
    HFArchitectureSpec(model_type="qwen2"),
    HFArchitectureSpec(model_type="qwen3"),
    HFArchitectureSpec(model_type="phi3"),
    HFArchitectureSpec(model_type="olmo2"),
    HFArchitectureSpec(model_type="smollm3"),
    HFArchitectureSpec(
        model_type="lfm2",
        final_norm_attr="embedding_norm",
        default_target_projections=("q_proj", "k_proj", "v_proj", "in_proj", "out_proj"),
        non_attention_layer_types=("conv",),
    ),
    HFArchitectureSpec(
        model_type="lfm3",
        final_norm_attr="embedding_norm",
        default_target_projections=("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"),
        non_attention_layer_types=("conv",),
        requires_remote_code=True,
    ),
)

_HF_ARCHITECTURES: dict[str, HFArchitectureSpec] = {
    spec.model_type: spec for spec in _BUILTIN_HF_ARCHITECTURES
}


def register_hf_architecture(
    model_type: str,
    *,
    final_norm_attr: str = "norm",
    default_target_projections: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    non_attention_layer_types: Sequence[str] = (),
    requires_remote_code: bool = False,
    replace: bool = False,
) -> HFArchitectureSpec:
    """Register a sequential Hugging Face ``model_type`` for generic ``hf_causal_lm`` support.

    User code can register new sequential CausalLM architectures without modifying ``catpt``.
    Trunk-invariance checks (quantized configs, looped layers, cross-layer residuals, shared KV
    caches, and per-layer embeddings) remain enforced automatically.
    """
    mt = str(model_type).strip().lower()
    if not mt:
        raise ValueError("model_type must be a non-empty string")
    if mt in _HF_ARCHITECTURES and not replace:
        raise ValueError(
            f"HF architecture {mt!r} is already registered (pass replace=True to override)"
        )
    spec = HFArchitectureSpec(
        model_type=mt,
        final_norm_attr=str(final_norm_attr),
        default_target_projections=tuple(str(p) for p in default_target_projections),
        non_attention_layer_types=tuple(str(t) for t in non_attention_layer_types),
        requires_remote_code=bool(requires_remote_code),
    )
    _HF_ARCHITECTURES[mt] = spec
    return spec


def unregister_hf_architecture(model_type: str) -> None:
    """Remove a registered Hugging Face ``model_type`` from generic ``hf_causal_lm`` support."""
    _HF_ARCHITECTURES.pop(str(model_type).strip().lower(), None)


def get_hf_architecture(model_type: str) -> HFArchitectureSpec:
    mt = str(model_type).strip().lower()
    if mt not in _HF_ARCHITECTURES:
        raise KeyError(
            f"Unknown HF architecture {mt!r}; registered: {sorted(_HF_ARCHITECTURES)}"
        )
    return _HF_ARCHITECTURES[mt]


def list_hf_architectures() -> dict[str, dict[str, Any]]:
    """Return metadata for all registered sequential Hugging Face architectures."""
    return {mt: spec.to_dict() for mt, spec in sorted(_HF_ARCHITECTURES.items())}


_LOOP_BOOL_KEYS = ("layer_sharing", "block_sharing")
_LOOP_INT_KEYS = ("num_loops", "loop_count", "recurrent_depth")
_CROSS_RESIDUAL_BOOL_KEYS = (
    "use_attn_res",
    "attn_residual",
    "attn_residuals",
    "hyper_connections",
)
_CROSS_RESIDUAL_INT_KEYS = ("hc_mult",)
_CROSS_LAYER_STATE_INT_KEYS = (
    "num_kv_shared_layers",
    "hidden_size_per_layer_input",
    "vocab_size_per_layer_input",
)


def _st_dtype_to_torch(name: str) -> torch.dtype:
    mapping = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported HF tail compute dtype {name!r}; expected one of {sorted(mapping)}")
    return mapping[name]


class _ShardTensorLoader:
    """Lazy shard-filtered safetensors reader loading only requested parameter keys."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        index_path = self.model_dir / "model.safetensors.index.json"
        self._weight_map: dict[str, Path] = {}
        if index_path.is_file():
            raw = json.loads(index_path.read_text(encoding="utf-8"))
            wm = raw.get("weight_map")
            if not isinstance(wm, dict) or not wm:
                raise ValueError(f"Malformed or empty weight_map in {index_path}")
            for k, fname in wm.items():
                self._weight_map[str(k)] = self.model_dir / str(fname)
        else:
            single = self.model_dir / "model.safetensors"
            if single.is_file():
                shards = [single]
            else:
                shards = sorted(
                    p for p in self.model_dir.glob("*.safetensors") if not p.name.endswith(".logits.safetensors")
                )
            if not shards:
                raise FileNotFoundError(f"No safetensors checkpoint shards found under {self.model_dir}")
            for shard in shards:
                with safe_open(str(shard), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        self._weight_map[str(k)] = shard
        self._handles: dict[Path, Any] = {}

    def keys(self) -> set[str]:
        return set(self._weight_map.keys())

    def has_key(self, key: str) -> bool:
        return key in self._weight_map

    def get_tensor(self, key: str, *, device: str | torch.device = "cpu") -> torch.Tensor:
        if key not in self._weight_map:
            raise KeyError(f"Tensor {key!r} not found in checkpoint shards under {self.model_dir}")
        shard = self._weight_map[key]
        handle = self._handles.get(shard)
        if handle is None:
            handle = safe_open(str(shard), framework="pt", device="cpu")
            self._handles[shard] = handle
        t = handle.get_tensor(key)
        return t.to(device=device)

    def estimate_bytes_for_prefixes(
        self,
        prefixes: Sequence[str],
        exact_keys: Sequence[str] = (),
        *,
        float_elem_bytes: int | None = None,
        exclude_substrings: Sequence[str] = (),
    ) -> int:
        exact_set = set(exact_keys)
        matched_by_shard: dict[Path, list[str]] = {}
        for k, shard in self._weight_map.items():
            if exclude_substrings and any(sub in k for sub in exclude_substrings):
                continue
            if k in exact_set or any(k.startswith(p) for p in prefixes):
                matched_by_shard.setdefault(shard, []).append(k)
        float_dtypes = {"F64", "F32", "BF16", "F16", "F8_E4M3", "F8_E5M2"}
        native_sizes = {
            "F64": 8,
            "I64": 8,
            "F32": 4,
            "I32": 4,
            "BF16": 2,
            "F16": 2,
            "U8": 1,
            "I8": 1,
            "F8_E4M3": 1,
            "F8_E5M2": 1,
        }
        total = 0
        for shard, keys in matched_by_shard.items():
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for k in keys:
                    sl = f.get_slice(k)
                    shape = sl.get_shape()
                    dtype_str = str(sl.get_dtype()).upper()
                    if float_elem_bytes is not None and dtype_str in float_dtypes:
                        nbytes = int(float_elem_bytes)
                    else:
                        nbytes = native_sizes.get(dtype_str, 2)
                    elems = 1
                    for d in shape:
                        elems *= int(d)
                    total += elems * nbytes
        return total

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> _ShardTensorLoader:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _is_unsupported_cross_residual(config: dict[str, Any], tc: dict[str, Any]) -> str | None:
    for key in _CROSS_RESIDUAL_BOOL_KEYS:
        val = tc.get(key, config.get(key))
        if val is True or (isinstance(val, (int, float)) and not isinstance(val, bool) and val != 0):
            return f"{key}={val!r}"
    for key in _CROSS_RESIDUAL_INT_KEYS:
        val = tc.get(key, config.get(key))
        if isinstance(val, bool):
            if val:
                return f"{key}={val!r}"
        elif val is not None and int(val) > 1:
            return f"{key}={val!r}"
    for key in _CROSS_LAYER_STATE_INT_KEYS:
        val = tc.get(key, config.get(key))
        if isinstance(val, bool):
            if val:
                return f"{key}={val!r}"
        elif val is not None and int(val) > 0:
            return f"{key}={val!r}"
    return None


def _is_looped_config(config: dict[str, Any], tc: dict[str, Any]) -> str | None:
    loop_layers_raw = tc.get("loop_layers", config.get("loop_layers"))
    if isinstance(loop_layers_raw, (list, tuple)) and len(loop_layers_raw) > 0:
        return f"loop_layers={list(loop_layers_raw)!r}"
    for key in _LOOP_BOOL_KEYS:
        val = tc.get(key, config.get(key))
        if val is True:
            return f"{key}=True"
    for key in _LOOP_INT_KEYS:
        val = tc.get(key, config.get(key))
        if isinstance(val, bool):
            if val:
                return f"{key}=True"
        elif val is not None and int(val) > 1:
            return f"{key}={val!r}"
    return None


def _inspect_hf_architecture(config: dict[str, Any]) -> dict[str, Any]:
    """Inspect a Hugging Face ``config.json`` and compute valid prefix-invariant cut layers."""
    tc = config.get("text_config", config)
    mt = str(config.get("model_type") or tc.get("model_type") or "").lower()
    if mt == "deepseek_v41":
        raise ValueError("DeepSeek-V4.1 checkpoints must use the 'deepseek_v41' plugin, not 'hf_causal_lm'")
    if mt not in _HF_ARCHITECTURES:
        raise ValueError(
            f"Model type {mt!r} is not registered for the generic 'hf_causal_lm' plugin "
            f"(registered: {sorted(_HF_ARCHITECTURES)}). "
            "If this is a standard sequential CausalLM with single-tensor hidden_states boundaries, "
            "register it with catpt.register_hf_architecture(...), or implement a dedicated catpt plugin "
            "for architecture-specific state or mask semantics."
        )
    arch_spec = _HF_ARCHITECTURES[mt]

    if config.get("quantization_config") or tc.get("quantization_config"):
        raise ValueError(
            "Generic 'hf_causal_lm' plugin refuses quantized checkpoints (quantization_config present); "
            "packed integer weights require a quantizer-aware plugin matching the harvesting runtime."
        )

    cross_reason = _is_unsupported_cross_residual(config, tc)
    if cross_reason is not None:
        raise ValueError(
            f"Checkpoint uses cross-layer state ({cross_reason}); a single hidden_states "
            "boundary tensor is insufficient. Implement a model-specific plugin declaring the full boundary state."
        )

    loop_reason = _is_looped_config(config, tc)
    if loop_reason is not None:
        raise ValueError(
            f"Prefix invariance / execution-schedule unsupported for looped/shared-layer checkpoint ({loop_reason}): "
            "generic 'hf_causal_lm' executes each physical layer once and cannot run multi-pass loops or "
            "guarantee prefix invariance across shared physical modules. Implement a loop-aware plugin."
        )

    n_layers = int(tc["num_hidden_layers"])
    hidden_size = int(tc["hidden_size"])
    vocab_size = int(tc["vocab_size"])
    tie_emb = bool(tc.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))

    return {
        "model_type": mt,
        "arch_spec": arch_spec,
        "final_norm_attr": arch_spec.final_norm_attr,
        "default_target_projections": arch_spec.default_target_projections,
        "non_attention_layer_types": arch_spec.non_attention_layer_types,
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "tie_word_embeddings": tie_emb,
        "valid_cut_layers": list(range(1, n_layers)),
    }


def _validate_hf_cut_invariance(arch: dict[str, Any], cut_layer: int) -> None:
    n_layers = int(arch["num_layers"])
    if isinstance(cut_layer, bool) or not isinstance(cut_layer, int) or not (0 < cut_layer < n_layers):
        raise ValueError(f"cut_layer={cut_layer} out of valid range (0, {n_layers})")


def _assert_no_meta_tensors(module: nn.Module, *, context: str = "") -> None:
    meta_params = [n for n, p in module.named_parameters() if p.device.type == "meta"]
    meta_bufs = [n for n, b in module.named_buffers() if b.device.type == "meta"]
    if meta_params or meta_bufs:
        prefix = f"{context}: " if context else ""
        raise RuntimeError(
            f"{prefix}Unmaterialized meta tensors remain after suffix load: "
            f"params={meta_params[:5]}, buffers={meta_bufs[:5]}"
        )


def _materialize_module_from_shards(
    module: nn.Module,
    key_prefix: str,
    loader: _ShardTensorLoader,
    *,
    device: torch.device,
    dtype: torch.dtype,
    aliases: Mapping[str, str] | None = None,
) -> None:
    """Load ONLY tensors belonging to ``module`` (rooted at ``key_prefix``) from shards onto ``device``."""
    alias_map = dict(aliases or {})

    def _assign_tensor(submod: nn.Module, attr: str, full_key: str, is_param: bool) -> None:
        src_key = full_key if loader.has_key(full_key) else alias_map.get(full_key)
        if src_key is None or not loader.has_key(src_key):
            raise KeyError(
                f"Required checkpoint tensor {full_key!r} (aliases: {alias_map.get(full_key)!r}) "
                f"not found in shards under {loader.model_dir}"
            )
        t = loader.get_tensor(src_key, device=device)
        if t.is_floating_point():
            t = t.to(dtype=dtype)
        t = t.contiguous()
        if is_param:
            submod._parameters[attr] = nn.Parameter(t, requires_grad=False)
        else:
            submod._buffers[attr] = t

    for sub_name, submod in module.named_modules():
        base = f"{key_prefix}.{sub_name}" if (key_prefix and sub_name) else (key_prefix or sub_name)
        for pname, p in list(submod._parameters.items()):
            if p is None:
                continue
            full_key = f"{base}.{pname}" if base else pname
            _assign_tensor(submod, pname, full_key, is_param=True)
        for bname, b in list(submod._buffers.items()):
            if b is None:
                continue
            if bname in getattr(submod, "_non_persistent_buffers_set", set()):
                continue
            full_key = f"{base}.{bname}" if base else bname
            if loader.has_key(full_key) or (full_key in alias_map and loader.has_key(alias_map[full_key])):
                _assign_tensor(submod, bname, full_key, is_param=False)


def _get_final_norm(model_core: nn.Module, norm_attr: str = "norm") -> tuple[nn.Module, str]:
    """Resolve the final normalization module and its checkpoint weight prefix."""
    mod = getattr(model_core, norm_attr, None)
    if mod is not None:
        return mod, f"model.{norm_attr}"
    for fallback in ("norm", "embedding_norm", "final_layernorm"):
        mod = getattr(model_core, fallback, None)
        if mod is not None:
            return mod, f"model.{fallback}"
    raise ValueError(
        f"Could not find final normalization attribute {norm_attr!r} on {type(model_core).__name__}"
    )


def _get_rotary_emb(model_core: nn.Module) -> nn.Module | None:
    """Resolve model-level rotary embedding module (``rotary_emb`` or legacy ``pos_emb``)."""
    rot = getattr(model_core, "rotary_emb", None)
    if rot is not None:
        return rot
    return getattr(model_core, "pos_emb", None)


def _reconstruct_rotary_embeddings(
    hf_cfg: Any,
    root_module: nn.Module,
    *,
    device: torch.device,
) -> None:
    """Re-instantiate rotary embedding modules on real ``device`` so non-persistent buffers are exact."""
    # Find all submodules named 'rotary_emb' or 'pos_emb' (either model-level or per-attention-layer)
    targets: list[tuple[nn.Module, str, nn.Module]] = []
    for parent_name, parent in root_module.named_modules():
        for child_name, child in list(parent._modules.items()):
            if child is not None and child_name in ("rotary_emb", "pos_emb"):
                targets.append((parent, child_name, child))

    for parent, child_name, old_mod in targets:
        cls = type(old_mod)
        try:
            fresh = cls(config=hf_cfg)
        except TypeError:
            fresh = cls(hf_cfg)
        fresh = fresh.to(device=device)
        parent._modules[child_name] = fresh


def _compute_position_embeddings(
    rotary_emb: nn.Module | None,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]] | tuple[torch.Tensor, torch.Tensor] | None:
    """Compute either shared RoPE ``(cos, sin)`` or per-layer-type RoPE mapping."""
    if rotary_emb is None:
        return None
    rot_layer_types = getattr(rotary_emb, "layer_types", None)
    if isinstance(rot_layer_types, (list, tuple, set)) and rot_layer_types:
        return {
            str(lt): rotary_emb(hidden_states, position_ids=position_ids, layer_type=str(lt))
            for lt in rot_layer_types
        }
    return rotary_emb(hidden_states, position_ids)


def _select_layer_position_embeddings(
    position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]] | tuple[torch.Tensor, torch.Tensor] | None,
    hf_cfg: Any,
    layer_idx: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if isinstance(position_embeddings, dict):
        layer_types = getattr(hf_cfg, "layer_types", None)
        if isinstance(layer_types, (list, tuple)) and layer_idx < len(layer_types):
            return position_embeddings.get(str(layer_types[layer_idx]))
        return None
    return position_embeddings


def _build_meta_hf_causal_lm(
    model_dir: str | Path,
    *,
    trust_remote_code: bool = False,
) -> tuple[Any, nn.Module]:
    """Construct an HF ``AutoModelForCausalLM`` skeleton strictly on ``meta`` device (0 weight bytes)."""
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as exc:
        raise ImportError(
            "HFTransformerTail requires `transformers` (install with `uv pip install -e '.[hf]'` or `transformers>=4.56`)."
        ) from exc

    cfg_path = Path(model_dir) / "config.json"
    if cfg_path.is_file():
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if raw_cfg.get("auto_map") and not trust_remote_code:
            raise ValueError(
                f"Checkpoint at {model_dir} defines custom modeling code ('auto_map' in config.json); "
                "pass trust_remote_code=True to allow executing it."
            )

    hf_cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=bool(trust_remote_code))
    with torch.device("meta"):
        meta_model = AutoModelForCausalLM.from_config(hf_cfg, trust_remote_code=bool(trust_remote_code))
    if not hasattr(meta_model, "model") or not hasattr(meta_model.model, "layers"):
        raise ValueError(
            f"Unsupported HF model structure {type(meta_model).__name__}: expected `.model.layers` + final norm + `.lm_head`"
        )
    return hf_cfg, meta_model


def _layer_is_non_attention(
    hf_cfg: Any,
    layer_idx: int,
    non_attention_layer_types: Sequence[str] = (),
) -> bool:
    if not non_attention_layer_types:
        return False
    layer_types = getattr(hf_cfg, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and layer_idx < len(layer_types):
        return str(layer_types[layer_idx]) in set(non_attention_layer_types)
    return False


def _layer_uses_sliding_window(hf_cfg: Any, layer_idx: int) -> int | None:
    """Return the active sliding-window size for ``layer_idx``, or ``None`` for full causal attention."""
    sw = getattr(hf_cfg, "sliding_window", None)
    if sw is None or int(sw) <= 0:
        return None
    layer_types = getattr(hf_cfg, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and layer_idx < len(layer_types):
        return int(sw) if layer_types[layer_idx] == "sliding_attention" else None
    use_sw = getattr(hf_cfg, "use_sliding_window", None)
    if use_sw is False:
        return None
    max_window_layers = getattr(hf_cfg, "max_window_layers", None)
    if max_window_layers is not None:
        return int(sw) if layer_idx >= int(max_window_layers) else None
    return int(sw)


def _build_layer_attention_mask(
    hf_cfg: Any,
    layer_idx: int,
    seq_len: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    non_attention_layer_types: Sequence[str] = (),
) -> torch.Tensor | None:
    """Construct exact 4D additive causal or sliding-window mask for ``layer_idx``."""
    if _layer_is_non_attention(hf_cfg, layer_idx, non_attention_layer_types):
        return None
    sw = _layer_uses_sliding_window(hf_cfg, layer_idx)
    if sw is not None and seq_len > sw:
        min_val = torch.finfo(dtype).min
        idx = torch.arange(seq_len, device=device)
        i = idx[:, None]
        j = idx[None, :]
        allowed = (j <= i) & (j > i - sw)
        zero = torch.zeros((), dtype=dtype, device=device)
        neg = torch.tensor(min_val, dtype=dtype, device=device)
        return torch.where(allowed, zero, neg).view(1, 1, seq_len, seq_len)

    attn_impl = getattr(hf_cfg, "_attn_implementation", None)
    if attn_impl == "eager":
        min_val = torch.finfo(dtype).min
        mask = torch.full((1, 1, seq_len, seq_len), min_val, dtype=dtype, device=device)
        return torch.triu(mask, diagonal=1)
    return None


def _run_hf_decoder_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    *,
    position_ids: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    kwargs: dict[str, Any] = {"position_ids": position_ids}
    if position_embeddings is not None:
        kwargs["position_embeddings"] = position_embeddings
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    out = layer(hidden_states, **kwargs)
    if isinstance(out, tuple):
        return out[0]
    return out


class HFLoRALinear(nn.Module):
    """Frozen ``nn.Linear`` base weight ``[out, in]`` + trainable BF16 LoRA ``(A [r, in], B [out, r])``."""

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        adapter_state: dict[str, bool],
        lora_r: int,
        lora_alpha: float,
    ) -> None:
        super().__init__()
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.register_buffer("weight", base_linear.weight.detach().contiguous(), persistent=False)
        if base_linear.bias is not None:
            self.register_buffer("bias", base_linear.bias.detach().contiguous(), persistent=False)
        else:
            self.register_buffer("bias", None, persistent=False)
        self._adapter_state = adapter_state
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.scale = (self.lora_alpha / self.lora_r) if self.lora_r > 0 else 0.0
        dev = self.weight.device
        if self.lora_r > 0:
            self.lora_A = nn.Parameter(torch.empty((self.lora_r, self.in_features), dtype=BF16, device=dev))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.lora_r), dtype=BF16, device=dev))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = x.to(self.weight.dtype)
        y = F.linear(xb, self.weight, self.bias)
        if self.lora_r > 0 and self._adapter_state["enabled"]:
            x_lora = xb.to(self.lora_A.dtype)
            delta = F.linear(F.linear(x_lora, self.lora_A), self.lora_B) * self.scale
            y = y + delta.to(y.dtype)
        return y


class _HFSuffixModelShell(nn.Module):
    """Holds only ``layers[cut_layer:]`` (keyed by original layer ID string), ``norm``, and ``rotary_emb``."""

    def __init__(
        self,
        layers_by_id: dict[str, nn.Module],
        norm: nn.Module,
        rotary_emb: nn.Module | None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleDict(layers_by_id)
        self.norm = norm
        self.rotary_emb = rotary_emb


class HFTransformerTail(nn.Module):
    """Memory-bounded differentiable suffix for standard Hugging Face CausalLM checkpoints.

    Materializes ONLY ``model.layers[cut_layer:] + model.norm + lm_head``, preserves exact
    original layer IDs, attaches trainable BF16 LoRA adapters to selected linear projections,
    and exports standard PEFT directories compatible with ``peft.PeftModel.from_pretrained``.
    """

    def __init__(
        self,
        *,
        model_dir: str | Path,
        cut_layer: int,
        target_projections: Sequence[str] | None = None,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = BF16,
        grad_checkpointing: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__()
        self.model_dir = Path(model_dir)
        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        arch = _inspect_hf_architecture(raw_cfg)
        _validate_hf_cut_invariance(arch, int(cut_layer))

        resolved_targets = (
            tuple(target_projections)
            if target_projections is not None
            else tuple(arch["default_target_projections"])
        )

        if arch["tie_word_embeddings"] and "lm_head" in set(resolved_targets):
            assert_prefix_invariant(
                prefix_modules={"model.embed_tokens"},
                trainable_modules={"model.embed_tokens"},
                context="Tied lm_head cannot be trained under CAT (mutating lm_head mutates cached prefix embeddings)",
            )

        self.cut_layer = int(cut_layer)
        self.num_layers = int(arch["num_layers"])
        self.hidden_size = int(arch["hidden_size"])
        self.tie_word_embeddings = bool(arch["tie_word_embeddings"])
        self.final_norm_attr = str(arch["final_norm_attr"])
        self.non_attention_layer_types = tuple(arch["non_attention_layer_types"])
        self.trust_remote_code = bool(trust_remote_code)
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.target_projections = resolved_targets
        self.grad_checkpointing = bool(grad_checkpointing)
        self.device = torch.device(device)
        self.dtype = dtype
        self.supports_ep: bool = False
        self._adapter_state: dict[str, bool] = {"enabled": True}

        forbidden = frozenset({"lm_head"}) if self.tie_word_embeddings else frozenset()
        self.adapter_profile = StandardPEFTProfile(
            name=f"hf_{arch['model_type']}",
            layer_prefix="model.layers",
            allowed_dtypes=("BF16",),
            forbidden_modules=forbidden,
        )
        self.spec: BoundarySpec = standard_hidden_spec(
            cut_layer=self.cut_layer,
            hidden_size=self.hidden_size,
            dtype=torch_dtype_to_st(self.dtype),
            model_family="hf_causal_lm",
            quantization="none",
            extra_numerical={"model_type": arch["model_type"]},
        )

        hf_cfg, meta_model = _build_meta_hf_causal_lm(
            self.model_dir, trust_remote_code=self.trust_remote_code
        )
        self.hf_config = hf_cfg
        self.final_logit_softcapping: float | None = getattr(hf_cfg, "final_logit_softcapping", None)

        # Extract ONLY suffix layers (preserving exact original layer IDs!), norm, rotary_emb, and lm_head.
        tail_layers: dict[str, nn.Module] = {}
        for li in range(self.cut_layer, self.num_layers):
            tail_layers[str(li)] = meta_model.model.layers[li]
        norm, norm_prefix = _get_final_norm(meta_model.model, self.final_norm_attr)
        rotary_emb = _get_rotary_emb(meta_model.model)
        lm_head = meta_model.lm_head

        # Drop references to trunk layers immediately so only suffix meta shells remain.
        del meta_model

        self.model = _HFSuffixModelShell(tail_layers, norm, rotary_emb)
        self.lm_head = lm_head

        # Materialize ONLY suffix tensors from checkpoint shards onto real device!
        with _ShardTensorLoader(self.model_dir) as loader:
            for li in range(self.cut_layer, self.num_layers):
                _materialize_module_from_shards(
                    self.model.layers[str(li)],
                    f"model.layers.{li}",
                    loader,
                    device=self.device,
                    dtype=self.dtype,
                )
            _materialize_module_from_shards(
                self.model.norm,
                norm_prefix,
                loader,
                device=self.device,
                dtype=self.dtype,
            )
            lm_aliases = {"lm_head.weight": "model.embed_tokens.weight"} if self.tie_word_embeddings else None
            _materialize_module_from_shards(
                self.lm_head,
                "lm_head",
                loader,
                device=self.device,
                dtype=self.dtype,
                aliases=lm_aliases,
            )

        # Reconstruct non-persistent rotary buffers on real device and verify ZERO meta tensors remain!
        _reconstruct_rotary_embeddings(self.hf_config, self.model, device=self.device)
        _assert_no_meta_tensors(self, context=f"HFTransformerTail(cut_layer={self.cut_layer})")

        # Attach trainable LoRA adapters onto requested linear projections inside tail layers.
        self._lora_modules: dict[str, HFLoRALinear] = {}
        target_set = set(self.target_projections)
        if self.lora_r > 0 and target_set:
            for li in range(self.cut_layer, self.num_layers):
                layer_mod = self.model.layers[str(li)]
                for sub_name, parent in list(layer_mod.named_modules()):
                    for child_name, child in list(parent._modules.items()):
                        if isinstance(child, nn.Linear) and child_name in target_set:
                            wrapped = HFLoRALinear(
                                child,
                                adapter_state=self._adapter_state,
                                lora_r=self.lora_r,
                                lora_alpha=self.lora_alpha,
                            )
                            parent._modules[child_name] = wrapped
                            rel_path = f"{sub_name}.{child_name}" if sub_name else child_name
                            full_logical = f"model.layers.{li}.{rel_path}"
                            self._lora_modules[full_logical] = wrapped
            if not self._lora_modules:
                raise ValueError(
                    f"No nn.Linear modules matched target_projections={sorted(target_set)} "
                    f"in layers [{self.cut_layer}, {self.num_layers})"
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

    def forward_hidden(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        logit_indices: torch.Tensor | None = None,
        all_logits: bool = True,
    ) -> torch.Tensor:
        """Run frozen+LoRA tail layers ``cut_layer..L-1`` + norm + lm_head on ``hidden_states [T, H]``."""
        if hidden_states.ndim != 2:
            raise ValueError(f"Expected 2D hidden_states [T, H], got {tuple(hidden_states.shape)}")
        t = int(hidden_states.shape[0])
        h = hidden_states.to(device=self.device, dtype=self.dtype).unsqueeze(0)  # [1, T, H]
        if torch.is_grad_enabled() and not h.requires_grad:
            h = h.detach().requires_grad_(True)

        if position_ids is None:
            pos = torch.arange(t, dtype=torch.long, device=self.device).unsqueeze(0)
        else:
            pos = position_ids.to(device=self.device, dtype=torch.long).reshape(1, t)

        pe = _compute_position_embeddings(self.model.rotary_emb, h, pos)
        mask_cache: dict[tuple[bool, int | None], torch.Tensor | None] = {}

        for li in range(self.cut_layer, self.num_layers):
            layer_mod = self.model.layers[str(li)]
            is_non_attn = _layer_is_non_attention(self.hf_config, li, self.non_attention_layer_types)
            sw_key = None if is_non_attn else _layer_uses_sliding_window(self.hf_config, li)
            cache_key = (is_non_attn, sw_key)
            if cache_key not in mask_cache:
                mask_cache[cache_key] = _build_layer_attention_mask(
                    self.hf_config,
                    li,
                    t,
                    dtype=self.dtype,
                    device=self.device,
                    non_attention_layer_types=self.non_attention_layer_types,
                )
            attn_mask = mask_cache[cache_key]
            layer_pe = _select_layer_position_embeddings(pe, self.hf_config, li)
            if self.grad_checkpointing and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint as grad_checkpoint

                h = grad_checkpoint(
                    lambda x, _ly=layer_mod, _m=attn_mask, _pe=layer_pe: _run_hf_decoder_layer(
                        _ly, x, position_ids=pos, position_embeddings=_pe, attention_mask=_m
                    ),
                    h,
                    use_reentrant=False,
                )
            else:
                h = _run_hf_decoder_layer(
                    layer_mod, h, position_ids=pos, position_embeddings=layer_pe, attention_mask=attn_mask
                )

        h = self.model.norm(h).squeeze(0)  # [T, H]
        if logit_indices is not None:
            idx = logit_indices.to(device=self.device, dtype=torch.long)
            h = h.index_select(0, idx)
        elif not all_logits:
            h = h[-1:]

        logits = self.lm_head(h).to(F32)
        if self.final_logit_softcapping is not None and self.final_logit_softcapping > 0:
            cap = float(self.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap
        return logits

    def forward_sample(
        self,
        sample: BoundarySample,
        *,
        logit_indices: torch.Tensor | None = None,
        all_logits: bool = True,
    ) -> torch.Tensor:
        if sample.spec is not None and sample.spec.spec_sha256() != self.spec.spec_sha256():
            raise ValueError(
                f"Sample {sample.sample_id!r} BoundarySpec mismatch: "
                f"got {sample.spec.schema_id} (cut={sample.spec.cut_layer}), "
                f"expected {self.spec.schema_id} (cut={self.spec.cut_layer})"
            )
        self.spec.validate_tensors(sample.all_boundary_tensors(), source=f"sample:{sample.sample_id}")
        return self.forward_hidden(
            sample.tensors["hidden_states"],
            logit_indices=logit_indices,
            all_logits=all_logits,
        )

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for logical, mod in sorted(self._lora_modules.items()):
            out[f"{logical}.lora_A"] = mod.lora_A.detach().to(BF16).cpu().contiguous()
            out[f"{logical}.lora_B"] = mod.lora_B.detach().to(BF16).cpu().contiguous()
        return out

    def save_peft(
        self,
        out_dir: str | Path,
        *,
        base_model_name_or_path: str | None = None,
        revision: str | None = None,
        catpt_metadata: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> Path:
        info = save_peft_adapter(
            out_dir,
            self.lora_state_dict(),
            lora_r=self.lora_r,
            lora_alpha=self.lora_alpha,
            cut_layer=self.cut_layer,
            base_model_name_or_path=base_model_name_or_path,
            revision=revision,
            catpt_metadata=catpt_metadata,
            overwrite=overwrite,
            profile=self.adapter_profile,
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

        expected_keys: set[str] = set()
        for logical in self._lora_modules:
            expected_keys.add(f"{logical}.lora_A")
            expected_keys.add(f"{logical}.lora_B")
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


class HFTransformerTailPlugin:
    """Built-in ``catpt.tails`` plugin for standard sequential Hugging Face CausalLMs."""

    name: str = "hf_causal_lm"
    version: str = __version__

    def supports_config(self, config: dict[str, Any]) -> bool:
        tc = config.get("text_config", config)
        mt = str(config.get("model_type") or tc.get("model_type") or "").lower()
        if mt not in _HF_ARCHITECTURES:
            return False
        if config.get("quantization_config") or tc.get("quantization_config"):
            return False
        if _is_unsupported_cross_residual(config, tc) is not None:
            return False
        if _is_looped_config(config, tc) is not None:
            return False
        return "num_hidden_layers" in tc and "hidden_size" in tc and "vocab_size" in tc

    def plan(
        self,
        model_dir: str | Path,
        *,
        cut_layer: int,
        num_tokens: int = 0,
        dtype: str = "BF16",
        trust_remote_code: bool = False,
        **kwargs: Any,
    ) -> PlanReport:
        resolved = resolve_model_dir(model_dir, config_only=True)
        raw_cfg = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        try:
            arch = _inspect_hf_architecture(raw_cfg)
        except ValueError as exc:
            return PlanReport(
                model_dir=str(resolved),
                model_family="hf_causal_lm",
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
                model_family="hf_causal_lm",
                cut_layer=int(cut_layer),
                valid=False,
                valid_cut_layers=valid_cuts,
                reason=f"cut_layer={cut_layer} is out of valid range (valid: {valid_cuts})",
                num_tokens=int(num_tokens),
            )

        spec = standard_hidden_spec(
            cut_layer=int(cut_layer),
            hidden_size=arch["hidden_size"],
            dtype=dtype,
            model_family="hf_causal_lm",
            quantization="none",
            extra_numerical={"model_type": arch["model_type"]},
        )
        elem_b = 4 if dtype == "F32" else 2
        bpt = 4 + arch["hidden_size"] * elem_b
        norm_attr = str(arch["final_norm_attr"])
        prefixes = [f"model.layers.{li}." for li in range(int(cut_layer), arch["num_layers"])] + [
            f"model.{norm_attr}.",
            "lm_head.",
        ]
        exact = ["model.embed_tokens.weight"] if arch["tie_word_embeddings"] else []
        try:
            with _ShardTensorLoader(resolved) as loader:
                tail_bytes = loader.estimate_bytes_for_prefixes(
                    prefixes, exact_keys=exact, float_elem_bytes=elem_b
                )
            weight_estimate_source = "checkpoint_shards"
        except (FileNotFoundError, OSError):
            try:
                _, meta_model = _build_meta_hf_causal_lm(
                    resolved, trust_remote_code=bool(trust_remote_code)
                )
                tail_bytes = 0
                for li in range(int(cut_layer), len(meta_model.model.layers)):
                    for p in meta_model.model.layers[li].parameters():
                        tail_bytes += p.numel() * (elem_b if p.is_floating_point() else p.element_size())
                norm_mod, _ = _get_final_norm(meta_model.model, norm_attr)
                for p in norm_mod.parameters():
                    tail_bytes += p.numel() * (elem_b if p.is_floating_point() else p.element_size())
                for p in meta_model.lm_head.parameters():
                    tail_bytes += p.numel() * (elem_b if p.is_floating_point() else p.element_size())
                weight_estimate_source = "meta_skeleton"
            except Exception:
                tc = raw_cfg.get("text_config", raw_cfg)
                h = int(arch["hidden_size"])
                vocab = int(arch["vocab_size"])
                n_tail = int(arch["num_layers"]) - int(cut_layer)
                n_heads = int(tc.get("num_attention_heads") or 1)
                n_kv = int(tc.get("num_key_value_heads") or n_heads)
                head_dim = int(tc.get("head_dim") or (h // max(1, n_heads)))
                inter = int(tc.get("intermediate_size") or (4 * h))
                q_out = n_heads * head_dim
                kv_out = n_kv * head_dim
                attn_p = h * (q_out + 2 * kv_out) + q_out * h
                mlp_p = 3 * h * inter
                norm_p = 2 * h
                tail_params = n_tail * (attn_p + mlp_p + norm_p) + h + h * vocab
                tail_bytes = int(tail_params) * int(elem_b)
                weight_estimate_source = "analytical"

        return PlanReport(
            model_dir=str(resolved),
            model_family="hf_causal_lm",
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
                "tie_word_embeddings": arch["tie_word_embeddings"],
                "weight_estimate_source": weight_estimate_source,
            },
        )

    def validate_spec(self, spec: BoundarySpec, config: dict[str, Any]) -> None:
        arch = _inspect_hf_architecture(config)
        _validate_hf_cut_invariance(arch, spec.cut_layer)
        if spec.model_family != "hf_causal_lm":
            raise ValueError(f"HFTransformerTailPlugin cannot load spec with model_family={spec.model_family!r}")
        if not spec.prefix_invariant:
            raise ValueError("BoundarySpec must satisfy prefix_invariant=True")
        if "hidden_states" not in spec.tensors:
            raise ValueError("HFTransformerTail requires 'hidden_states' tensor in BoundarySpec")

    def load_tail(
        self,
        model_dir: str | Path,
        *,
        spec: BoundarySpec,
        **kwargs: Any,
    ) -> HFTransformerTail:
        resolved = resolve_model_dir(model_dir)
        raw_cfg = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        self.validate_spec(spec, raw_cfg)
        dtype_name = str(spec.numerical_profile.get("dtype", "BF16"))
        dtype = kwargs.pop("dtype", _st_dtype_to_torch(dtype_name))
        kwargs.pop("cut_layer", None)
        if "gradient_checkpointing" in kwargs and "grad_checkpointing" not in kwargs:
            kwargs["grad_checkpointing"] = bool(kwargs.pop("gradient_checkpointing"))
        return HFTransformerTail(
            model_dir=resolved,
            cut_layer=spec.cut_layer,
            dtype=dtype,
            **kwargs,
        )
