"""Lazy plugin discovery and explicit runtime registry for harvesters and tail models.

Supports two standard Python entry-point groups:
  - ``catpt.harvesters``
  - ``catpt.tails``

Third-party packages can register plugins via ``pyproject.toml`` entry points or call
``register_harvester()`` / ``register_tail()`` at runtime without editing ``catpt``.
"""

from __future__ import annotations

from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import re
from typing import Any

from .protocols import BoundaryHarvester, TailPlugin

_HF_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")

HARVESTER_ENTRY_POINT_GROUP = "catpt.harvesters"
TAIL_ENTRY_POINT_GROUP = "catpt.tails"

_HARVESTERS: dict[str, BoundaryHarvester] = {}
_TAILS: dict[str, TailPlugin] = {}
_BUILTINS_LOADED = False
_ENTRY_POINTS_LOADED = False


def _load_builtins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True

    from .harvesters.pytorch_stream import PyTorchStreamHarvester
    from .harvesters.qwen4_stream import Qwen4StreamHarvester
    from .harvesters.tensorfold import TensorFoldHarvester
    from .harvesters.vllm_hidden_states import VLLMHiddenStatesHarvester
    from .models.dsv41_tail import DeepSeekV41TailPlugin
    from .models.hf_tail import HFTransformerTailPlugin
    from .models.qwen4_tail import Qwen4MoeTailPlugin

    for h in (
        PyTorchStreamHarvester(),
        Qwen4StreamHarvester(),
        VLLMHiddenStatesHarvester(),
        TensorFoldHarvester(),
    ):
        if h.name not in _HARVESTERS:
            _HARVESTERS[h.name] = h
    for t in (DeepSeekV41TailPlugin(), Qwen4MoeTailPlugin(), HFTransformerTailPlugin()):
        if t.name not in _TAILS:
            _TAILS[t.name] = t


def _load_entry_points() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    _load_builtins()

    for group, target_map, proto in (
        (HARVESTER_ENTRY_POINT_GROUP, _HARVESTERS, BoundaryHarvester),
        (TAIL_ENTRY_POINT_GROUP, _TAILS, TailPlugin),
    ):
        eps = importlib_metadata.entry_points(group=group)
        for ep in eps:
            loaded = ep.load()
            obj = loaded() if isinstance(loaded, type) else loaded
            if not isinstance(obj, proto):
                raise TypeError(
                    f"Entry point {group}:{ep.name} ({ep.value}) does not implement {proto.__name__}"
                )
            plugin_name = str(obj.name)
            if plugin_name in target_map:
                raise ValueError(
                    f"Duplicate plugin name {plugin_name!r} in {group} (entry point {ep.name!r})"
                )
            target_map[plugin_name] = obj


def register_harvester(plugin: BoundaryHarvester, *, replace: bool = False) -> None:
    """Register a custom ``BoundaryHarvester`` at runtime (rejects duplicates unless ``replace=True``)."""
    _load_entry_points()
    if not isinstance(plugin, BoundaryHarvester):
        raise TypeError(f"Expected a BoundaryHarvester implementation, got {type(plugin).__name__}")
    if plugin.name in _HARVESTERS and not replace:
        raise ValueError(f"Harvester {plugin.name!r} is already registered (pass replace=True to override)")
    _HARVESTERS[plugin.name] = plugin


def register_tail(plugin: TailPlugin, *, replace: bool = False) -> None:
    """Register a custom ``TailPlugin`` at runtime (rejects duplicates unless ``replace=True``)."""
    _load_entry_points()
    if not isinstance(plugin, TailPlugin):
        raise TypeError(f"Expected a TailPlugin implementation, got {type(plugin).__name__}")
    if plugin.name in _TAILS and not replace:
        raise ValueError(f"Tail plugin {plugin.name!r} is already registered (pass replace=True to override)")
    _TAILS[plugin.name] = plugin


def unregister_harvester(name: str) -> None:
    _HARVESTERS.pop(name, None)


def unregister_tail(name: str) -> None:
    _TAILS.pop(name, None)


def list_harvesters() -> dict[str, dict[str, str]]:
    _load_entry_points()
    return {
        name: {"name": p.name, "version": str(p.version), "type": type(p).__qualname__}
        for name, p in sorted(_HARVESTERS.items())
    }


def list_tails() -> dict[str, dict[str, str]]:
    _load_entry_points()
    return {
        name: {"name": p.name, "version": str(p.version), "type": type(p).__qualname__}
        for name, p in sorted(_TAILS.items())
    }


def get_harvester(name: str) -> BoundaryHarvester:
    _load_entry_points()
    if name not in _HARVESTERS:
        raise KeyError(f"Unknown harvester {name!r}; registered: {sorted(_HARVESTERS)}")
    return _HARVESTERS[name]


def get_tail_plugin(name: str) -> TailPlugin:
    _load_entry_points()
    if name not in _TAILS:
        raise KeyError(f"Unknown tail plugin {name!r}; registered: {sorted(_TAILS)}")
    return _TAILS[name]


def _looks_like_hf_repo_id(raw: str) -> bool:
    s = raw.strip()
    if not s or "\\" in s or s.startswith(("/", ".", "~")):
        return False
    parts = s.split("/")
    if len(parts) != 2:
        return False
    org, repo = parts
    if org in ("", ".", "..") or repo in ("", ".", ".."):
        return False
    return bool(_HF_REPO_SEGMENT_RE.match(org) and _HF_REPO_SEGMENT_RE.match(repo))


def resolve_model_dir(model_dir: str | Path, *, config_only: bool = False) -> Path:
    """Resolve a local checkpoint directory or a Hugging Face Hub ``org/repo`` string.

    Existing local directories return immediately with zero network access.
    ``os.PathLike`` / ``Path`` inputs are treated strictly as local paths and never
    trigger Hub downloads. Non-local ``org/repo`` strings resolve via
    ``huggingface_hub.snapshot_download`` (downloading only ``config.json`` +
    ``model.safetensors.index.json`` when ``config_only=True`` so ``catpt.plan()``
    stays fast without pulling weights).
    """
    is_pathlike = isinstance(model_dir, os.PathLike)
    p = Path(model_dir)
    if p.is_dir():
        return p
    if p.exists():
        raise NotADirectoryError(f"Expected a checkpoint directory, got non-directory path: {p}")

    if is_pathlike:
        raise FileNotFoundError(f"Checkpoint directory not found: {p}")

    raw = str(model_dir).strip()
    if not _looks_like_hf_repo_id(raw):
        raise FileNotFoundError(f"Checkpoint directory not found: {p}")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            f"{raw!r} is not a local directory and looks like a Hugging Face Hub repo ID. "
            'Install `huggingface_hub` (e.g. `uv add "catpt[hf]"`) or pass a local checkpoint directory.'
        ) from exc

    kwargs: dict[str, Any] = {}
    if config_only:
        kwargs["allow_patterns"] = ["config.json", "model.safetensors.index.json", "*.py"]
    local_path = snapshot_download(repo_id=raw, **kwargs)
    return Path(local_path)


def load_model_config(model_dir: str | Path) -> dict[str, Any]:
    resolved = resolve_model_dir(model_dir, config_only=True)
    cfg_path = resolved / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Checkpoint config.json not found at {cfg_path}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{cfg_path} must contain a JSON object")
    return data


def auto_select_tail(config: dict[str, Any], *, plugin_name: str | None = None) -> TailPlugin:
    """Resolve a ``TailPlugin`` explicitly by name or automatically from ``config.json``."""
    _load_entry_points()
    if plugin_name is not None:
        return get_tail_plugin(plugin_name)
    # Prefer specialized plugins (registered non-generic plugins) before the generic HF fallback.
    ordered = [p for name, p in _TAILS.items() if name != "hf_causal_lm"]
    if "hf_causal_lm" in _TAILS:
        ordered.append(_TAILS["hf_causal_lm"])
    matches = [p for p in ordered if p.supports_config(config)]
    if not matches:
        arch = config.get("architectures") or config.get("model_type")
        raise ValueError(
            f"No registered catpt tail plugin supports checkpoint architecture {arch!r}. "
            f"Registered tails: {sorted(_TAILS)}. Register a custom plugin via catpt.register_tail() "
            "or a 'catpt.tails' entry point."
        )
    return matches[0]


def auto_select_harvester(config: dict[str, Any], *, backend: str | None = None) -> BoundaryHarvester:
    """Resolve a ``BoundaryHarvester`` explicitly by backend name or automatically from ``config.json``."""
    _load_entry_points()
    if backend is not None:
        return get_harvester(backend)
    # Prefer specialized harvesters before generic pytorch_stream.
    ordered = [p for name, p in _HARVESTERS.items() if name not in ("pytorch_stream", "vllm_hidden_states")]
    for fallback in ("pytorch_stream", "vllm_hidden_states"):
        if fallback in _HARVESTERS:
            ordered.append(_HARVESTERS[fallback])
    matches = [p for p in ordered if p.supports_config(config)]
    if not matches:
        arch = config.get("architectures") or config.get("model_type")
        raise ValueError(
            f"No registered catpt harvester supports checkpoint architecture {arch!r}. "
            f"Registered harvesters: {sorted(_HARVESTERS)}."
        )
    return matches[0]
