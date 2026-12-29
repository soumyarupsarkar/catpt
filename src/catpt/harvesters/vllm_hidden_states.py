"""vLLM ``extract_hidden_states`` harvester adapter for CAT post-training.

Integrates with vLLM's documented hidden-state extraction interface
(``method="extract_hidden_states"`` + ``ExampleHiddenStatesConnector``) instead
of fragile PyTorch forward hooks, enforcing eager execution and disabled prefix
caching by default during qualification.

In vLLM's extraction convention, ``eagle_aux_hidden_state_layer_ids=[cut_layer]``
captures the residual hidden state **entering** layer ``cut_layer`` (matching
CAT's ``layer:{cut_layer}:input`` boundary), and ``ExampleHiddenStatesConnector``
writes ``[T, num_extracted_layers, H]`` tensors whose output filename is returned
via ``output.kv_transfer_params``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
from pathlib import Path
import tempfile
from typing import Any

from safetensors.torch import load_file as load_safetensors_file
import torch

from .. import __version__
from ..cache import BoundaryCache, _validate_sample_id
from ..models.hf_tail import HFTransformerTailPlugin, _inspect_hf_architecture, _validate_hf_cut_invariance
from ..registry import resolve_model_dir
from ..spec import PlanReport, standard_hidden_spec


def build_vllm_extraction_config(
    model_dir: str | Path,
    *,
    cut_layer: int,
    dump_dir: str | Path,
    tensor_parallel_size: int = 1,
    dtype: str = "bfloat16",
    enforce_eager: bool = True,
    enable_prefix_caching: bool = False,
    max_model_len: int | None = None,
) -> dict[str, Any]:
    """Return validated kwargs for ``vllm.LLM(...)`` using ``ExampleHiddenStatesConnector``.

    By default enforces ``enforce_eager=True`` and ``enable_prefix_caching=False``
    so CUDA graph replay and prefix-cache hits cannot silently drop or skip hidden states.
    """
    if cut_layer <= 0:
        raise ValueError(f"cut_layer must be >= 1 for vLLM hidden-state extraction, got {cut_layer}")
    # vLLM captures the input to layer `layer_id`, which matches CAT's `layer:{cut_layer}:input`.
    extract_layer = int(cut_layer)
    cfg: dict[str, Any] = {
        "model": str(model_dir),
        "tensor_parallel_size": int(tensor_parallel_size),
        "dtype": str(dtype),
        "enforce_eager": bool(enforce_eager),
        "enable_prefix_caching": bool(enable_prefix_caching),
        "speculative_config": {
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {
                "hf_config": {
                    "eagle_aux_hidden_state_layer_ids": [extract_layer],
                },
            },
        },
        "kv_transfer_config": {
            "kv_connector": "ExampleHiddenStatesConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {
                "shared_storage_path": str(dump_dir),
            },
        },
    }
    if max_model_len is not None:
        cfg["max_model_len"] = int(max_model_len)
    return cfg


def _extract_hidden_2d(
    raw: dict[str, torch.Tensor],
    *,
    cut_layer: int,
    seq_len: int,
    hidden_size: int,
    layer_axis_index: int,
    source: str,
) -> torch.Tensor:
    candidates = (
        "hidden_states",
        f"layer_{cut_layer}",
        f"hidden_states_layer_{cut_layer}",
        f"aux_hidden_states.{cut_layer}",
    )
    t: torch.Tensor | None = None
    for key in candidates:
        if key in raw:
            t = raw[key]
            break
    if t is None:
        raise KeyError(
            f"No recognized hidden-state tensor found in {source}; "
            f"checked {candidates}, available keys: {sorted(raw.keys())}"
        )

    # ExampleHiddenStatesConnector emits [T, num_extracted_layers, H].
    if t.ndim == 3:
        if int(t.shape[0]) == seq_len and int(t.shape[2]) == hidden_size:
            if not (0 <= layer_axis_index < int(t.shape[1])):
                raise IndexError(
                    f"layer_axis_index={layer_axis_index} out of bounds for extracted layer count {t.shape[1]} in {source}"
                )
            return t[:, layer_axis_index, :]
        if int(t.shape[0]) == 1 and int(t.shape[1]) == seq_len and int(t.shape[2]) == hidden_size:
            return t.squeeze(0)
        raise ValueError(
            f"Unexpected 3D hidden_states shape {tuple(t.shape)} in {source} "
            f"(expected [{seq_len}, K, {hidden_size}])"
        )
    if t.ndim == 2:
        return t
    raise ValueError(f"Expected 2D or 3D hidden_states tensor in {source}, got shape={tuple(t.shape)}")


def import_vllm_hidden_states(
    raw_dump_dir: str | Path,
    out_dir: str | Path,
    *,
    model_dir: str | Path,
    cut_layer: int,
    sequences: Iterable[dict[str, Any]],
    output_files: Mapping[str, str | Path] | None = None,
    layer_axis_index: int = 0,
    dtype: str = "BF16",
    model_name: str | None = None,
    provenance: dict[str, Any] | None = None,
    run_fingerprint: str | None = None,
    producer: str = f"vllm_hidden_states@{__version__}",
    overwrite: bool = False,
) -> BoundaryCache:
    """Convert vLLM ``ExampleHiddenStatesConnector`` `.safetensors` files into a canonical ``BoundaryCache``.

    ``output_files`` maps ``sample_id -> path`` as returned by vLLM's
    ``output.kv_transfer_params``; when omitted, falls back to ``{raw_dump_dir}/{id}.safetensors``.
    """
    mdir = resolve_model_dir(model_dir, config_only=True)
    raw_cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    arch = _inspect_hf_architecture(raw_cfg)
    _validate_hf_cut_invariance(arch, int(cut_layer))

    spec = standard_hidden_spec(
        cut_layer=int(cut_layer),
        hidden_size=arch["hidden_size"],
        dtype=dtype,
        model_family="hf_causal_lm",
        quantization="none",
        extra_numerical={"model_type": arch["model_type"]},
    )

    raw_dir = Path(raw_dump_dir)
    if output_files is None and not raw_dir.is_dir():
        raise FileNotFoundError(f"vLLM hidden-state dump directory does not exist: {raw_dir}")

    st_dtype_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    if dtype not in st_dtype_map:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    target_dtype = st_dtype_map[dtype]

    cache = BoundaryCache(out_dir)
    if cache.manifest_path.is_file() and not overwrite:
        raise FileExistsError(
            f"BoundaryCache at {out_dir} already has a finalized manifest.json; "
            "pass overwrite=True or import into a fresh directory"
        )

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()

    for seq in sequences:
        sid = _validate_sample_id(str(seq["id"]))
        if sid in seen:
            raise ValueError(f"Duplicate sequence id {sid!r}")
        seen.add(sid)
        want_ids = (
            seq["ids"].detach().to("cpu", dtype=torch.int32).reshape(-1)
            if isinstance(seq["ids"], torch.Tensor)
            else torch.tensor(list(seq["ids"]), dtype=torch.int32)
        )

        if output_files is not None:
            if sid not in output_files:
                raise KeyError(f"output_files missing connector path for sample {sid!r}")
            src_path = Path(output_files[sid])
            if not src_path.is_absolute():
                src_path = raw_dir / src_path
        else:
            src_path = raw_dir / f"{sid}.safetensors"
            if not src_path.is_file():
                alt = raw_dir / "samples" / f"{sid}.safetensors"
                if alt.is_file():
                    src_path = alt
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing vLLM hidden-state file for sample {sid!r}: {src_path}")

        raw_tensors = load_safetensors_file(str(src_path), device="cpu")
        if "token_ids" in raw_tensors:
            got_ids = raw_tensors["token_ids"].to(torch.int32).reshape(-1)
        elif "input_ids" in raw_tensors:
            got_ids = raw_tensors["input_ids"].to(torch.int32).reshape(-1)
        else:
            raise KeyError(f"vLLM dump {src_path} missing 'token_ids' / 'input_ids'")

        if not torch.equal(got_ids, want_ids):
            raise ValueError(
                f"Token ID mismatch importing vLLM dump {src_path} for {sid!r}: "
                f"got len={got_ids.numel()}, expected len={want_ids.numel()}"
            )

        hidden = _extract_hidden_2d(
            raw_tensors,
            cut_layer=int(cut_layer),
            seq_len=int(want_ids.numel()),
            hidden_size=arch["hidden_size"],
            layer_axis_index=int(layer_axis_index),
            source=str(src_path),
        )
        if hidden.dtype != target_dtype:
            hidden = hidden.to(dtype=target_dtype)
        if hidden.shape != (int(want_ids.numel()), arch["hidden_size"]):
            raise ValueError(
                f"Hidden state shape mismatch in {src_path}: got {tuple(hidden.shape)}, "
                f"expected {(int(want_ids.numel()), arch['hidden_size'])}"
            )

        ref_logits = raw_tensors.get("logits")
        ref_positions = raw_tensors.get("positions")
        if ref_logits is None:
            logits_sidecar = src_path.with_name(f"{src_path.stem}.logits.safetensors")
            if logits_sidecar.is_file():
                lt = load_safetensors_file(str(logits_sidecar), device="cpu")
                ref_logits = lt.get("logits")
                ref_positions = lt.get("positions")

        entry = cache.save_sample(
            sid,
            {"input_ids": want_ids, "hidden_states": hidden.contiguous()},
            spec=spec,
            reference_logits=ref_logits,
            reference_positions=ref_positions,
            metadata={"source_engine": "vllm_extract_hidden_states"},
            overwrite=overwrite,
        )
        entries.append(entry)

    if not entries:
        raise ValueError("No sequences provided to import_vllm_hidden_states")

    cache.finalize_manifest(
        spec=spec,
        samples=entries,
        model_name=model_name or mdir.name,
        producer=producer,
        provenance=provenance,
        run_fingerprint=run_fingerprint,
    )
    return cache


class VLLMHiddenStatesHarvester:
    """Built-in ``catpt.harvesters`` plugin wrapping vLLM's ``extract_hidden_states`` connector."""

    name: str = "vllm_hidden_states"
    version: str = __version__

    def supports_config(self, config: dict[str, Any]) -> bool:
        return HFTransformerTailPlugin().supports_config(config)

    def plan(
        self,
        model_dir: str | Path,
        *,
        cut_layer: int,
        num_tokens: int = 0,
        dtype: str = "BF16",
        **kwargs: Any,
    ) -> PlanReport:
        rep = HFTransformerTailPlugin().plan(
            model_dir,
            cut_layer=cut_layer,
            num_tokens=num_tokens,
            dtype=dtype,
            trust_remote_code=bool(kwargs.get("trust_remote_code", False)),
        )
        if rep.valid:
            rep.extra["harvester"] = self.name
            rep.extra["vllm_method"] = "extract_hidden_states"
            rep.extra["vllm_connector"] = "ExampleHiddenStatesConnector"
        return rep

    def harvest(
        self,
        model_dir: str | Path,
        sequences: Iterable[dict[str, Any]],
        out_dir: str | Path,
        *,
        cut_layer: int,
        raw_dump_dir: str | Path | None = None,
        output_files: Mapping[str, str | Path] | None = None,
        tensor_parallel_size: int = 1,
        dtype: str = "BF16",
        enforce_eager: bool = True,
        enable_prefix_caching: bool = False,
        max_model_len: int | None = None,
        model_name: str | None = None,
        provenance: dict[str, Any] | None = None,
        run_fingerprint: str | None = None,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> BoundaryCache:
        """Harvest via live vLLM ``extract_hidden_states`` OR ingest an existing ``raw_dump_dir``."""
        seq_list = list(sequences)
        if raw_dump_dir is not None:
            return import_vllm_hidden_states(
                raw_dump_dir,
                out_dir,
                model_dir=model_dir,
                cut_layer=cut_layer,
                sequences=seq_list,
                output_files=output_files,
                dtype=dtype,
                model_name=model_name,
                provenance=provenance,
                run_fingerprint=run_fingerprint,
                producer=f"{self.name}@{self.version}",
                overwrite=overwrite,
            )

        try:
            from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Live vLLM harvesting requires `vllm` installed (e.g. `uv add vllm`), "
                "or pass `raw_dump_dir=...` to import pre-extracted vLLM safetensors dumps."
            ) from exc

        vllm_dtype = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}.get(dtype, dtype)
        with tempfile.TemporaryDirectory(prefix="catpt_vllm_raw_") as td:
            llm_kwargs = build_vllm_extraction_config(
                model_dir,
                cut_layer=cut_layer,
                dump_dir=td,
                tensor_parallel_size=tensor_parallel_size,
                dtype=vllm_dtype,
                enforce_eager=enforce_eager,
                enable_prefix_caching=enable_prefix_caching,
                max_model_len=max_model_len,
            )
            llm = LLM(**llm_kwargs)
            prompts = [{"prompt_token_ids": [int(x) for x in s["ids"]]} for s in seq_list]
            outputs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0))
            # Retain connector-returned file paths from output.kv_transfer_params
            resolved_files: dict[str, str | Path] = {}
            for seq, out in zip(seq_list, outputs):
                sid = str(seq["id"])
                ktp = getattr(out, "kv_transfer_params", None) or {}
                fpath = ktp.get("hidden_states_path") or ktp.get("file_path") or ktp.get("path")
                if fpath is None:
                    raise RuntimeError(
                        f"vLLM ExampleHiddenStatesConnector did not return an output path in "
                        f"kv_transfer_params for sample {sid!r} (got {ktp!r})"
                    )
                resolved_files[sid] = str(fpath)
            del llm
            return import_vllm_hidden_states(
                td,
                out_dir,
                model_dir=model_dir,
                cut_layer=cut_layer,
                sequences=seq_list,
                output_files=resolved_files,
                dtype=dtype,
                model_name=model_name,
                provenance=provenance,
                run_fingerprint=run_fingerprint,
                producer=f"{self.name}@{self.version}",
                overwrite=overwrite,
            )
