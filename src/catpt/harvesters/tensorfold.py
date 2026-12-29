"""TensorFold Zig ``tf-dsv41 cat-dump`` harvester plugin for DeepSeek-V4.1-Flash."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .. import __version__
from ..cache import BoundaryCache
from ..models.dsv41_tail import (
    DeepSeekV41Config,
    DeepSeekV41TailPlugin,
    build_dsv41_boundary_spec,
    validate_dsv41_boundary_tensors,
)
from ..spec import PlanReport


class TensorFoldHarvester:
    """Built-in ``catpt.harvesters`` plugin indexing Mia's ``tf-dsv41 cat-dump`` `.safetensors` output."""

    name: str = "tensorfold"
    version: str = __version__

    def supports_config(self, config: dict[str, Any]) -> bool:
        return DeepSeekV41TailPlugin().supports_config(config)

    def plan(
        self,
        model_dir: str | Path,
        *,
        cut_layer: int,
        num_tokens: int = 0,
        kv_format: str = "fp8_bf16",
        **kwargs: Any,
    ) -> PlanReport:
        rep = DeepSeekV41TailPlugin().plan(
            model_dir, cut_layer=cut_layer, num_tokens=num_tokens, kv_format=kv_format
        )
        if rep.valid:
            rep.extra["harvester"] = self.name
            rep.extra["engine"] = "tf-dsv41 cat-dump"
        return rep

    @staticmethod
    def build_dump_command(
        *,
        binary: str = "tf-dsv41",
        pack_dir: str | Path,
        assets_dir: str | Path,
        cut_layer: int,
        manifest_path: str | Path,
        out_dir: str | Path | None = None,
        allow_synthetic_engram: bool = False,
    ) -> list[str]:
        cmd = [
            binary,
            "cat-dump",
            str(pack_dir),
            str(assets_dir),
            "--cut-layer",
            str(int(cut_layer)),
            "--manifest",
            str(manifest_path),
        ]
        if out_dir is not None:
            cmd.extend(["--out-dir", str(out_dir)])
        if allow_synthetic_engram:
            cmd.append("--allow-synthetic-engram")
        return cmd

    def index_dump(
        self,
        dump_dir: str | Path,
        *,
        model_dir: str | Path,
        cut_layer: int,
        model_name: str | None = None,
        kv_format: str = "fp8_bf16",
        provenance: dict[str, Any] | None = None,
        run_fingerprint: str | None = None,
        expected_sequences: dict[str, Any] | None = None,
        require_producer: bool = True,
        expected_checkpoint_provenance: dict[str, Any] | None = None,
        expected_overlay_provenance: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> BoundaryCache:
        """Validate & index an already-dumped ``tf-dsv41 cat-dump`` `.safetensors` directory."""
        cfg = DeepSeekV41Config.from_model_dir(model_dir)
        spec = build_dsv41_boundary_spec(cfg, int(cut_layer), kv_format=kv_format)
        cache = BoundaryCache(dump_dir)
        cache.index_safetensors_dir(
            spec=spec,
            model_name=model_name or Path(model_dir).name,
            provenance=provenance,
            run_fingerprint=run_fingerprint,
            expected_sequences=expected_sequences,
            require_producer=require_producer,
            expected_checkpoint_provenance=expected_checkpoint_provenance,
            expected_overlay_provenance=expected_overlay_provenance,
            semantic_validator=validate_dsv41_boundary_tensors,
            overwrite=overwrite,
        )
        return cache

    def harvest(
        self,
        model_dir: str | Path,
        sequences: Iterable[dict[str, Any]],
        out_dir: str | Path,
        *,
        cut_layer: int,
        kv_format: str = "fp8_bf16",
        model_name: str | None = None,
        provenance: dict[str, Any] | None = None,
        run_fingerprint: str | None = None,
        require_producer: bool = True,
        **kwargs: Any,
    ) -> BoundaryCache:
        """Index a completed TensorFold dump directory matching ``sequences``."""
        expected = {str(s["id"]): s["ids"] for s in sequences}
        return self.index_dump(
            out_dir,
            model_dir=model_dir,
            cut_layer=cut_layer,
            model_name=model_name,
            kv_format=kv_format,
            provenance=provenance,
            run_fingerprint=run_fingerprint,
            expected_sequences=expected or None,
            require_producer=require_producer,
        )
