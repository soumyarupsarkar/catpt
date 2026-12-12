"""On-disk boundary activation cache for Cached-Activation Tail (CAT) post-training.

Supports both canonical ``.safetensors`` samples and direct zero-copy reading of
TensorFold's ``CATBIN01`` binary dumps (``{id}.catbin`` + optional ``{id}.logits.f32``)
so large trunk dumps need not be duplicated on disk.
"""

from __future__ import annotations

import json
import struct
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

CATBIN_MAGIC = b"CATBIN01"
CATBIN_HEADER_FMT = "<8s6I"
CATBIN_HEADER_SIZE = struct.calcsize(CATBIN_HEADER_FMT)  # 32 bytes


def _validate_sample_id(sample_id: str) -> str:
    if (
        not sample_id
        or sample_id in (".", "..")
        or "/" in sample_id
        or "\\" in sample_id
        or ".." in sample_id
        or "\x00" in sample_id
    ):
        raise ValueError(
            f"Invalid sample_id {sample_id!r}: must be a single path-safe component without '/', '\\\\', or '..'"
        )
    return sample_id


def load_catbin_bytes(
    raw: bytes,
    *,
    logits_raw: bytes | None = None,
    expected_cut_layer: int | None = None,
    device: str | torch.device = "cpu",
    source: str = "<bytes>",
) -> dict[str, torch.Tensor]:
    """Parse ``CATBIN01`` bytes (and optional ``.logits.f32`` bytes) into PyTorch tensors."""
    if len(raw) < CATBIN_HEADER_SIZE:
        raise ValueError(f"Truncated catbin data: {source}")
    magic, cut_layer, t, hc, hidden, head_dim, idx_head_dim = struct.unpack_from(CATBIN_HEADER_FMT, raw, 0)
    if magic != CATBIN_MAGIC:
        raise ValueError(f"Bad catbin magic in {source}: {magic!r}")
    if expected_cut_layer is not None and int(cut_layer) != int(expected_cut_layer):
        raise ValueError(f"CATBIN cut_layer mismatch in {source}: got {cut_layer}, expected {expected_cut_layer}")

    ids_b = t * 4
    h_b = t * hc * hidden * 2
    pre_b = t * hc * 4
    cc_b = t * (head_dim // 2)
    cs_b = t * (head_dim // 16)
    ic_b = t * (idx_head_dim // 2)
    is_b = t * (idx_head_dim // 32)
    want = CATBIN_HEADER_SIZE + ids_b + h_b + pre_b + cc_b + cs_b + ic_b + is_b
    if len(raw) != want:
        raise ValueError(f"Unexpected catbin size in {source}: got {len(raw)}, expected {want}")

    mv = memoryview(raw)
    off = CATBIN_HEADER_SIZE

    def take_np(nbytes: int, dtype: Any, shape: tuple[int, ...]) -> torch.Tensor:
        nonlocal off
        arr = np.frombuffer(mv[off : off + nbytes], dtype=dtype).reshape(shape).copy()
        off += nbytes
        return torch.from_numpy(arr)

    ids = take_np(ids_b, np.int32, (t,)).to(dtype=torch.long)
    h_u16 = take_np(h_b, np.uint16, (t, hc, hidden))
    h = h_u16.view(torch.bfloat16)
    pre = take_np(pre_b, np.float32, (t, hc))
    comp_codes = take_np(cc_b, np.uint8, (t, head_dim // 2))
    comp_scales = take_np(cs_b, np.uint8, (t, head_dim // 16))
    idx_codes = take_np(ic_b, np.uint8, (t, idx_head_dim // 2))
    idx_scales = take_np(is_b, np.uint8, (t, idx_head_dim // 32))

    out: dict[str, torch.Tensor] = {
        "input_ids": ids,
        "h": h,
        "pre": pre,
        "comp_codes_20": comp_codes,
        "comp_scales_20": comp_scales,
        "idx_codes_20": idx_codes,
        "idx_scales_20": idx_scales,
    }

    if logits_raw is not None:
        larr = np.frombuffer(logits_raw, dtype=np.float32).copy()
        out["ref_logits"] = torch.from_numpy(larr)

    dev = torch.device(device)
    if dev.type != "cpu":
        out = {k: v.to(dev) for k, v in out.items()}
    return out


def load_catbin(
    catbin_path: str | Path,
    *,
    logits_path: str | Path | None = None,
    expected_cut_layer: int | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Read a ``CATBIN01`` boundary file (and optional ``.logits.f32``) into PyTorch tensors."""
    path = Path(catbin_path)
    raw = path.read_bytes()
    if logits_path is None:
        cand = path.with_suffix(".logits.f32")
        if cand.is_file():
            logits_path = cand
    lraw = Path(logits_path).read_bytes() if (logits_path is not None and Path(logits_path).is_file()) else None
    return load_catbin_bytes(
        raw,
        logits_raw=lraw,
        expected_cut_layer=expected_cut_layer,
        device=device,
        source=str(path),
    )


@dataclass
class BoundarySample:
    """Cached trunk outputs for a single sequence at ``cut_layer``."""

    sample_id: str
    tensors: dict[str, torch.Tensor]
    metadata: dict[str, Any]


class BoundaryCache:
    """Directory-backed (or read-only HTTP-streamed) cache of frozen-trunk boundary tensors."""

    def __init__(self, root: str | Path) -> None:
        raw_root = str(root)
        if raw_root.startswith(("http://", "https://")):
            self._base_url: str | None = raw_root.rstrip("/")
            self.root = Path(".")
            self.manifest_path = self.root / "manifest.json"
            self.samples_dir = self.root / "samples"
        else:
            self._base_url = None
            self.root = Path(root)
            self.manifest_path = self.root / "manifest.json"
            self.samples_dir = self.root / "samples"

    def _http_get(self, rel_path: str, *, optional: bool = False) -> bytes | None:
        assert self._base_url is not None
        url = f"{self._base_url}/{rel_path.lstrip('/')}"
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if optional and exc.code == 404:
                return None
            raise

    def _require_writable(self, op: str) -> None:
        if self._base_url is not None:
            raise RuntimeError(f"Cannot {op} on a read-only HTTP BoundaryCache ({self._base_url})")

    def exists(self) -> bool:
        if self._base_url is not None:
            return self._http_get("manifest.json", optional=True) is not None
        return self.manifest_path.is_file()

    def init(self, *, cut_layer: int, model_name: str, provenance: dict[str, Any] | None = None) -> None:
        self._require_writable("init")
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "format": "catpt-boundary-cache-v1",
            "model_name": model_name,
            "cut_layer": int(cut_layer),
            "provenance": provenance or {},
            "samples": [],
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    def read_manifest(self) -> dict[str, Any]:
        if self._base_url is not None:
            data = self._http_get("manifest.json")
            assert data is not None
            return json.loads(data.decode("utf-8"))
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        self._require_writable("write_manifest")
        self.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    def sample_path(self, sample_id: str) -> Path:
        self._require_writable("resolve local sample_path")
        safe = _validate_sample_id(sample_id)
        return self.samples_dir / f"{safe}.safetensors"

    def catbin_path(self, sample_id: str) -> Path:
        self._require_writable("resolve local catbin_path")
        safe = _validate_sample_id(sample_id)
        for base in (self.samples_dir, self.root):
            p = base / f"{safe}.catbin"
            if p.is_file():
                return p
        return self.samples_dir / f"{safe}.catbin"

    def save_sample(
        self,
        sample_id: str,
        tensors: dict[str, torch.Tensor],
        metadata: dict[str, Any] | None = None,
        *,
        cut_layer: int | None = None,
        update_manifest: bool = True,
    ) -> Path:
        self._require_writable("save_sample")
        _validate_sample_id(sample_id)
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.sample_path(sample_id)
        manifest = self.read_manifest() if self.manifest_path.is_file() else None
        eff_cut_layer = cut_layer
        if eff_cut_layer is None and manifest is not None and "cut_layer" in manifest:
            eff_cut_layer = int(manifest["cut_layer"])
        sf_meta = {"cut_layer": str(int(eff_cut_layer))} if eff_cut_layer is not None else None
        cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        save_file(cpu_tensors, str(out_path), metadata=sf_meta)
        if update_manifest and manifest is not None:
            manifest["samples"].append(
                {
                    "id": sample_id,
                    "file": out_path.name,
                    "metadata": metadata or {},
                }
            )
            self.write_manifest(manifest)
        return out_path

    def index_catbin_dir(
        self,
        *,
        cut_layer: int,
        model_name: str,
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Scan ``self.samples_dir`` (or ``self.root``) for ``*.catbin`` dumps and write ``manifest.json``."""
        self._require_writable("index_catbin_dir")
        scan_dir = self.samples_dir if any(self.samples_dir.glob("*.catbin")) else self.root
        entries = []
        for p in sorted(scan_dir.glob("*.catbin")):
            sid = _validate_sample_id(p.stem)
            has_logits = p.with_suffix(".logits.f32").is_file()
            with p.open("rb") as f:
                hdr = f.read(CATBIN_HEADER_SIZE)
            if len(hdr) != CATBIN_HEADER_SIZE:
                raise ValueError(f"Truncated catbin header in {p}: got {len(hdr)} bytes")
            magic, cl, seq_len, *_ = struct.unpack(CATBIN_HEADER_FMT, hdr)
            if magic != CATBIN_MAGIC or cl != cut_layer:
                raise ValueError(f"Invalid or mismatched catbin {p}: magic={magic!r}, cut_layer={cl}")
            entries.append(
                {
                    "id": sid,
                    "file": p.name,
                    "format": "catbin01",
                    "seq_len": int(seq_len),
                    "has_logits": has_logits,
                }
            )
        manifest = {
            "format": "catpt-boundary-cache-v1",
            "model_name": model_name,
            "cut_layer": int(cut_layer),
            "provenance": provenance or {},
            "samples": entries,
        }
        self.write_manifest(manifest)
        return manifest

    def load_sample(
        self,
        sample_id: str,
        *,
        expected_cut_layer: int | None = None,
        device: str | torch.device = "cpu",
    ) -> dict[str, torch.Tensor]:
        safe = _validate_sample_id(sample_id)
        if self._base_url is not None:
            prefix = ""
            raw = self._http_get(f"{safe}.catbin", optional=True)
            if raw is None:
                prefix = "samples/"
                raw = self._http_get(f"samples/{safe}.catbin")
            assert raw is not None
            lraw = self._http_get(f"{prefix}{safe}.logits.f32", optional=True)
            return load_catbin_bytes(
                raw,
                logits_raw=lraw,
                expected_cut_layer=expected_cut_layer,
                device=device,
                source=f"{self._base_url}/{prefix}{safe}.catbin",
            )
        sf = self.sample_path(sample_id)
        if sf.is_file():
            if expected_cut_layer is not None:
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    sf_meta = f.metadata() or {}
                actual_cl_raw = sf_meta.get("cut_layer")
                if actual_cl_raw is None and self.manifest_path.is_file():
                    actual_cl_raw = self.read_manifest().get("cut_layer")
                if actual_cl_raw is None:
                    raise ValueError(
                        f"Safetensors sample {sf} has no cut_layer metadata (expected {expected_cut_layer})"
                    )
                if int(actual_cl_raw) != int(expected_cut_layer):
                    raise ValueError(
                        f"Safetensors cut_layer mismatch in {sf}: got {int(actual_cl_raw)}, expected {expected_cut_layer}"
                    )
            return load_file(str(sf), device=str(device))
        cb = self.catbin_path(sample_id)
        if cb.is_file():
            return load_catbin(cb, expected_cut_layer=expected_cut_layer, device=device)
        raise FileNotFoundError(f"Sample {sample_id!r} not found as .safetensors or .catbin under {self.root}")

    def list_samples(self) -> list[dict[str, Any]]:
        return list(self.read_manifest().get("samples", []))
