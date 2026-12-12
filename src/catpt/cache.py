"""On-disk boundary activation cache for Cached-Activation Tail (CAT) post-training.

Supports both canonical ``.safetensors`` samples and direct zero-copy reading of
TensorFold's ``CATBIN01`` binary dumps (``{id}.catbin`` + optional ``{id}.logits.f32``)
so large trunk dumps need not be duplicated on disk.

Caches carry a run fingerprint, provenance metadata, and per-sample ``input_ids``
SHA-256 digests so stale or cross-model/cross-run samples cannot be silently
reused across local or HTTP-streamed reads.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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


def sequence_ids_hash(input_ids: torch.Tensor | np.ndarray | Sequence[int]) -> str:
    """Compute a deterministic SHA-256 digest of a 1D token-ID sequence (little-endian int32)."""
    if torch.is_tensor(input_ids):
        arr = input_ids.detach().cpu().numpy()
    else:
        arr = np.asarray(input_ids)
    arr_i32 = np.ascontiguousarray(arr.reshape(-1), dtype="<i4")
    return hashlib.sha256(arr_i32.tobytes()).hexdigest()


def compute_run_fingerprint(payload: dict[str, Any]) -> str:
    """Compute a canonical SHA-256 fingerprint over a JSON-serializable provenance payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _expected_catbin_size(t: int, hc: int, hidden: int, head_dim: int, idx_head_dim: int) -> int:
    ids_b = t * 4
    h_b = t * hc * hidden * 2
    pre_b = t * hc * 4
    cc_b = t * (head_dim // 2)
    cs_b = t * (head_dim // 16)
    ic_b = t * (idx_head_dim // 2)
    is_b = t * (idx_head_dim // 32)
    return CATBIN_HEADER_SIZE + ids_b + h_b + pre_b + cc_b + cs_b + ic_b + is_b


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
    want = _expected_catbin_size(t, hc, hidden, head_dim, idx_head_dim)
    if len(raw) != want:
        raise ValueError(f"Unexpected catbin size in {source}: got {len(raw)}, expected {want}")

    mv = memoryview(raw)
    off = CATBIN_HEADER_SIZE

    def take_np(nbytes: int, dtype: Any, shape: tuple[int, ...]) -> torch.Tensor:
        nonlocal off
        arr = np.frombuffer(mv[off : off + nbytes], dtype=dtype).reshape(shape).copy()
        off += nbytes
        return torch.from_numpy(arr)

    ids = take_np(ids_b, "<i4", (t,)).to(dtype=torch.long)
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
        self._manifest_cache: dict[str, Any] | None = None
        self._manifest_index: dict[str, dict[str, Any]] | None = None
        self._manifest_mtime_ns: int | None = None

    def _invalidate_manifest_cache(self) -> None:
        self._manifest_cache = None
        self._manifest_index = None
        self._manifest_mtime_ns = None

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

    def _existing_sample_files(self) -> list[Path]:
        found: list[Path] = []
        if self.samples_dir.is_dir():
            for pat in ("*.safetensors", "*.catbin", "*.logits.f32"):
                found.extend(sorted(self.samples_dir.glob(pat)))
        if self.root.is_dir():
            for pat in ("*.catbin", "*.logits.f32"):
                found.extend(sorted(self.root.glob(pat)))
        return found

    def init(
        self,
        *,
        cut_layer: int,
        model_name: str,
        provenance: dict[str, Any] | None = None,
        run_fingerprint: str | None = None,
        overwrite: bool = False,
    ) -> None:
        """Initialize an empty boundary cache directory.

        Refuses to overwrite an existing manifest or non-empty sample directory unless
        ``overwrite=True``, in which case stale sample files are removed before writing
        the fresh manifest.
        """
        self._require_writable("init")
        stale = self._existing_sample_files()
        if (self.manifest_path.exists() or stale) and not overwrite:
            raise FileExistsError(
                f"BoundaryCache at {self.root} already contains manifest or {len(stale)} sample file(s); "
                "pass overwrite=True to reset the directory cleanly"
            )
        if overwrite:
            for p in stale:
                p.unlink(missing_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "format": "catpt-boundary-cache-v1",
            "model_name": model_name,
            "cut_layer": int(cut_layer),
            "run_fingerprint": run_fingerprint,
            "provenance": provenance or {},
            "samples": [],
        }
        self.write_manifest(manifest)

    def read_manifest(self) -> dict[str, Any]:
        if self._base_url is not None:
            data = self._http_get("manifest.json")
            assert data is not None
            manifest = json.loads(data.decode("utf-8"))
            self._manifest_cache = manifest
            self._manifest_index = {str(s["id"]): s for s in manifest.get("samples", []) if "id" in s}
            return manifest
        st = self.manifest_path.stat()
        if self._manifest_cache is not None and self._manifest_mtime_ns == st.st_mtime_ns:
            return self._manifest_cache
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._manifest_cache = manifest
        self._manifest_index = {str(s["id"]): s for s in manifest.get("samples", []) if "id" in s}
        self._manifest_mtime_ns = st.st_mtime_ns
        return manifest

    def _get_optional_manifest(self) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
        if self._base_url is not None:
            if self._manifest_cache is None:
                data = self._http_get("manifest.json", optional=True)
                if data is None:
                    return None, {}
                manifest = json.loads(data.decode("utf-8"))
                self._manifest_cache = manifest
                self._manifest_index = {str(s["id"]): s for s in manifest.get("samples", []) if "id" in s}
            return self._manifest_cache, self._manifest_index or {}
        if not self.manifest_path.is_file():
            self._invalidate_manifest_cache()
            return None, {}
        manifest = self.read_manifest()
        return manifest, self._manifest_index or {}

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        self._require_writable("write_manifest")
        _atomic_write_text(self.manifest_path, json.dumps(manifest, indent=2) + "\n")
        self._invalidate_manifest_cache()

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
        run_fingerprint: str | None = None,
        update_manifest: bool = True,
    ) -> Path:
        self._require_writable("save_sample")
        safe = _validate_sample_id(sample_id)
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.sample_path(safe)
        manifest = self.read_manifest() if self.manifest_path.is_file() else None
        eff_cut_layer = cut_layer
        if eff_cut_layer is None and manifest is not None and "cut_layer" in manifest:
            eff_cut_layer = int(manifest["cut_layer"])
        eff_run_fp = run_fingerprint
        if eff_run_fp is None and manifest is not None:
            eff_run_fp = manifest.get("run_fingerprint")

        ids_sha256: str | None = None
        seq_len: int | None = None
        if "input_ids" in tensors:
            ids_sha256 = sequence_ids_hash(tensors["input_ids"])
            seq_len = int(tensors["input_ids"].numel())

        sf_meta: dict[str, str] = {"sample_id": safe}
        if eff_cut_layer is not None:
            sf_meta["cut_layer"] = str(int(eff_cut_layer))
        if eff_run_fp is not None:
            sf_meta["run_fingerprint"] = str(eff_run_fp)
        if ids_sha256 is not None:
            sf_meta["ids_sha256"] = ids_sha256

        cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        save_file(cpu_tensors, str(out_path), metadata=sf_meta)
        if update_manifest and manifest is not None:
            entry: dict[str, Any] = {
                "id": safe,
                "file": out_path.name,
                "format": "safetensors",
                "metadata": metadata or {},
            }
            if seq_len is not None:
                entry["seq_len"] = seq_len
            if ids_sha256 is not None:
                entry["ids_sha256"] = ids_sha256
            samples = [s for s in manifest.get("samples", []) if s.get("id") != safe]
            samples.append(entry)
            manifest["samples"] = samples
            self.write_manifest(manifest)
        return out_path

    def index_catbin_dir(
        self,
        *,
        cut_layer: int,
        model_name: str,
        provenance: dict[str, Any] | None = None,
        run_fingerprint: str | None = None,
        expected_sequences: dict[str, str | Sequence[int]] | None = None,
    ) -> dict[str, Any]:
        """Scan ``self.samples_dir`` (or ``self.root``) for ``*.catbin`` dumps and write ``manifest.json``.

        Validates every file's header, exact ``CATBIN01`` byte length, and ``input_ids``
        SHA-256 digest. When ``expected_sequences`` is provided (mapping ``sample_id`` to
        either an expected hex SHA-256 or token ID sequence), rejects missing, extra, or
        token-mismatched dumps.
        """
        self._require_writable("index_catbin_dir")
        scan_dir = self.samples_dir if any(self.samples_dir.glob("*.catbin")) else self.root
        entries = []
        found_hashes: dict[str, str] = {}
        for p in sorted(scan_dir.glob("*.catbin")):
            sid = _validate_sample_id(p.stem)
            has_logits = p.with_suffix(".logits.f32").is_file()
            fsize = p.stat().st_size
            with p.open("rb") as f:
                hdr = f.read(CATBIN_HEADER_SIZE)
                if len(hdr) != CATBIN_HEADER_SIZE:
                    raise ValueError(f"Truncated catbin header in {p}: got {len(hdr)} bytes")
                magic, cl, seq_len, hc, hidden, head_dim, idx_head_dim = struct.unpack(CATBIN_HEADER_FMT, hdr)
                if magic != CATBIN_MAGIC or cl != cut_layer:
                    raise ValueError(f"Invalid or mismatched catbin {p}: magic={magic!r}, cut_layer={cl}")
                want_size = _expected_catbin_size(seq_len, hc, hidden, head_dim, idx_head_dim)
                if fsize != want_size:
                    raise ValueError(f"Unexpected catbin size in {p}: got {fsize}, expected {want_size}")
                ids_bytes = f.read(seq_len * 4)
                if len(ids_bytes) != seq_len * 4:
                    raise ValueError(f"Truncated input_ids in {p}: got {len(ids_bytes)} bytes")
            ids_sha256 = hashlib.sha256(ids_bytes).hexdigest()
            found_hashes[sid] = ids_sha256
            entries.append(
                {
                    "id": sid,
                    "file": p.name,
                    "format": "catbin01",
                    "seq_len": int(seq_len),
                    "ids_sha256": ids_sha256,
                    "has_logits": has_logits,
                }
            )

        if expected_sequences is not None:
            want_map = {
                _validate_sample_id(sid): (val if isinstance(val, str) else sequence_ids_hash(val))
                for sid, val in expected_sequences.items()
            }
            missing = sorted(set(want_map) - set(found_hashes))
            extra = sorted(set(found_hashes) - set(want_map))
            if missing or extra:
                raise ValueError(
                    f"Boundary cache sample set mismatch under {scan_dir}: "
                    f"missing={len(missing)} (e.g. {missing[:5]}), extra={len(extra)} (e.g. {extra[:5]})"
                )
            bad = [sid for sid, want_h in want_map.items() if found_hashes[sid] != want_h]
            if bad:
                raise ValueError(
                    f"Boundary cache token-ID mismatch for {len(bad)} sample(s) under {scan_dir} "
                    f"(e.g. {bad[:5]}): cache does not match the prepared sequences"
                )

        manifest = {
            "format": "catpt-boundary-cache-v1",
            "model_name": model_name,
            "cut_layer": int(cut_layer),
            "run_fingerprint": run_fingerprint,
            "provenance": provenance or {},
            "samples": entries,
        }
        self.write_manifest(manifest)
        return manifest

    def validate_manifest(
        self,
        *,
        expected_cut_layer: int | None = None,
        expected_run_fingerprint: str | None = None,
        expected_provenance: dict[str, Any] | None = None,
        expected_sequences: dict[str, str | Sequence[int]] | None = None,
    ) -> dict[str, Any]:
        """Validate ``manifest.json`` (local or HTTP) against expected cut layer, run, provenance, and sequences."""
        if not self.exists():
            loc = self._base_url if self._base_url is not None else str(self.root)
            raise FileNotFoundError(
                f"BoundaryCache at {loc} is missing manifest.json; index/bind the cache before training"
            )
        manifest = self.read_manifest()
        if expected_cut_layer is not None:
            actual_cl = manifest.get("cut_layer")
            if actual_cl is None or int(actual_cl) != int(expected_cut_layer):
                raise ValueError(
                    f"BoundaryCache cut_layer mismatch: manifest has {actual_cl!r}, expected {expected_cut_layer}"
                )
        if expected_run_fingerprint is not None:
            actual_fp = manifest.get("run_fingerprint")
            if actual_fp != expected_run_fingerprint:
                raise ValueError(
                    f"BoundaryCache run_fingerprint mismatch: manifest has {actual_fp!r}, "
                    f"expected {expected_run_fingerprint!r}"
                )
        if expected_provenance:
            actual_prov = manifest.get("provenance") or {}
            for key, want_val in expected_provenance.items():
                if want_val is None:
                    continue
                got_val = actual_prov.get(key)
                if got_val != want_val:
                    raise ValueError(
                        f"BoundaryCache provenance mismatch for {key!r}: manifest has {got_val!r}, "
                        f"expected {want_val!r}"
                    )
        if expected_sequences is not None:
            by_id = self._manifest_index or {}
            missing = []
            mismatched = []
            for sid, want in expected_sequences.items():
                safe = _validate_sample_id(sid)
                entry = by_id.get(safe)
                if entry is None:
                    missing.append(safe)
                    continue
                want_h = want if isinstance(want, str) else sequence_ids_hash(want)
                got_h = entry.get("ids_sha256")
                if got_h != want_h:
                    mismatched.append((safe, got_h, want_h))
            if missing:
                raise ValueError(
                    f"BoundaryCache manifest missing {len(missing)} required sample(s) (e.g. {missing[:5]})"
                )
            if mismatched:
                sample0 = mismatched[0]
                raise ValueError(
                    f"BoundaryCache manifest sequence hash mismatch for {len(mismatched)} sample(s) "
                    f"(e.g. {sample0[0]}: manifest={sample0[1]!r}, expected={sample0[2]!r})"
                )
        return manifest

    def load_sample(
        self,
        sample_id: str,
        *,
        expected_cut_layer: int | None = None,
        expected_run_fingerprint: str | None = None,
        expected_ids_sha256: str | None = None,
        require_in_manifest: bool = True,
        device: str | torch.device = "cpu",
    ) -> dict[str, torch.Tensor]:
        safe = _validate_sample_id(sample_id)
        manifest, by_id = self._get_optional_manifest()
        manifest_entry: dict[str, Any] | None = None
        if manifest is not None:
            if expected_cut_layer is not None:
                m_cl = manifest.get("cut_layer")
                if m_cl is not None and int(m_cl) != int(expected_cut_layer):
                    raise ValueError(
                        f"BoundaryCache manifest cut_layer mismatch: got {int(m_cl)}, expected {expected_cut_layer}"
                    )
            if expected_run_fingerprint is not None:
                m_fp = manifest.get("run_fingerprint")
                if m_fp != expected_run_fingerprint:
                    raise ValueError(
                        f"BoundaryCache manifest run_fingerprint mismatch: got {m_fp!r}, "
                        f"expected {expected_run_fingerprint!r}"
                    )
            manifest_entry = by_id.get(safe)
            if require_in_manifest and manifest_entry is None:
                raise KeyError(
                    f"Sample {safe!r} is not listed in BoundaryCache manifest "
                    f"(refusing to load unindexed or stale sample file)"
                )
        elif expected_run_fingerprint is not None:
            raise FileNotFoundError(
                f"Cannot verify expected_run_fingerprint={expected_run_fingerprint!r}: manifest.json is missing"
            )

        if self._base_url is not None:
            prefix = ""
            raw = self._http_get(f"{safe}.catbin", optional=True)
            if raw is None:
                prefix = "samples/"
                raw = self._http_get(f"samples/{safe}.catbin")
            assert raw is not None
            lraw = self._http_get(f"{prefix}{safe}.logits.f32", optional=True)
            out = load_catbin_bytes(
                raw,
                logits_raw=lraw,
                expected_cut_layer=expected_cut_layer,
                device=device,
                source=f"{self._base_url}/{prefix}{safe}.catbin",
            )
        else:
            sf = self.sample_path(safe)
            if sf.is_file():
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    sf_meta = f.metadata() or {}
                if "sample_id" in sf_meta and sf_meta["sample_id"] != safe:
                    raise ValueError(
                        f"Safetensors sample_id mismatch in {sf}: metadata has {sf_meta['sample_id']!r}, expected {safe!r}"
                    )
                if expected_cut_layer is not None:
                    actual_cl_raw = sf_meta.get("cut_layer")
                    if actual_cl_raw is None and manifest is not None:
                        actual_cl_raw = manifest.get("cut_layer")
                    if actual_cl_raw is None:
                        raise ValueError(
                            f"Safetensors sample {sf} has no cut_layer metadata (expected {expected_cut_layer})"
                        )
                    if int(actual_cl_raw) != int(expected_cut_layer):
                        raise ValueError(
                            f"Safetensors cut_layer mismatch in {sf}: got {int(actual_cl_raw)}, expected {expected_cut_layer}"
                        )
                if expected_run_fingerprint is not None:
                    actual_fp = sf_meta.get("run_fingerprint")
                    if actual_fp is not None and actual_fp != expected_run_fingerprint:
                        raise ValueError(
                            f"Safetensors run_fingerprint mismatch in {sf}: got {actual_fp!r}, "
                            f"expected {expected_run_fingerprint!r}"
                        )
                out = load_file(str(sf), device=str(device))
            else:
                cb = self.catbin_path(safe)
                if cb.is_file():
                    out = load_catbin(cb, expected_cut_layer=expected_cut_layer, device=device)
                else:
                    raise FileNotFoundError(
                        f"Sample {safe!r} not found as .safetensors or .catbin under {self.root}"
                    )

        want_ids_hash = expected_ids_sha256 or (manifest_entry.get("ids_sha256") if manifest_entry else None)
        if want_ids_hash is not None:
            if "input_ids" not in out:
                raise ValueError(f"Sample {safe!r} missing 'input_ids' tensor required to verify sequence hash")
            actual_ids_hash = sequence_ids_hash(out["input_ids"])
            if actual_ids_hash != want_ids_hash:
                raise ValueError(
                    f"Sequence token-ID hash mismatch for sample {safe!r}: "
                    f"got {actual_ids_hash[:12]}, expected {want_ids_hash[:12]}"
                )
        return out

    def list_samples(self) -> list[dict[str, Any]]:
        return list(self.read_manifest().get("samples", []))
