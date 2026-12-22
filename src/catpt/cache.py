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
CATBIN02_MAGIC = b"CATBIN02"
CATBIN03_MAGIC = b"CATBIN03"
CATBIN_MAGICS = (CATBIN_MAGIC, CATBIN02_MAGIC, CATBIN03_MAGIC)
CATBIN_HEADER_FMT = "<8s6I"
CATBIN_HEADER_SIZE = struct.calcsize(CATBIN_HEADER_FMT)  # 32 bytes
PRODUCER_FILENAME = "producer.json"
PRODUCER_FORMAT = "catpt-dump-producer-v1"
_CHECKPOINT_PROV_KEYS = ("config_sha256", "index_sha256", "chat_template_sha256", "weights_fingerprint")
_UNSET = object()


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


def _validate_rel_path(rel_path: str) -> str:
    if (
        not isinstance(rel_path, str)
        or not rel_path
        or rel_path.startswith("/")
        or "\\" in rel_path
        or "\x00" in rel_path
        or "?" in rel_path
        or "#" in rel_path
    ):
        raise ValueError(f"Invalid relative cache path {rel_path!r}")
    parts = [p for p in rel_path.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid relative cache path {rel_path!r}")
    return "/".join(parts)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compare_checkpoint_provenance(
    a: dict[str, Any] | None, b: dict[str, Any] | None
) -> list[tuple[str, Any, Any]]:
    if a is None or b is None:
        return []
    conflicts: list[tuple[str, Any, Any]] = []
    for key in _CHECKPOINT_PROV_KEYS:
        if key in a or key in b:
            if a.get(key) != b.get(key):
                conflicts.append((key, a.get(key), b.get(key)))
    return conflicts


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


def _catbin02_row_bytes(head_dim: int, idx_head_dim: int) -> tuple[int, int, int]:
    """Per-token byte widths (v_bytes, s_bytes, ik_bytes) for upstream TensorFold fp8_bf16 KV + FP8 index keys."""
    if head_dim <= 64 or (head_dim - 64) % 64 != 0:
        raise ValueError(f"CATBIN02 requires head_dim = 64*k + 64 (got {head_dim})")
    nope = head_dim - 64
    n_tiles = nope // 64
    v_bytes = nope + 64 * 2  # 448 e4m3 NoPE + 64 bf16 RoPE = 576 for head_dim=512
    s_bytes = ((n_tiles + 7) // 8) * 8  # 8-byte aligned UE8M0 tile scales (7 active + 1 pad = 8 for head_dim=512)
    ik_bytes = idx_head_dim + 4  # idx_head_dim e4m3 + 1 fp32 scale = 132 for idx_head_dim=128
    return v_bytes, s_bytes, ik_bytes


def _expected_catbin_size(
    t: int,
    hc: int,
    hidden: int,
    head_dim: int,
    idx_head_dim: int,
    *,
    magic: bytes = CATBIN_MAGIC,
) -> int:
    ids_b = t * 4
    h_b = t * hc * hidden * 2
    pre_b = t * hc * 4
    if magic == CATBIN_MAGIC:
        cc_b = t * (head_dim // 2)
        cs_b = t * (head_dim // 16)
        ic_b = t * (idx_head_dim // 2)
        is_b = t * (idx_head_dim // 32)
        return CATBIN_HEADER_SIZE + ids_b + h_b + pre_b + cc_b + cs_b + ic_b + is_b
    if magic == CATBIN02_MAGIC:
        v_b, s_b, ik_b = _catbin02_row_bytes(head_dim, idx_head_dim)
        return CATBIN_HEADER_SIZE + ids_b + h_b + pre_b + t * (v_b + s_b + ik_b)
    if magic == CATBIN03_MAGIC:
        if idx_head_dim <= 0:
            raise ValueError(f"CATBIN03 requires positive index_topk (got {idx_head_dim})")
        v_b, s_b, _ = _catbin02_row_bytes(head_dim, 128)
        n_comp = t // 2
        cidx_b = t * idx_head_dim * 4
        return CATBIN_HEADER_SIZE + ids_b + h_b + pre_b + n_comp * (v_b + s_b) + cidx_b
    raise ValueError(f"Unsupported catbin magic: {magic!r}")


def _decode_catbin02_kv(
    comp_v: torch.Tensor,
    comp_s: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """Exact PyTorch mirror of TensorFold ``rows.load_rows`` (fp8_bf16 KV -> bf16 [N, head_dim])."""
    t = comp_v.shape[0]
    if t == 0:
        return torch.empty((0, head_dim), dtype=torch.bfloat16)
    nope = head_dim - 64
    n_tiles = nope // 64
    nope_f32 = comp_v[:, :nope].contiguous().view(torch.float8_e4m3fn).to(torch.float32).reshape(t, n_tiles, 64)
    exps = comp_s[:, :n_tiles].to(torch.int32) - 127
    scales = torch.ldexp(torch.ones((t, n_tiles), dtype=torch.float32), exps)
    nope_bf16 = (nope_f32 * scales.unsqueeze(-1)).reshape(t, nope).to(torch.bfloat16)
    rope_u16 = comp_v[:, nope : nope + 128].contiguous().view(torch.uint16).reshape(t, 64)
    rope_bf16 = rope_u16.view(torch.bfloat16)
    return torch.cat((nope_bf16, rope_bf16), dim=-1).contiguous()


def _decode_catbin02_idx_keys(idx_k_fp8: torch.Tensor, idx_head_dim: int) -> torch.Tensor:
    """Exact PyTorch mirror of TensorFold ``rows.load_keys(KFP8=True)`` (u8 [T, D+4] -> bf16 [T, D])."""
    vals = idx_k_fp8[:, :idx_head_dim].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    scale = idx_k_fp8[:, idx_head_dim : idx_head_dim + 4].contiguous().view(torch.float32)
    return (vals * scale).to(torch.bfloat16).contiguous()


def load_catbin_bytes(
    raw: bytes,
    *,
    logits_raw: bytes | None = None,
    expected_cut_layer: int | None = None,
    expected_magic: bytes | None = None,
    expected_catbin_sha256: str | None = None,
    expected_logits_sha256: str | None = None,
    device: str | torch.device = "cpu",
    source: str = "<bytes>",
) -> dict[str, torch.Tensor]:
    """Parse ``CATBIN01`` or ``CATBIN02`` bytes (and optional ``.logits.f32``) into PyTorch tensors."""
    if expected_catbin_sha256 is not None:
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_catbin_sha256:
            raise ValueError(
                f"CATBIN SHA-256 mismatch in {source}: "
                f"got {actual_sha[:12]}, expected {expected_catbin_sha256[:12]}"
            )
    if len(raw) < CATBIN_HEADER_SIZE:
        raise ValueError(f"Truncated catbin data: {source}")
    magic, cut_layer, t, hc, hidden, head_dim, idx_head_dim = struct.unpack_from(CATBIN_HEADER_FMT, raw, 0)
    if magic not in CATBIN_MAGICS:
        raise ValueError(f"Bad catbin magic in {source}: {magic!r}")
    if expected_magic is not None and magic != expected_magic:
        raise ValueError(
            f"CATBIN magic mismatch in {source}: got {magic!r}, expected {expected_magic!r}"
        )
    if expected_cut_layer is not None and int(cut_layer) != int(expected_cut_layer):
        raise ValueError(f"CATBIN cut_layer mismatch in {source}: got {cut_layer}, expected {expected_cut_layer}")

    ids_b = t * 4
    h_b = t * hc * hidden * 2
    pre_b = t * hc * 4
    want = _expected_catbin_size(t, hc, hidden, head_dim, idx_head_dim, magic=magic)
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

    if magic == CATBIN_MAGIC:
        cc_b = t * (head_dim // 2)
        cs_b = t * (head_dim // 16)
        ic_b = t * (idx_head_dim // 2)
        is_b = t * (idx_head_dim // 32)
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
    elif magic == CATBIN02_MAGIC:
        v_b, s_b, ik_b = _catbin02_row_bytes(head_dim, idx_head_dim)
        comp_v = take_np(t * v_b, np.uint8, (t, v_b))
        comp_s = take_np(t * s_b, np.uint8, (t, s_b))
        idx_k_fp8 = take_np(t * ik_b, np.uint8, (t, ik_b))
        out = {
            "input_ids": ids,
            "h": h,
            "pre": pre,
            "comp_kv_20": _decode_catbin02_kv(comp_v, comp_s, head_dim),
            "idx_k_20": _decode_catbin02_idx_keys(idx_k_fp8, idx_head_dim),
        }
    else:
        # CATBIN03: ratio-2 compressed KV rows [T // 2, head_dim] + sanitized selection indices [T, index_topk]
        index_topk = int(idx_head_dim)
        n_comp = t // 2
        v_b, s_b, _ = _catbin02_row_bytes(head_dim, 128)
        comp_v = take_np(n_comp * v_b, np.uint8, (n_comp, v_b))
        comp_s = take_np(n_comp * s_b, np.uint8, (n_comp, s_b))
        cidx = take_np(t * index_topk * 4, "<i4", (t, index_topk)).to(dtype=torch.long)
        if t > 0:
            min_idx = int(cidx.min().item())
            max_idx = int(cidx.max().item())
            if min_idx < -1 or (n_comp == 0 and max_idx != -1) or (n_comp > 0 and max_idx >= n_comp):
                raise ValueError(
                    f"Out-of-range CATBIN03 cidx_prev values in {source}: "
                    f"min={min_idx}, max={max_idx}, n_comp={n_comp}"
                )
            max_vis = (torch.arange(t, dtype=torch.long) + 1) // 2
            if bool(((cidx >= 0) & (cidx >= max_vis[:, None])).any().item()):
                raise ValueError(
                    f"Non-causal CATBIN03 cidx_prev index in {source}: index exceeds (pos + 1) // 2"
                )
        out = {
            "input_ids": ids,
            "h": h,
            "pre": pre,
            "comp_kv_prev": _decode_catbin02_kv(comp_v, comp_s, head_dim),
            "cidx_prev": cidx,
        }

    if expected_logits_sha256 is not None:
        if logits_raw is None:
            raise FileNotFoundError(
                f"Reference logits sidecar missing for {source} "
                f"(expected SHA-256 {expected_logits_sha256[:12]})"
            )
        actual_lsha = hashlib.sha256(logits_raw).hexdigest()
        if actual_lsha != expected_logits_sha256:
            raise ValueError(
                f"Reference logits SHA-256 mismatch for {source}: "
                f"got {actual_lsha[:12]}, expected {expected_logits_sha256[:12]}"
            )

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
    discover_logits: bool = True,
    expected_cut_layer: int | None = None,
    expected_magic: bytes | None = None,
    expected_catbin_sha256: str | None = None,
    expected_logits_sha256: str | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Read a ``CATBIN01`` or ``CATBIN02`` boundary file (and optional ``.logits.f32``) into PyTorch tensors."""
    path = Path(catbin_path)
    raw = path.read_bytes()
    if logits_path is None and discover_logits:
        cand = path.with_suffix(".logits.f32")
        if cand.is_file():
            logits_path = cand
    lraw = Path(logits_path).read_bytes() if (logits_path is not None and Path(logits_path).is_file()) else None
    return load_catbin_bytes(
        raw,
        logits_raw=lraw,
        expected_cut_layer=expected_cut_layer,
        expected_magic=expected_magic,
        expected_catbin_sha256=expected_catbin_sha256,
        expected_logits_sha256=expected_logits_sha256,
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
            self.producer_path = self.root / PRODUCER_FILENAME
            self.samples_dir = self.root / "samples"
        else:
            self._base_url = None
            self.root = Path(root)
            self.manifest_path = self.root / "manifest.json"
            self.producer_path = self.root / PRODUCER_FILENAME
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
        if (self.manifest_path.exists() or self.producer_path.exists() or stale) and not overwrite:
            raise FileExistsError(
                f"BoundaryCache at {self.root} already contains manifest, producer metadata, or "
                f"{len(stale)} sample file(s); pass overwrite=True to reset the directory cleanly"
            )
        if overwrite:
            for p in stale:
                p.unlink(missing_ok=True)
            self.producer_path.unlink(missing_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "format": "catpt-boundary-cache-v1",
            "model_name": model_name,
            "cut_layer": int(cut_layer),
            "run_fingerprint": run_fingerprint,
            "binding_mode": "direct_writer",
            "producer_verified": True,
            "provenance": provenance or {},
            "samples": [],
        }
        self.write_manifest(manifest)

    def _scan_catbin_files(self) -> list[tuple[str, Path, str, Path | None, str | None]]:
        """Scan both cache root and ``samples/`` for ``.catbin`` files, rejecting duplicates across locations."""
        by_sid: dict[str, tuple[Path, str]] = {}
        scan_dirs: list[Path] = []
        if self.root.is_dir():
            scan_dirs.append(self.root)
        if self.samples_dir.is_dir():
            scan_dirs.append(self.samples_dir)

        for scan_dir in scan_dirs:
            for p in sorted(scan_dir.glob("*.catbin")):
                sid = _validate_sample_id(p.stem)
                rel = _validate_rel_path(p.relative_to(self.root).as_posix())
                if sid in by_sid:
                    prev_p, _ = by_sid[sid]
                    raise ValueError(
                        f"Conflicting duplicate sample_id {sid!r} found in multiple cache locations: "
                        f"{prev_p} and {p}; remove stale duplicates before indexing"
                    )
                by_sid[sid] = (p, rel)

        # Also detect conflicting duplicate .logits.f32 files across cache root and samples/
        logits_by_sid: dict[str, tuple[Path, str]] = {}
        for scan_dir in scan_dirs:
            for lp in sorted(scan_dir.glob("*.logits.f32")):
                sid = _validate_sample_id(lp.name[: -len(".logits.f32")])
                lrel = _validate_rel_path(lp.relative_to(self.root).as_posix())
                if sid in logits_by_sid:
                    prev_lp, _ = logits_by_sid[sid]
                    raise ValueError(
                        f"Conflicting duplicate logits file for sample_id {sid!r}: {prev_lp} and {lp}"
                    )
                logits_by_sid[sid] = (lp, lrel)

        out: list[tuple[str, Path, str, Path | None, str | None]] = []
        for sid in sorted(by_sid):
            p, rel = by_sid[sid]
            lp_entry = logits_by_sid.get(sid)
            lp: Path | None = None
            lrel: str | None = None
            if lp_entry is not None:
                lp, lrel = lp_entry
                if lp.parent != p.parent:
                    raise ValueError(
                        f"Misplaced logits file for sample_id {sid!r}: boundary is {p} but logits is {lp}"
                    )
            out.append((sid, p, rel, lp, lrel))
        return out

    def write_producer_metadata(
        self,
        *,
        cut_layer: int,
        producer: str,
        checkpoint_provenance: dict[str, Any] | None = None,
        overlay_provenance: dict[str, Any] | None = None,
        lora_overlay_provenance: dict[str, Any] | None = None,
        manifest_sha256: str | None = None,
        sample_files: dict[str, dict[str, Any]] | None = None,
        extra: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Record dump-time producer identity and raw ``.catbin`` file digests into ``producer.json``."""
        self._require_writable("write_producer_metadata")
        if self.producer_path.exists() and not overwrite:
            raise FileExistsError(
                f"BoundaryCache at {self.root} already has {PRODUCER_FILENAME}; "
                "refusing to overwrite dump-time producer provenance without overwrite=True"
            )
        if sample_files is None:
            scanned = self._scan_catbin_files()
            sample_files = {}
            for sid, path, rel, lp, lrel in scanned:
                rec: dict[str, Any] = {
                    "file": rel,
                    "size": int(path.stat().st_size),
                    "sha256": _sha256_file(path),
                }
                if lp is not None and lrel is not None:
                    rec["logits_file"] = lrel
                    rec["logits_size"] = int(lp.stat().st_size)
                    rec["logits_sha256"] = _sha256_file(lp)
                sample_files[sid] = rec
        # Also record standalone *.logits.f32 files (e.g. logits-only post-training parity dumps)
        logits_files: dict[str, dict[str, Any]] = {}
        scan_dirs = [d for d in (self.root, self.samples_dir) if d.is_dir()]
        for scan_dir in scan_dirs:
            for lp in sorted(scan_dir.glob("*.logits.f32")):
                sid = _validate_sample_id(lp.name[: -len(".logits.f32")])
                lrel = _validate_rel_path(lp.relative_to(self.root).as_posix())
                if sid in logits_files:
                    raise ValueError(
                        f"Conflicting duplicate logits file for sample_id {sid!r}: "
                        f"{logits_files[sid]['file']} and {lrel}"
                    )
                logits_files[sid] = {
                    "file": lrel,
                    "size": int(lp.stat().st_size),
                    "sha256": _sha256_file(lp),
                }
        payload: dict[str, Any] = {
            "format": PRODUCER_FORMAT,
            "producer": str(producer),
            "cut_layer": int(cut_layer),
            "checkpoint_provenance": checkpoint_provenance,
            "overlay_provenance": overlay_provenance,
            "lora_overlay_provenance": lora_overlay_provenance,
            "manifest_sha256": manifest_sha256,
            "sample_files": sample_files,
        }
        if logits_files:
            payload["logits_files"] = logits_files
        if extra:
            payload["extra"] = dict(extra)
        _atomic_write_text(self.producer_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return payload

    def read_producer_metadata(self) -> dict[str, Any] | None:
        """Read dump-time ``producer.json`` (local or HTTP), returning ``None`` if absent."""
        if self._base_url is not None:
            raw = self._http_get(PRODUCER_FILENAME, optional=True)
            if raw is None:
                return None
            meta = json.loads(raw.decode("utf-8"))
        else:
            if not self.producer_path.is_file():
                return None
            meta = json.loads(self.producer_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("format") != PRODUCER_FORMAT:
            raise ValueError(
                f"Malformed {PRODUCER_FILENAME} in BoundaryCache: expected format {PRODUCER_FORMAT!r}"
            )
        return meta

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
            rel_out = _validate_rel_path(out_path.relative_to(self.root).as_posix())
            entry: dict[str, Any] = {
                "id": safe,
                "file": rel_out,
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
        require_producer: bool = False,
        expected_checkpoint_provenance: dict[str, Any] | None = None,
        expected_overlay_provenance: Any = _UNSET,
        allow_lora_overlay: bool = False,
    ) -> dict[str, Any]:
        """Scan cache root and ``samples/`` for ``*.catbin`` dumps and write ``manifest.json``.

        - Rejects duplicate sample IDs across cache root and ``samples/`` and records canonical
          relative paths in every manifest entry so local and HTTP readers load the exact same file.
        - Refuses incompatible rebinding of an already-bound cache (different ``run_fingerprint``,
          ``cut_layer``, or checkpoint/overlay provenance).
        - Validates every file's header, exact ``CATBIN01`` byte length, ``input_ids`` SHA-256,
          and raw ``.catbin`` file SHA-256.
        - Verifies dump-time ``producer.json`` whenever present (and requires it when
          ``require_producer=True``); caches indexed without ``producer.json`` are explicitly
          marked ``producer_verified=False`` (``binding_mode='post_hoc_unverified'``).
        """
        self._require_writable("index_catbin_dir")
        prov_dict = dict(provenance or {})
        eff_ckpt_prov = (
            expected_checkpoint_provenance
            if expected_checkpoint_provenance is not None
            else prov_dict.get("checkpoint_provenance")
        )
        if expected_overlay_provenance is _UNSET:
            eff_ov_prov = prov_dict["overlay_provenance"] if "overlay_provenance" in prov_dict else _UNSET
        else:
            eff_ov_prov = expected_overlay_provenance

        # 1. Refuse incompatible rebinding of an already-bound cache manifest.
        existing_manifest: dict[str, Any] | None = None
        if self.manifest_path.is_file():
            existing_manifest = self.read_manifest()
            ex_cl = existing_manifest.get("cut_layer")
            if ex_cl is not None and int(ex_cl) != int(cut_layer):
                raise ValueError(
                    f"Cannot rebind BoundaryCache at {self.root}: existing cut_layer={ex_cl!r} "
                    f"conflicts with requested cut_layer={cut_layer}"
                )
            ex_fp = existing_manifest.get("run_fingerprint")
            if ex_fp is not None and run_fingerprint != ex_fp:
                raise ValueError(
                    f"Cannot rebind BoundaryCache at {self.root}: already bound to "
                    f"run_fingerprint={ex_fp!r}, refusing to relabel existing activations as {run_fingerprint!r}"
                )
            ex_prov = existing_manifest.get("provenance") or {}
            if isinstance(ex_prov, dict):
                if ex_prov.get("prep_fingerprint") is not None and prov_dict.get("prep_fingerprint") is not None:
                    if ex_prov["prep_fingerprint"] != prov_dict["prep_fingerprint"]:
                        raise ValueError(
                            f"Cannot rebind BoundaryCache at {self.root}: existing prep_fingerprint="
                            f"{ex_prov['prep_fingerprint']!r} conflicts with {prov_dict['prep_fingerprint']!r}"
                        )
                ckpt_conflicts = _compare_checkpoint_provenance(
                    ex_prov.get("checkpoint_provenance"), eff_ckpt_prov
                )
                if ckpt_conflicts:
                    raise ValueError(
                        f"Cannot rebind BoundaryCache at {self.root}: existing checkpoint_provenance "
                        f"conflicts with requested checkpoint ({ckpt_conflicts})"
                    )
                if (
                    "overlay_provenance" in ex_prov
                    and eff_ov_prov is not _UNSET
                    and ex_prov["overlay_provenance"] != eff_ov_prov
                ):
                    raise ValueError(
                        f"Cannot rebind BoundaryCache at {self.root}: existing overlay_provenance="
                        f"{ex_prov['overlay_provenance']!r} conflicts with {eff_ov_prov!r}"
                    )

        # 2. Scan both root and samples/, rejecting conflicting duplicates, and hash every .catbin.
        scanned = self._scan_catbin_files()
        entries: list[dict[str, Any]] = []
        found_hashes: dict[str, str] = {}
        found_files: dict[str, dict[str, Any]] = {}
        for sid, p, rel, lp, lrel in scanned:
            has_logits = lp is not None
            fsize = p.stat().st_size
            file_hasher = hashlib.sha256()
            with p.open("rb") as f:
                hdr = f.read(CATBIN_HEADER_SIZE)
                if len(hdr) != CATBIN_HEADER_SIZE:
                    raise ValueError(f"Truncated catbin header in {p}: got {len(hdr)} bytes")
                file_hasher.update(hdr)
                magic, cl, seq_len, hc, hidden, head_dim, idx_head_dim = struct.unpack(CATBIN_HEADER_FMT, hdr)
                if magic not in CATBIN_MAGICS or cl != cut_layer:
                    raise ValueError(f"Invalid or mismatched catbin {p}: magic={magic!r}, cut_layer={cl}")
                want_size = _expected_catbin_size(seq_len, hc, hidden, head_dim, idx_head_dim, magic=magic)
                if fsize != want_size:
                    raise ValueError(f"Unexpected catbin size in {p}: got {fsize}, expected {want_size}")
                ids_bytes = f.read(seq_len * 4)
                if len(ids_bytes) != seq_len * 4:
                    raise ValueError(f"Truncated input_ids in {p}: got {len(ids_bytes)} bytes")
                file_hasher.update(ids_bytes)
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    file_hasher.update(chunk)
            ids_sha256 = hashlib.sha256(ids_bytes).hexdigest()
            catbin_sha256 = file_hasher.hexdigest()
            found_hashes[sid] = ids_sha256
            found_files[sid] = {"file": rel, "size": int(fsize), "sha256": catbin_sha256}
            entry: dict[str, Any] = {
                "id": sid,
                "file": rel,
                "format": (
                    "catbin01"
                    if magic == CATBIN_MAGIC
                    else ("catbin02" if magic == CATBIN02_MAGIC else "catbin03")
                ),
                "seq_len": int(seq_len),
                "ids_sha256": ids_sha256,
                "catbin_sha256": catbin_sha256,
                "has_logits": has_logits,
            }
            if lrel is not None:
                logits_sha256 = _sha256_file(lp)  # type: ignore[arg-type]
                entry["logits_file"] = lrel
                entry["logits_sha256"] = logits_sha256
                found_files[sid]["logits_file"] = lrel
                found_files[sid]["logits_sha256"] = logits_sha256
            entries.append(entry)

        if expected_sequences is not None:
            want_map = {
                _validate_sample_id(sid): (val if isinstance(val, str) else sequence_ids_hash(val))
                for sid, val in expected_sequences.items()
            }
            missing = sorted(set(want_map) - set(found_hashes))
            extra = sorted(set(found_hashes) - set(want_map))
            if missing or extra:
                raise ValueError(
                    f"Boundary cache sample set mismatch under {self.root}: "
                    f"missing={len(missing)} (e.g. {missing[:5]}), extra={len(extra)} (e.g. {extra[:5]})"
                )
            bad = [sid for sid, want_h in want_map.items() if found_hashes[sid] != want_h]
            if bad:
                raise ValueError(
                    f"Boundary cache token-ID mismatch for {len(bad)} sample(s) under {self.root} "
                    f"(e.g. {bad[:5]}): cache does not match the prepared sequences"
                )

        # If re-indexing an already-bound cache idempotently, verify existing sample digests didn't drift.
        if existing_manifest is not None and existing_manifest.get("samples"):
            prev_by_id = {str(s["id"]): s for s in existing_manifest["samples"] if "id" in s}
            if set(prev_by_id) != set(found_files):
                raise ValueError(
                    f"Cannot rebind BoundaryCache at {self.root}: on-disk sample set differs from existing manifest"
                )
            for sid, prev_entry in prev_by_id.items():
                if prev_entry.get("catbin_sha256") and prev_entry["catbin_sha256"] != found_files[sid]["sha256"]:
                    raise ValueError(
                        f"Cannot rebind BoundaryCache at {self.root}: sample {sid!r} activation bytes changed"
                    )
                if prev_entry.get("logits_sha256") and prev_entry["logits_sha256"] != found_files[sid].get("logits_sha256"):
                    raise ValueError(
                        f"Cannot rebind BoundaryCache at {self.root}: sample {sid!r} reference logits changed"
                    )
                if prev_entry.get("ids_sha256") and prev_entry["ids_sha256"] != found_hashes[sid]:
                    raise ValueError(
                        f"Cannot rebind BoundaryCache at {self.root}: sample {sid!r} token IDs changed"
                    )

        # 3. Verify dump-time producer.json when present (or enforce its presence if require_producer=True).
        producer_meta = self.read_producer_metadata()
        producer_verified = False
        binding_mode = "post_hoc_unverified"
        producer_fp: str | None = None
        if producer_meta is None:
            if require_producer:
                raise FileNotFoundError(
                    f"BoundaryCache at {self.root} is missing dump-time {PRODUCER_FILENAME}; "
                    "cannot independently verify which checkpoint/overlay produced these activations. "
                    "Re-dump with producer metadata or explicitly opt in with allow_unverified_producer=True "
                    "for historical/raw caches."
                )
            if existing_manifest is not None and existing_manifest.get("producer_verified") is True:
                raise ValueError(
                    f"Cannot downgrade producer-verified BoundaryCache at {self.root}: {PRODUCER_FILENAME} is missing"
                )
        else:
            if int(producer_meta.get("cut_layer", -1)) != int(cut_layer):
                raise ValueError(
                    f"Producer metadata cut_layer mismatch in {self.producer_path}: "
                    f"producer recorded {producer_meta.get('cut_layer')!r}, requested {cut_layer}"
                )
            prod_ckpt = producer_meta.get("checkpoint_provenance")
            if eff_ckpt_prov is not None:
                if not isinstance(prod_ckpt, dict) or not prod_ckpt:
                    raise ValueError(
                        f"Producer metadata in {self.producer_path} is missing checkpoint_provenance"
                    )
                ckpt_conflicts = _compare_checkpoint_provenance(prod_ckpt, eff_ckpt_prov)
                if ckpt_conflicts:
                    raise ValueError(
                        f"Producer checkpoint mismatch in {self.producer_path}: "
                        f"activations were dumped by a different checkpoint ({ckpt_conflicts})"
                    )
            if eff_ov_prov is not _UNSET and producer_meta.get("overlay_provenance") != eff_ov_prov:
                raise ValueError(
                    f"Producer overlay mismatch in {self.producer_path}: "
                    f"producer recorded {producer_meta.get('overlay_provenance')!r}, requested {eff_ov_prov!r}"
                )
            if not allow_lora_overlay and producer_meta.get("lora_overlay_provenance") is not None:
                raise ValueError(
                    f"Producer metadata in {self.producer_path} records a non-null lora_overlay_provenance "
                    "(adapted parity dump); refusing to bind as a base training cache"
                )
            prod_samples = producer_meta.get("sample_files")
            if not isinstance(prod_samples, dict) or not prod_samples:
                raise ValueError(
                    f"Producer metadata in {self.producer_path} is missing per-sample file digests ('sample_files')"
                )
            if set(prod_samples) != set(found_files):
                missing_p = sorted(set(prod_samples) - set(found_files))
                extra_p = sorted(set(found_files) - set(prod_samples))
                raise ValueError(
                    f"Producer sample set mismatch in {self.producer_path}: "
                    f"missing={len(missing_p)} (e.g. {missing_p[:5]}), extra={len(extra_p)} (e.g. {extra_p[:5]})"
                )
            for sid, rec in found_files.items():
                prec = prod_samples[sid]
                want_sha = prec.get("sha256") if isinstance(prec, dict) else prec
                if not isinstance(want_sha, str) or rec["sha256"] != want_sha:
                    raise ValueError(
                        f"Producer file SHA-256 mismatch for sample {sid!r} in {self.producer_path}: "
                        f"on-disk {rec['sha256'][:12]} != producer {str(want_sha)[:12]}"
                    )
                if isinstance(prec, dict) and prec.get("file") is not None:
                    if _validate_rel_path(str(prec["file"])) != rec["file"]:
                        raise ValueError(
                            f"Producer relative path mismatch for sample {sid!r}: "
                            f"on-disk {rec['file']!r} != producer {prec['file']!r}"
                        )
                want_lsha = prec.get("logits_sha256") if isinstance(prec, dict) else None
                got_lsha = rec.get("logits_sha256")
                if got_lsha != want_lsha:
                    raise ValueError(
                        f"Producer logits SHA-256 mismatch for sample {sid!r} in {self.producer_path}: "
                        f"on-disk {str(got_lsha)[:12]} != producer {str(want_lsha)[:12]}"
                    )
            producer_verified = True
            binding_mode = "producer_verified"
            producer_fp = compute_run_fingerprint(producer_meta)

        manifest = {
            "format": "catpt-boundary-cache-v1",
            "model_name": model_name,
            "cut_layer": int(cut_layer),
            "run_fingerprint": run_fingerprint,
            "binding_mode": binding_mode,
            "producer_verified": producer_verified,
            "producer_fingerprint": producer_fp,
            "provenance": prov_dict,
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
        require_producer_verified: bool = False,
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
        if require_producer_verified:
            if manifest.get("producer_verified") is not True:
                raise ValueError(
                    f"BoundaryCache manifest has producer_verified={manifest.get('producer_verified')!r} "
                    f"(binding_mode={manifest.get('binding_mode')!r}): post-hoc binding metadata is not "
                    "independently verified dump-time producer provenance. Re-dump with producer.json or "
                    "explicitly opt in with --allow-unverified-producer."
                )
            bmode = manifest.get("binding_mode")
            if bmode == "producer_verified":
                prod_meta = self.read_producer_metadata()
                if prod_meta is None:
                    raise FileNotFoundError(
                        f"BoundaryCache manifest claims producer_verified=True but {PRODUCER_FILENAME} is missing"
                    )
                got_pfp = compute_run_fingerprint(prod_meta)
                if manifest.get("producer_fingerprint") != got_pfp:
                    raise ValueError(
                        f"BoundaryCache {PRODUCER_FILENAME} digest mismatch against manifest producer_fingerprint"
                    )
                if expected_cut_layer is not None and int(prod_meta.get("cut_layer", -1)) != int(expected_cut_layer):
                    raise ValueError(
                        f"BoundaryCache {PRODUCER_FILENAME} cut_layer mismatch: "
                        f"{prod_meta.get('cut_layer')!r} != {expected_cut_layer}"
                    )
                prod_samples = prod_meta.get("sample_files")
                if not isinstance(prod_samples, dict) or not prod_samples:
                    raise ValueError(
                        f"BoundaryCache {PRODUCER_FILENAME} is missing per-sample digests ('sample_files')"
                    )
                by_id = self._manifest_index or {}
                if set(by_id) != set(prod_samples):
                    raise ValueError(
                        f"BoundaryCache manifest sample set does not match {PRODUCER_FILENAME} sample_files"
                    )
                for sid, prec in prod_samples.items():
                    entry = by_id[sid]
                    want_sha = prec.get("sha256") if isinstance(prec, dict) else prec
                    if not isinstance(want_sha, str) or entry.get("catbin_sha256") != want_sha:
                        raise ValueError(
                            f"BoundaryCache manifest catbin_sha256 mismatch against {PRODUCER_FILENAME} "
                            f"for sample {sid!r}"
                        )
                    if isinstance(prec, dict) and prec.get("file") is not None:
                        raw_mf = entry.get("file")
                        if not raw_mf or _validate_rel_path(str(raw_mf)) != _validate_rel_path(str(prec["file"])):
                            raise ValueError(
                                f"BoundaryCache manifest file path mismatch against {PRODUCER_FILENAME} "
                                f"for sample {sid!r}"
                            )
                    want_lsha = prec.get("logits_sha256") if isinstance(prec, dict) else None
                    if entry.get("logits_sha256") != want_lsha:
                        raise ValueError(
                            f"BoundaryCache manifest logits_sha256 mismatch against {PRODUCER_FILENAME} "
                            f"for sample {sid!r}"
                        )
                    has_lf = entry.get("logits_file") is not None
                    if has_lf != (want_lsha is not None):
                        raise ValueError(
                            f"BoundaryCache manifest logits_file/logits_sha256 mismatch for sample {sid!r}"
                        )
                    if isinstance(prec, dict) and prec.get("logits_file") is not None:
                        raw_lf = entry.get("logits_file")
                        if not raw_lf or _validate_rel_path(str(raw_lf)) != _validate_rel_path(str(prec["logits_file"])):
                            raise ValueError(
                                f"BoundaryCache manifest logits_file path mismatch against {PRODUCER_FILENAME} "
                                f"for sample {sid!r}"
                            )
            elif bmode == "direct_writer":
                for s in manifest.get("samples", []):
                    fmt = s.get("format")
                    rel_file = str(s.get("file") or "")
                    if fmt != "safetensors" or not rel_file.endswith(".safetensors"):
                        raise ValueError(
                            f"BoundaryCache manifest uses binding_mode='direct_writer' with non-safetensors "
                            f"sample {s.get('id')!r} (format={fmt!r}, file={rel_file!r})"
                        )
            else:
                raise ValueError(
                    f"BoundaryCache manifest has unsupported producer-verified binding_mode={bmode!r}"
                )
        if expected_provenance:
            actual_prov = manifest.get("provenance") or {}
            for key, want_val in expected_provenance.items():
                if want_val is None and key != "overlay_provenance":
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

    def _resolve_manifest_paths(
        self, safe: str, manifest_entry: dict[str, Any] | None
    ) -> tuple[str | None, str | None, str | None]:
        """Return ``(rel_file, rel_logits_file, fmt)`` from a manifest entry when present."""
        if manifest_entry is None:
            return None, None, None
        fmt = manifest_entry.get("format")
        raw_file = manifest_entry.get("file")
        if not raw_file:
            return None, None, fmt
        rel_file = _validate_rel_path(str(raw_file))
        raw_logits = manifest_entry.get("logits_file")
        rel_logits: str | None = None
        if raw_logits:
            rel_logits = _validate_rel_path(str(raw_logits))
        elif rel_file.endswith(".catbin") and "catbin_sha256" not in manifest_entry:
            rel_logits = rel_file[: -len(".catbin")] + ".logits.f32"
        return rel_file, rel_logits, fmt

    def load_sample(
        self,
        sample_id: str,
        *,
        expected_cut_layer: int | None = None,
        expected_run_fingerprint: str | None = None,
        expected_ids_sha256: str | None = None,
        expected_catbin_sha256: str | None = None,
        expected_logits_sha256: str | None = None,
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

        want_catbin_sha256 = expected_catbin_sha256
        if want_catbin_sha256 is None and manifest_entry is not None:
            raw_csha = manifest_entry.get("catbin_sha256")
            if raw_csha is not None:
                want_catbin_sha256 = str(raw_csha)
        elif (
            want_catbin_sha256 is not None
            and manifest_entry is not None
            and manifest_entry.get("catbin_sha256") is not None
            and str(manifest_entry["catbin_sha256"]) != want_catbin_sha256
        ):
            raise ValueError(
                f"BoundaryCache manifest catbin_sha256 mismatch for {safe!r}: "
                f"manifest has {str(manifest_entry['catbin_sha256'])[:12]}, expected {want_catbin_sha256[:12]}"
            )

        want_logits_sha256 = expected_logits_sha256
        if want_logits_sha256 is None and manifest_entry is not None:
            raw_lsha = manifest_entry.get("logits_sha256")
            if raw_lsha is not None:
                want_logits_sha256 = str(raw_lsha)
        elif (
            want_logits_sha256 is not None
            and manifest_entry is not None
            and manifest_entry.get("logits_sha256") is not None
            and str(manifest_entry["logits_sha256"]) != want_logits_sha256
        ):
            raise ValueError(
                f"BoundaryCache manifest logits_sha256 mismatch for {safe!r}: "
                f"manifest has {str(manifest_entry['logits_sha256'])[:12]}, expected {want_logits_sha256[:12]}"
            )

        rel_file, rel_logits, entry_fmt = self._resolve_manifest_paths(safe, manifest_entry)
        expected_magic: bytes | None = None
        if entry_fmt == "catbin01":
            expected_magic = CATBIN_MAGIC
        elif entry_fmt == "catbin02":
            expected_magic = CATBIN02_MAGIC
        elif entry_fmt == "catbin03":
            expected_magic = CATBIN03_MAGIC
        producer_bound_entry = manifest_entry is not None and "catbin_sha256" in manifest_entry

        if self._base_url is not None:
            if rel_file is not None:
                if not rel_file.endswith(".catbin"):
                    raise ValueError(
                        f"HTTP BoundaryCache only streams .catbin samples; manifest listed {rel_file!r}"
                    )
                raw = self._http_get(rel_file, optional=True)
                if raw is None and "/" not in rel_file:
                    # Legacy manifest fallback when old indexer wrote basename without 'samples/' prefix
                    legacy_rel = f"samples/{rel_file}"
                    raw = self._http_get(legacy_rel)
                    rel_file = legacy_rel
                    if rel_logits is not None and "/" not in rel_logits:
                        rel_logits = f"samples/{rel_logits}"
                elif raw is None:
                    raise FileNotFoundError(f"Manifest-indexed sample not found over HTTP: {self._base_url}/{rel_file}")
                assert raw is not None
                lraw = self._http_get(rel_logits, optional=True) if rel_logits else None
                out = load_catbin_bytes(
                    raw,
                    logits_raw=lraw,
                    expected_cut_layer=expected_cut_layer,
                    expected_magic=expected_magic,
                    expected_catbin_sha256=want_catbin_sha256,
                    expected_logits_sha256=want_logits_sha256,
                    device=device,
                    source=f"{self._base_url}/{rel_file}",
                )
            else:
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
                    expected_catbin_sha256=want_catbin_sha256,
                    expected_logits_sha256=want_logits_sha256,
                    device=device,
                    source=f"{self._base_url}/{prefix}{safe}.catbin",
                )
        else:
            sf: Path | None = None
            cb: Path | None = None
            cb_logits: Path | None = None
            if rel_file is not None:
                target = self.root / rel_file
                if not target.is_file() and "/" not in rel_file:
                    # Legacy manifest fallback (old manifests wrote basename without 'samples/' prefix)
                    sub_target = self.samples_dir / rel_file
                    if sub_target.is_file():
                        target = sub_target
                        if rel_logits is not None:
                            rel_logits = f"samples/{rel_logits}"
                elif "/" not in rel_file and (self.samples_dir / rel_file).is_file() and target.is_file():
                    raise ValueError(
                        f"Ambiguous legacy manifest entry {rel_file!r} for sample {safe!r}: "
                        f"exists in both {target} and {self.samples_dir / rel_file}"
                    )
                if entry_fmt == "safetensors" or target.suffix == ".safetensors":
                    sf = target
                else:
                    cb = target
                    cb_logits = (self.root / rel_logits) if rel_logits is not None else None
            else:
                cand_sf = self.sample_path(safe)
                if cand_sf.is_file():
                    sf = cand_sf
                else:
                    root_cb = self.root / f"{safe}.catbin"
                    sub_cb = self.samples_dir / f"{safe}.catbin"
                    if root_cb.is_file() and sub_cb.is_file():
                        raise ValueError(
                            f"Ambiguous duplicate .catbin files for sample {safe!r}: {root_cb} and {sub_cb}"
                        )
                    cb = sub_cb if sub_cb.is_file() else root_cb

            if sf is not None and sf.is_file():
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
            elif cb is not None and cb.is_file():
                out = load_catbin(
                    cb,
                    logits_path=cb_logits,
                    discover_logits=not producer_bound_entry,
                    expected_cut_layer=expected_cut_layer,
                    expected_magic=expected_magic,
                    expected_catbin_sha256=want_catbin_sha256,
                    expected_logits_sha256=want_logits_sha256,
                    device=device,
                )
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
