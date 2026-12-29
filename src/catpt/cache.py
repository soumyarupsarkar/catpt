"""Canonical `.safetensors`-only boundary activation cache (local + read-only HTTP streaming).

Every cached boundary sample is stored atomically as an immutable ``.safetensors`` file
alongside an optional **separate** ``.logits.safetensors`` reference file so training
loads never implicitly download reference logits:

    <cache_dir>/
      manifest.json                       # Finalized atomically LAST (BoundarySpec + digests)
      producer.json                       # Dump-time provenance & per-file SHA-256s
      samples/
        <id>.safetensors                  # Boundary tensors (input_ids + spec tensors)
        <id>.logits.safetensors           # Optional reference logits + probe positions

All producers (native layer-streamed PyTorch, vLLM `extract_hidden_states`, TensorFold Zig,
or external C++/Rust/Zig engines) write this exact wire contract.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Callable, Iterator
import urllib.error
import urllib.parse
import urllib.request

from safetensors import safe_open
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import save_file as save_safetensors_file
import torch

from .spec import BoundarySample, BoundarySpec

CACHE_FORMAT = "catpt-cache-v3"
SAMPLE_FORMAT = "catpt-safetensors-v3"
PRODUCER_FORMAT = "catpt-dump-producer-v2"
PRODUCER_FILENAME = "producer.json"
MANIFEST_FILENAME = "manifest.json"
LOGITS_SUFFIX = ".logits.safetensors"
DEFAULT_MAX_HTTP_SAMPLE_BYTES = 512 * 1024 * 1024  # 512 MiB cap per sample fetch

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SUFFIX_BINDING_KEYS = ("prefix_id", "prefix_len", "suffix_len", "prefix_sha256")
_SHARED_FIELDS = frozenset((*_SUFFIX_BINDING_KEYS, "prefix_file", "prefix_size"))
_PROVENANCE_KEYS = (
    "prep_fingerprint",
    "sequences_sha256",
    "rollouts_sha256",
    "kl_mode",
    "reasoning_effort",
    "max_seq_len",
    "checkpoint_provenance",
    "overlay_provenance",
    "tokenizer_provenance",
)


def _validate_sample_id(sample_id: str) -> str:
    if (
        not isinstance(sample_id, str)
        or not sample_id
        or sample_id in (".", "..")
        or ".." in sample_id
        or sample_id.endswith(".logits")
        or not _SAFE_ID_RE.match(sample_id)
    ):
        raise ValueError(
            f"Unsafe sample_id {sample_id!r} (allowed: [A-Za-z0-9._-]+, no '..', cannot end with '.logits')"
        )
    return sample_id


def _validate_rel_path(rel_path: str) -> str:
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise ValueError(f"Unsafe relative cache path {rel_path!r}")
    if any(ch in rel_path for ch in ("%", "?", "#")):
        raise ValueError(f"Encoded/query/fragment characters are forbidden in cache path {rel_path!r}")
    decoded = urllib.parse.unquote(rel_path)
    if decoded != rel_path or decoded.startswith("/") or "\\" in decoded:
        raise ValueError(f"Encoded path traversal rejected in cache path {rel_path!r}")
    parts = decoded.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Path traversal in relative cache path {rel_path!r}")
    return "/".join(parts)


def _validate_shared_tensors(
    spec: BoundarySpec, tensors: dict[str, torch.Tensor], *, source: str, length: int | None = None
) -> None:
    """Shared storage concatenates every tensor along a one-row-per-token axis."""
    if not spec.prefix_invariant:
        raise ValueError(f"Shared-prefix caching requires spec.prefix_invariant=True for {spec.schema_id!r}")
    if spec.numerical_profile.get("compress_ratio", 1) != 1 or any(
        ts.ndim == 0 or (ts.shape_hint is not None and ts.shape_hint[0] != "T")
        for ts in spec.tensors.values()
    ):
        raise ValueError(f"Shared-prefix caching requires a unit sequence ratio (axis 0 = T) for {spec.schema_id!r}")
    spec.validate_tensors(tensors, source=source)
    if length is None:
        length = tensors["input_ids"].numel()
    if length < 1:
        raise ValueError(f"Expected a nonempty sequence in {source}")
    for name, tensor in tensors.items():
        if tensor.shape[0] != length:
            raise ValueError(f"Tensor {name!r} in {source} has length {tensor.shape[0]}, expected {length}")


def _validate_suffix_binding(entry: dict[str, Any], meta: dict[str, str]) -> bool:
    """Check both directions so dropping the prefix fields cannot turn a suffix into a full sample."""
    sid = entry["id"]
    if meta.get("role") != "shared_prefix_suffix":
        if not _SHARED_FIELDS.isdisjoint(entry):
            raise ValueError(f"Missing shared_prefix_suffix metadata for {sid!r}")
        return False
    for key in ("prefix_id", "prefix_sha256", "ids_sha256"):
        if not meta.get(key) or meta[key] != entry.get(key):
            raise ValueError(f"Shared-prefix suffix {sid!r} {key} mismatch with manifest")
    for key in ("prefix_len", "suffix_len", "seq_len", "prefix_size"):
        if type(entry.get(key)) is not int or entry[key] < 1:
            raise ValueError(f"Invalid {key} for shared-prefix suffix {sid!r}")
        if key != "prefix_size" and meta.get(key) != str(entry[key]):
            raise ValueError(f"Shared-prefix suffix {sid!r} {key} mismatch with manifest")
    if entry["prefix_len"] + entry["suffix_len"] != entry["seq_len"]:
        raise ValueError(f"prefix_len + suffix_len differs from seq_len for {sid!r}")
    pid = _validate_sample_id(entry["prefix_id"])
    if entry.get("prefix_file") != f"prefixes/{pid}.safetensors":
        raise ValueError(f"Shared-prefix suffix {sid!r} prefix_file disagrees with prefix_id={pid!r}")
    return True


def _validate_prefix_binding(entry: dict[str, Any], meta: dict[str, str]) -> None:
    if meta.get("role") != "shared_prefix":
        raise ValueError(f"Invalid shared prefix role for {entry['id']!r}")
    for key in ("prefix_id", "prefix_len"):
        if meta.get(key) != str(entry[key]):
            raise ValueError(f"Shared prefix {key} mismatch for {entry['id']!r}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_save_safetensors(
    path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str]
) -> tuple[int, str]:
    """Atomically write a safetensors file and return ``(size_bytes, sha256)``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_tensors = {k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}
    str_meta = {str(k): str(v) for k, v in metadata.items()}
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_safetensors_file(cpu_tensors, str(tmp_path), metadata=str_meta)
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
        os.chmod(tmp_path, 0o644)
        size = int(tmp_path.stat().st_size)
        digest = _sha256_file(tmp_path)
        os.replace(tmp_path, path)
        return size, digest
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def sequence_ids_hash(input_ids: torch.Tensor | list[int] | tuple[int, ...]) -> str:
    """Deterministic SHA-256 of a sequence's int32 little-endian token IDs."""
    if isinstance(input_ids, torch.Tensor):
        arr = input_ids.detach().to(device="cpu", dtype=torch.int32).contiguous().numpy()
    else:
        import numpy as np

        arr = np.asarray(list(input_ids), dtype="<i4")
    return hashlib.sha256(arr.astype("<i4", copy=False).tobytes()).hexdigest()


def compute_run_fingerprint(
    payload: dict[str, Any] | None = None,
    *,
    cut_layer: int | None = None,
    spec_sha256: str | None = None,
    provenance: dict[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 run fingerprint from either a canonical dict payload or (cut_layer, spec, provenance)."""
    if payload is not None:
        if cut_layer is not None or spec_sha256 is not None or provenance is not None:
            raise ValueError("Pass either a positional payload dict OR keyword arguments, not both")
        body: dict[str, Any] = dict(payload)
    else:
        if cut_layer is None:
            raise ValueError("compute_run_fingerprint requires either payload dict or cut_layer=")
        body = {"cut_layer": int(cut_layer)}
        if spec_sha256 is not None:
            body["spec_sha256"] = str(spec_sha256)
        if provenance:
            body["provenance"] = {k: provenance.get(k) for k in _PROVENANCE_KEYS if k in provenance}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _parse_safetensors_metadata_from_bytes(raw: bytes, source: str) -> dict[str, str]:
    if len(raw) < 8:
        raise ValueError(f"Truncated safetensors payload in {source} ({len(raw)} bytes)")
    hdr_len = int.from_bytes(raw[:8], "little")
    if hdr_len <= 0 or 8 + hdr_len > len(raw):
        raise ValueError(f"Invalid safetensors header length {hdr_len} in {source} (total {len(raw)} bytes)")
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Malformed safetensors header in {source}")
    meta = header.get("__metadata__")
    if meta is None:
        return {}
    if not isinstance(meta, dict):
        raise ValueError(f"Malformed __metadata__ in {source}")
    return {str(k): str(v) for k, v in meta.items()}


def _load_safetensors_verified(
    raw: bytes,
    *,
    expected_sha256: str | None,
    expected_size: int | None,
    source: str,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    if expected_size is not None and len(raw) != int(expected_size):
        raise ValueError(
            f"Safetensors byte-length mismatch in {source}: got {len(raw)}, expected {int(expected_size)}"
        )
    if expected_sha256 is not None:
        got_sha = _sha256_bytes(raw)
        if got_sha != expected_sha256:
            raise ValueError(
                f"Safetensors SHA-256 mismatch in {source}: got {got_sha[:16]}, expected {expected_sha256[:16]}"
            )
    meta = _parse_safetensors_metadata_from_bytes(raw, source)
    tensors = load_safetensors_bytes(raw)
    return tensors, meta


def _parse_reference_tensors(
    tensors: dict[str, torch.Tensor], *, source: str, device: str | torch.device
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if "logits" not in tensors:
        raise ValueError(f"Reference logits file {source} missing required 'logits' tensor")
    logits = tensors["logits"].to(device=device)
    if logits.dtype != torch.float32:
        raise ValueError(f"Reference logits in {source} must be float32, got {logits.dtype}")
    if logits.ndim not in (1, 2):
        raise ValueError(f"Reference logits in {source} must be 1D [V] or 2D [K, V], got {tuple(logits.shape)}")
    positions: torch.Tensor | None = None
    if "positions" in tensors:
        positions = tensors["positions"].to(device=device)
        if positions.ndim != 1:
            raise ValueError(f"Reference positions in {source} must be 1D, got {tuple(positions.shape)}")
    return logits, positions


class _QuietCacheHandler(SimpleHTTPRequestHandler):
    def __init__(
        self,
        *args: Any,
        directory: str,
        on_request: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> None:
        self._on_request = on_request
        super().__init__(*args, directory=directory, **kwargs)

    def do_GET(self) -> None:
        if self._on_request is not None:
            self._on_request(self.path)
        super().do_GET()

    def log_message(self, format: str, *args: object) -> None:
        return


class BoundaryCache:
    """Canonical `.safetensors`-only boundary activation cache (local disk or HTTP streaming)."""

    def __init__(
        self,
        root: str | Path,
        *,
        http_timeout: float = 120.0,
        max_http_sample_bytes: int = DEFAULT_MAX_HTTP_SAMPLE_BYTES,
    ) -> None:
        root_str = str(root)
        if root_str.startswith(("http://", "https://")):
            self._base_url: str | None = root_str.rstrip("/")
            self.root = Path(root_str)
            self.samples_dir = Path("samples")
            self.prefixes_dir = Path("prefixes")
            self.manifest_path = Path(MANIFEST_FILENAME)
            self.producer_path = Path(PRODUCER_FILENAME)
        else:
            self._base_url = None
            self.root = Path(root)
            self.samples_dir = self.root / "samples"
            self.prefixes_dir = self.root / "prefixes"
            self.manifest_path = self.root / MANIFEST_FILENAME
            self.producer_path = self.root / PRODUCER_FILENAME
        self._http_timeout = float(http_timeout)
        self._max_http_sample_bytes = int(max_http_sample_bytes)
        self._manifest_cache: dict[str, Any] | None = None
        self._manifest_index: dict[str, dict[str, Any]] | None = None
        self._manifest_stat_key: tuple[int, int, int, int, int] | None = None
        self._prefix_cache: dict[
            tuple[str, str, int], tuple[dict[str, torch.Tensor], dict[str, str]]
        ] = {}

    @classmethod
    def open(
        cls,
        root: str | Path,
        *,
        http_timeout: float = 120.0,
        max_http_sample_bytes: int = DEFAULT_MAX_HTTP_SAMPLE_BYTES,
    ) -> BoundaryCache:
        """Open an existing finalized ``BoundaryCache`` and fail loudly if ``manifest.json`` is missing."""
        cache = cls(
            root,
            http_timeout=http_timeout,
            max_http_sample_bytes=max_http_sample_bytes,
        )
        cache.read_manifest()
        return cache

    @property
    def is_remote(self) -> bool:
        return self._base_url is not None

    def _require_writable(self, op: str) -> None:
        if self._base_url is not None:
            raise RuntimeError(f"Cannot {op} on a read-only HTTP BoundaryCache ({self._base_url})")

    def _invalidate_manifest_cache(self) -> None:
        self._manifest_cache = None
        self._manifest_index = None
        self._manifest_stat_key = None

    def _http_get(self, rel_path: str, *, optional: bool = False) -> bytes | None:
        assert self._base_url is not None
        safe_rel = _validate_rel_path(rel_path)
        url = f"{self._base_url}/{safe_rel}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self._http_timeout) as resp:
                cl = resp.headers.get("Content-Length")
                if cl is not None and int(cl) > self._max_http_sample_bytes:
                    raise ValueError(
                        f"HTTP sample {url} Content-Length {int(cl)} exceeds cap {self._max_http_sample_bytes}"
                    )
                chunks: list[bytes] = []
                total = 0
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    total += len(buf)
                    if total > self._max_http_sample_bytes:
                        raise ValueError(
                            f"HTTP sample {url} exceeded byte cap {self._max_http_sample_bytes}"
                        )
                    chunks.append(buf)
                return b"".join(chunks)
        except urllib.error.HTTPError as exc:
            if optional and exc.code == 404:
                return None
            raise FileNotFoundError(f"HTTP {exc.code} fetching {url}") from exc

    def exists(self) -> bool:
        if self._base_url is not None:
            return self._http_get(MANIFEST_FILENAME, optional=True) is not None
        return self.manifest_path.is_file()

    def sample_path(self, sample_id: str) -> Path:
        self._require_writable("resolve local sample_path")
        return self.samples_dir / f"{_validate_sample_id(sample_id)}.safetensors"

    def prefix_path(self, prefix_id: str) -> Path:
        self._require_writable("resolve local prefix_path")
        return self.prefixes_dir / f"{_validate_sample_id(prefix_id)}.safetensors"

    def logits_path(self, sample_id: str) -> Path:
        self._require_writable("resolve local logits_path")
        return self.samples_dir / f"{_validate_sample_id(sample_id)}{LOGITS_SUFFIX}"

    def read_manifest(self) -> dict[str, Any]:
        if self._base_url is not None:
            data = self._http_get(MANIFEST_FILENAME)
            assert data is not None
            manifest = json.loads(data.decode("utf-8"))
            self._manifest_cache = manifest
            self._manifest_index = {str(s["id"]): s for s in manifest.get("samples", []) if "id" in s}
            return manifest
        st = self.manifest_path.stat()
        stat_key = (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))
        if self._manifest_cache is not None and self._manifest_stat_key == stat_key:
            return self._manifest_cache
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._manifest_cache = manifest
        self._manifest_index = {str(s["id"]): s for s in manifest.get("samples", []) if "id" in s}
        self._manifest_stat_key = stat_key
        return manifest

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        self._require_writable("write_manifest")
        _atomic_write_text(self.manifest_path, json.dumps(manifest, indent=2) + "\n")
        self._invalidate_manifest_cache()

    def list_samples(self) -> list[dict[str, Any]]:
        """Return the manifest's sample entries in deterministic order."""
        return list(self.read_manifest().get("samples", []))

    def list_sample_ids(self) -> list[str]:
        """Return all indexed sample IDs."""
        return [str(s["id"]) for s in self.list_samples() if "id" in s]

    def read_spec(self) -> BoundarySpec | None:
        """Read the manifest's versioned ``BoundarySpec`` (or ``None`` if not set)."""
        manifest = self.read_manifest()
        raw = manifest.get("boundary_spec")
        if raw is None:
            return None
        return BoundarySpec.from_dict(raw)

    def read_producer_metadata(self) -> dict[str, Any] | None:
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

    def _scan_safetensors_files(self) -> tuple[
        dict[str, tuple[Path, str]],
        dict[str, tuple[Path, str]],
    ]:
        """Scan root and ``samples/`` for boundary ``.safetensors`` and ``.logits.safetensors`` files."""
        self._require_writable("_scan_safetensors_files")
        boundaries: dict[str, tuple[Path, str]] = {}
        logits: dict[str, tuple[Path, str]] = {}
        for scan_dir in (self.root, self.samples_dir):
            if not scan_dir.is_dir():
                continue
            for p in sorted(scan_dir.glob("*.safetensors")):
                name = p.name
                rel = _validate_rel_path(p.relative_to(self.root).as_posix())
                if name.endswith(LOGITS_SUFFIX):
                    sid = _validate_sample_id(name[: -len(LOGITS_SUFFIX)])
                    if sid in logits:
                        raise ValueError(
                            f"Duplicate reference logits file for sample {sid!r}: {logits[sid][1]} and {rel}"
                        )
                    logits[sid] = (p, rel)
                else:
                    sid = _validate_sample_id(name[: -len(".safetensors")])
                    if sid in boundaries:
                        raise ValueError(
                            f"Duplicate boundary file for sample {sid!r}: {boundaries[sid][1]} and {rel}"
                        )
                    boundaries[sid] = (p, rel)
        return boundaries, logits

    def write_producer_metadata(
        self,
        *,
        cut_layer: int,
        producer: str,
        boundary_spec: BoundarySpec | None = None,
        checkpoint_provenance: dict[str, Any] | None = None,
        overlay_provenance: dict[str, Any] | None = None,
        lora_overlay_provenance: dict[str, Any] | None = None,
        manifest_sha256: str | None = None,
        extra: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Atomically record dump-time producer provenance & exact per-file SHA-256 digests."""
        self._require_writable("write_producer_metadata")
        if self.producer_path.exists() and not overwrite:
            raise FileExistsError(
                f"{self.producer_path} already exists; refusing to overwrite without overwrite=True"
            )
        boundaries, logits = self._scan_safetensors_files()
        sample_files: dict[str, dict[str, Any]] = {}
        has_prefixes = self.prefixes_dir.is_dir()
        for sid in sorted(boundaries):
            p, rel = boundaries[sid]
            rec: dict[str, Any] = {
                "file": rel,
                "size": int(p.stat().st_size),
                "sha256": _sha256_file(p),
            }
            # Copy the binding from the suffix itself so HTTP verification needs only the two JSON files.
            if has_prefixes:
                with safe_open(p, framework="pt") as f:
                    meta = f.metadata() or {}
                if meta.get("role") == "shared_prefix_suffix":
                    keys = ("role", *_SUFFIX_BINDING_KEYS, "seq_len", "ids_sha256")
                    rec["suffix"] = {k: meta[k] for k in keys if k in meta}
            if sid in logits:
                lp, lrel = logits[sid]
                if lp.parent != p.parent:
                    raise ValueError(f"Misplaced logits file for {sid!r}: {rel} vs {lrel}")
                rec["logits_file"] = lrel
                rec["logits_size"] = int(lp.stat().st_size)
                rec["logits_sha256"] = _sha256_file(lp)
            sample_files[sid] = rec

        logits_files: dict[str, dict[str, Any]] = {}
        for sid in sorted(logits):
            lp, lrel = logits[sid]
            logits_files[sid] = {
                "file": lrel,
                "size": int(lp.stat().st_size),
                "sha256": _sha256_file(lp),
            }

        prefix_files: dict[str, dict[str, Any]] = {}
        if has_prefixes:
            for pp in sorted(self.prefixes_dir.glob("*.safetensors")):
                pid = _validate_sample_id(pp.name[: -len(".safetensors")])
                prel = _validate_rel_path(pp.relative_to(self.root).as_posix())
                with safe_open(pp, framework="pt") as f:
                    meta = f.metadata() or {}
                prefix_files[pid] = {
                    "file": prel,
                    "size": int(pp.stat().st_size),
                    "sha256": _sha256_file(pp),
                    "role": meta.get("role"),
                    "prefix_id": meta.get("prefix_id"),
                    "prefix_len": meta.get("prefix_len"),
                }

        payload: dict[str, Any] = {
            "format": PRODUCER_FORMAT,
            "producer": str(producer),
            "cut_layer": int(cut_layer),
            "boundary_spec": boundary_spec.to_dict() if boundary_spec is not None else None,
            "checkpoint_provenance": checkpoint_provenance,
            "overlay_provenance": overlay_provenance,
            "lora_overlay_provenance": lora_overlay_provenance,
            "manifest_sha256": manifest_sha256,
            "sample_files": sample_files,
        }
        if logits_files:
            payload["logits_files"] = logits_files
        if prefix_files:
            payload["prefix_files"] = prefix_files
        if extra:
            payload["extra"] = dict(extra)
        _atomic_write_text(self.producer_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return payload

    def save_sample(
        self,
        sample_id: str,
        tensors: dict[str, torch.Tensor],
        *,
        spec: BoundarySpec,
        reference_logits: torch.Tensor | None = None,
        reference_positions: torch.Tensor | None = None,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Atomically write one validated boundary `.safetensors` (+ optional separate `.logits.safetensors`).

        Refuses to mutate a directory that already holds a finalized ``manifest.json``
        unless ``overwrite=True``. When ``overwrite=True`` and ``reference_logits=None``,
        any stale ``{id}.logits.safetensors`` file for ``sample_id`` is removed so prior
        reference logits cannot leak into a new non-probe generation.
        """
        self._require_writable("save_sample")
        safe = _validate_sample_id(sample_id)
        if self.manifest_path.is_file() and not overwrite:
            raise FileExistsError(
                f"BoundaryCache at {self.root} already has a finalized {MANIFEST_FILENAME}; "
                "write to a fresh directory or pass overwrite=True"
            )
        spec.validate_tensors(tensors, source=f"save_sample({safe!r})")

        ids = tensors["input_ids"]
        ids_sha = sequence_ids_hash(ids)
        seq_len = int(ids.numel())

        st_meta: dict[str, str] = {
            "catpt_format": SAMPLE_FORMAT,
            "sample_id": safe,
            "schema_id": spec.schema_id,
            "schema_version": str(spec.schema_version),
            "spec_sha256": spec.spec_sha256(),
            "cut_layer": str(spec.cut_layer),
            "seq_len": str(seq_len),
            "ids_sha256": ids_sha,
        }
        if metadata:
            for k, v in metadata.items():
                if k not in st_meta and v is not None:
                    st_meta[str(k)] = str(v)

        b_path = self.sample_path(safe)
        b_size, b_sha = _atomic_save_safetensors(b_path, tensors, st_meta)
        b_rel = _validate_rel_path(b_path.relative_to(self.root).as_posix())

        entry: dict[str, Any] = {
            "id": safe,
            "format": "safetensors",
            "file": b_rel,
            "size": b_size,
            "sha256": b_sha,
            "seq_len": seq_len,
            "ids_sha256": ids_sha,
            "has_reference_logits": False,
        }

        if reference_logits is not None:
            ref_tensors: dict[str, torch.Tensor] = {
                "logits": reference_logits.detach().to(device="cpu", dtype=torch.float32).contiguous()
            }
            if reference_positions is not None:
                ref_tensors["positions"] = (
                    reference_positions.detach().to(device="cpu", dtype=torch.int32).contiguous()
                )
            ref_meta = {
                "catpt_format": SAMPLE_FORMAT,
                "sample_id": safe,
                "cut_layer": str(spec.cut_layer),
                "ids_sha256": ids_sha,
                "role": "reference_logits",
            }
            l_path = self.logits_path(safe)
            l_size, l_sha = _atomic_save_safetensors(l_path, ref_tensors, ref_meta)
            l_rel = _validate_rel_path(l_path.relative_to(self.root).as_posix())
            entry["has_reference_logits"] = True
            entry["logits_file"] = l_rel
            entry["logits_size"] = l_size
            entry["logits_sha256"] = l_sha
        else:
            # Ensure no stale reference logits from a prior run survive for this sample
            self.logits_path(safe).unlink(missing_ok=True)

        return entry

    def save_shared_prefix(
        self,
        prefix_id: str,
        tensors: dict[str, torch.Tensor],
        *,
        spec: BoundarySpec,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Atomically persist one shared causal prefix boundary for multi-rollout deduplication."""
        self._require_writable("save_shared_prefix")
        safe = _validate_sample_id(prefix_id)
        if self.manifest_path.is_file() and not overwrite:
            raise FileExistsError(
                f"BoundaryCache at {self.root} already has a finalized {MANIFEST_FILENAME}; "
                "write to a fresh directory or pass overwrite=True"
            )
        _validate_shared_tensors(spec, tensors, source=f"save_shared_prefix({safe!r})")
        ids = tensors["input_ids"]
        ids_sha = sequence_ids_hash(ids)
        prefix_len = int(ids.numel())
        st_meta = {
            "catpt_format": SAMPLE_FORMAT,
            "prefix_id": safe,
            "role": "shared_prefix",
            "schema_id": spec.schema_id,
            "schema_version": str(spec.schema_version),
            "spec_sha256": spec.spec_sha256(),
            "cut_layer": str(spec.cut_layer),
            "prefix_len": str(prefix_len),
            "ids_sha256": ids_sha,
        }
        p_path = self.prefix_path(safe)
        p_size, p_sha = _atomic_save_safetensors(p_path, tensors, st_meta)
        p_rel = _validate_rel_path(p_path.relative_to(self.root).as_posix())
        return {
            "prefix_id": safe,
            "file": p_rel,
            "size": p_size,
            "sha256": p_sha,
            "prefix_len": prefix_len,
            "ids_sha256": ids_sha,
        }

    def save_suffix_sample(
        self,
        sample_id: str,
        prefix_record: dict[str, Any],
        suffix_tensors: dict[str, torch.Tensor],
        *,
        spec: BoundarySpec,
        full_input_ids: torch.Tensor,
        reference_logits: torch.Tensor | None = None,
        reference_positions: torch.Tensor | None = None,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Persist only the divergent completion suffix for a rollout sharing ``prefix_record``."""
        self._require_writable("save_suffix_sample")
        safe = _validate_sample_id(sample_id)
        if self.manifest_path.is_file() and not overwrite:
            raise FileExistsError(
                f"BoundaryCache at {self.root} already has a finalized {MANIFEST_FILENAME}; "
                "write to a fresh directory or pass overwrite=True"
            )
        prefix_id = _validate_sample_id(prefix_record["prefix_id"])
        prefix_len = prefix_record["prefix_len"]
        if type(prefix_len) is not int or prefix_len < 1:
            raise ValueError(f"Invalid prefix_len for shared prefix {prefix_id!r}")
        ids_1d = full_input_ids.detach().to("cpu", dtype=torch.int32).reshape(-1).contiguous()
        if int(ids_1d.numel()) <= prefix_len:
            raise ValueError(
                f"Suffix sample {safe!r} must have seq_len > prefix_len ({ids_1d.numel()} <= {prefix_len})"
            )
        got_prefix_sha = sequence_ids_hash(ids_1d[:prefix_len])
        if got_prefix_sha != str(prefix_record["ids_sha256"]):
            raise ValueError(
                f"Prefix input_ids SHA-256 mismatch for {safe!r} against prefix {prefix_id!r}"
            )
        suffix_len = int(ids_1d.numel()) - prefix_len
        _validate_shared_tensors(spec, suffix_tensors, source=f"save_suffix_sample({safe!r})", length=suffix_len)
        if not torch.equal(suffix_tensors["input_ids"].detach().to("cpu", dtype=torch.int32).reshape(-1), ids_1d[prefix_len:]):
            raise ValueError(f"suffix_tensors['input_ids'] disagrees with full_input_ids[{prefix_len}:] for {safe!r}")

        ids_sha = sequence_ids_hash(ids_1d)
        seq_len = int(ids_1d.numel())
        st_meta: dict[str, str] = {
            "catpt_format": SAMPLE_FORMAT,
            "sample_id": safe,
            "role": "shared_prefix_suffix",
            "prefix_id": prefix_id,
            "prefix_len": str(prefix_len),
            "suffix_len": str(suffix_len),
            "prefix_sha256": str(prefix_record["sha256"]),
            "schema_id": spec.schema_id,
            "schema_version": str(spec.schema_version),
            "spec_sha256": spec.spec_sha256(),
            "cut_layer": str(spec.cut_layer),
            "seq_len": str(seq_len),
            "ids_sha256": ids_sha,
        }
        if metadata:
            for k, v in metadata.items():
                if k not in st_meta and v is not None:
                    st_meta[str(k)] = str(v)

        b_path = self.sample_path(safe)
        b_size, b_sha = _atomic_save_safetensors(b_path, suffix_tensors, st_meta)
        b_rel = _validate_rel_path(b_path.relative_to(self.root).as_posix())
        entry: dict[str, Any] = {
            "id": safe,
            "format": "safetensors",
            "file": b_rel,
            "size": b_size,
            "sha256": b_sha,
            "prefix_id": prefix_id,
            "prefix_file": _validate_rel_path(str(prefix_record["file"])),
            "prefix_size": int(prefix_record["size"]),
            "prefix_sha256": str(prefix_record["sha256"]),
            "prefix_len": prefix_len,
            "suffix_len": suffix_len,
            "seq_len": seq_len,
            "ids_sha256": ids_sha,
            "has_reference_logits": False,
        }
        if reference_logits is not None:
            ref_tensors: dict[str, torch.Tensor] = {
                "logits": reference_logits.detach().to(device="cpu", dtype=torch.float32).contiguous()
            }
            if reference_positions is not None:
                ref_tensors["positions"] = (
                    reference_positions.detach().to(device="cpu", dtype=torch.int32).contiguous()
                )
            ref_meta = {
                "catpt_format": SAMPLE_FORMAT,
                "sample_id": safe,
                "cut_layer": str(spec.cut_layer),
                "ids_sha256": ids_sha,
                "role": "reference_logits",
            }
            l_path = self.logits_path(safe)
            l_size, l_sha = _atomic_save_safetensors(l_path, ref_tensors, ref_meta)
            l_rel = _validate_rel_path(l_path.relative_to(self.root).as_posix())
            entry["has_reference_logits"] = True
            entry["logits_file"] = l_rel
            entry["logits_size"] = l_size
            entry["logits_sha256"] = l_sha
        else:
            self.logits_path(safe).unlink(missing_ok=True)
        return entry

    @staticmethod
    def _resolve_provenance_field(
        *,
        key: str,
        explicit: dict[str, Any] | None,
        provenance_dict: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Resolve a provenance field consistently from explicit arg + general provenance dict."""
        has_in_dict = key in provenance_dict and provenance_dict[key] is not None
        dict_val = provenance_dict.get(key) if has_in_dict else None
        if explicit is not None and has_in_dict and explicit != dict_val:
            raise ValueError(
                f"Conflicting {key}: explicit argument {explicit!r} disagrees with "
                f"provenance[{key!r}]={dict_val!r}"
            )
        eff = explicit if explicit is not None else dict_val
        if eff is not None:
            provenance_dict[key] = eff
        return eff

    def finalize_manifest(
        self,
        *,
        spec: BoundarySpec,
        samples: list[dict[str, Any]],
        model_name: str,
        producer: str,
        checkpoint_provenance: dict[str, Any] | None = None,
        overlay_provenance: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
        run_fingerprint: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Prune unreferenced sample/logits files, then atomically publish ``producer.json`` and ``manifest.json`` LAST."""
        self._require_writable("finalize_manifest")
        # Resolve & validate provenance BEFORE pruning or writing any files on disk.
        eff_prov = dict(provenance or {})
        eff_ckpt = self._resolve_provenance_field(
            key="checkpoint_provenance",
            explicit=checkpoint_provenance,
            provenance_dict=eff_prov,
        )
        eff_ov = self._resolve_provenance_field(
            key="overlay_provenance",
            explicit=overlay_provenance,
            provenance_dict=eff_prov,
        )
        keep_files: set[str] = set()
        keep_prefixes: set[str] = set()
        for s in samples:
            if s.get("file"):
                keep_files.add(_validate_rel_path(str(s["file"])))
            if s.get("logits_file"):
                keep_files.add(_validate_rel_path(str(s["logits_file"])))
            if s.get("prefix_file"):
                keep_prefixes.add(_validate_rel_path(str(s["prefix_file"])))
        boundaries, logits = self._scan_safetensors_files()
        for p, rel in list(boundaries.values()) + list(logits.values()):
            if rel not in keep_files:
                p.unlink(missing_ok=True)
        if self.prefixes_dir.is_dir():
            for pp in sorted(self.prefixes_dir.glob("*.safetensors")):
                prel = _validate_rel_path(pp.relative_to(self.root).as_posix())
                if prel not in keep_prefixes:
                    pp.unlink(missing_ok=True)
        eff_fp = run_fingerprint or compute_run_fingerprint(
            cut_layer=spec.cut_layer,
            spec_sha256=spec.spec_sha256(),
            provenance=eff_prov,
        )
        self.write_producer_metadata(
            cut_layer=spec.cut_layer,
            producer=producer,
            boundary_spec=spec,
            checkpoint_provenance=eff_ckpt,
            overlay_provenance=eff_ov,
            extra=extra,
            overwrite=True,
        )
        sorted_samples = sorted(samples, key=lambda s: str(s["id"]))
        manifest: dict[str, Any] = {
            "format": CACHE_FORMAT,
            "model_name": str(model_name),
            "cut_layer": int(spec.cut_layer),
            "boundary_spec": spec.to_dict(),
            "spec_sha256": spec.spec_sha256(),
            "run_fingerprint": eff_fp,
            "binding_mode": "direct_writer",
            "producer_verified": True,
            "producer": str(producer),
            "provenance": eff_prov,
            "num_samples": len(sorted_samples),
            "total_tokens": sum(int(s.get("seq_len", 0)) for s in sorted_samples),
            "samples": sorted_samples,
        }
        if extra:
            manifest["extra"] = dict(extra)
        self.write_manifest(manifest)
        return manifest

    def index_safetensors_dir(
        self,
        *,
        spec: BoundarySpec,
        model_name: str,
        provenance: dict[str, Any] | None = None,
        run_fingerprint: str | None = None,
        expected_sequences: dict[str, str | list[int] | torch.Tensor] | None = None,
        require_producer: bool = True,
        expected_checkpoint_provenance: dict[str, Any] | None = None,
        expected_overlay_provenance: dict[str, Any] | None = None,
        semantic_validator: Callable[[dict[str, torch.Tensor], BoundarySpec, str], None] | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Validate & index an externally dumped `.safetensors` directory (e.g. Zig or vLLM)."""
        self._require_writable("index_safetensors_dir")
        if any(self.prefixes_dir.glob("*.safetensors")):
            raise ValueError("Cannot reindex a shared-prefix cache. Use finalize_manifest with the original entries.")
        eff_prov = dict(provenance or {})
        eff_ckpt = self._resolve_provenance_field(
            key="checkpoint_provenance",
            explicit=expected_checkpoint_provenance,
            provenance_dict=eff_prov,
        )
        eff_ov = self._resolve_provenance_field(
            key="overlay_provenance",
            explicit=expected_overlay_provenance,
            provenance_dict=eff_prov,
        )
        eff_fp = run_fingerprint or compute_run_fingerprint(
            cut_layer=spec.cut_layer,
            spec_sha256=spec.spec_sha256(),
            provenance=eff_prov,
        )
        if self.manifest_path.is_file() and not overwrite:
            existing = self.read_manifest()
            same_binding = (
                existing.get("format") == CACHE_FORMAT
                and int(existing.get("cut_layer", -1)) == int(spec.cut_layer)
                and existing.get("spec_sha256") == spec.spec_sha256()
                and existing.get("run_fingerprint") == eff_fp
            )
            if not same_binding:
                raise ValueError(
                    f"Cannot rebind BoundaryCache at {self.root} from existing manifest "
                    f"(cut_layer={existing.get('cut_layer')}, run_fingerprint={existing.get('run_fingerprint')!r}) "
                    f"to (cut_layer={spec.cut_layer}, run_fingerprint={eff_fp!r}); pass overwrite=True to replace"
                )

        boundaries, logits = self._scan_safetensors_files()
        if not boundaries:
            raise FileNotFoundError(f"No boundary .safetensors files found under {self.root}")

        if expected_sequences is not None:
            want_ids = set(expected_sequences.keys())
            got_ids = set(boundaries.keys())
            if got_ids != want_ids:
                missing = sorted(want_ids - got_ids)
                extra = sorted(got_ids - want_ids)
                raise ValueError(
                    f"Cache sample set mismatch: missing={missing[:5]} ({len(missing)}), "
                    f"unexpected={extra[:5]} ({len(extra)})"
                )

        prod = self.read_producer_metadata()
        if require_producer and prod is None:
            raise FileNotFoundError(
                f"Missing dump-time {PRODUCER_FILENAME} in {self.root} (require_producer=True)"
            )
        if prod is not None:
            if prod.get("prefix_files"):
                raise ValueError(f"Cannot reindex a shared-prefix cache recorded in {PRODUCER_FILENAME}")
            if int(prod["cut_layer"]) != int(spec.cut_layer):
                raise ValueError(
                    f"{PRODUCER_FILENAME} cut_layer={prod['cut_layer']} != expected {spec.cut_layer}"
                )
            if prod.get("boundary_spec") is not None:
                prod_spec = BoundarySpec.from_dict(prod["boundary_spec"])
                if prod_spec.spec_sha256() != spec.spec_sha256():
                    raise ValueError(
                        f"{PRODUCER_FILENAME} boundary_spec mismatch: "
                        f"{prod_spec.schema_id} ({prod_spec.spec_sha256()[:12]}) != "
                        f"{spec.schema_id} ({spec.spec_sha256()[:12]})"
                    )
            if eff_ckpt is not None:
                if prod.get("checkpoint_provenance") != eff_ckpt:
                    raise ValueError(
                        f"{PRODUCER_FILENAME} checkpoint_provenance mismatch: "
                        f"got {prod.get('checkpoint_provenance')!r}, expected {eff_ckpt!r}"
                    )
            if eff_ov is not None:
                if prod.get("overlay_provenance") != eff_ov:
                    raise ValueError(
                        f"{PRODUCER_FILENAME} overlay_provenance mismatch: "
                        f"got {prod.get('overlay_provenance')!r}, expected {eff_ov!r}"
                    )

        prod_samples = (prod or {}).get("sample_files") or {}
        samples: list[dict[str, Any]] = []
        for sid in sorted(boundaries):
            p, rel = boundaries[sid]
            raw = p.read_bytes()
            sha = _sha256_bytes(raw)
            size = len(raw)

            if prod is not None:
                prec = prod_samples.get(sid)
                if not isinstance(prec, dict):
                    raise ValueError(f"Sample {sid!r} is missing from {PRODUCER_FILENAME}")
                if prec.get("sha256") != sha or int(prec.get("size", -1)) != size:
                    raise ValueError(
                        f"Sample {sid!r} digest/size mismatch vs {PRODUCER_FILENAME}: "
                        f"actual=({size}, {sha[:12]}), producer=({prec.get('size')}, {str(prec.get('sha256'))[:12]})"
                    )

            tensors, st_meta = _load_safetensors_verified(
                raw, expected_sha256=sha, expected_size=size, source=str(p)
            )
            if st_meta.get("role") in ("shared_prefix", "shared_prefix_suffix"):
                raise ValueError(f"Cannot reindex shared-prefix artifact {p} as a complete sample")
            if "sample_id" in st_meta and st_meta["sample_id"] != sid:
                raise ValueError(f"Metadata sample_id mismatch in {p}: {st_meta['sample_id']!r} vs {sid!r}")
            if "cut_layer" in st_meta and int(st_meta["cut_layer"]) != int(spec.cut_layer):
                raise ValueError(f"Metadata cut_layer mismatch in {p}: {st_meta['cut_layer']!r} vs {spec.cut_layer}")
            spec.validate_tensors(tensors, source=str(p))
            if semantic_validator is not None:
                semantic_validator(tensors, spec, str(p))

            ids_sha = sequence_ids_hash(tensors["input_ids"])
            seq_len = int(tensors["input_ids"].numel())
            if expected_sequences is not None and sid in expected_sequences:
                want = expected_sequences[sid]
                want_h = want if isinstance(want, str) else sequence_ids_hash(want)
                if ids_sha != want_h:
                    raise ValueError(
                        f"Sequence token hash mismatch for {sid!r}: got {ids_sha[:12]}, expected {want_h[:12]}"
                    )

            entry: dict[str, Any] = {
                "id": sid,
                "format": "safetensors",
                "file": rel,
                "size": size,
                "sha256": sha,
                "seq_len": seq_len,
                "ids_sha256": ids_sha,
                "has_reference_logits": False,
            }
            if sid in logits:
                lp, lrel = logits[sid]
                lraw = lp.read_bytes()
                lsha = _sha256_bytes(lraw)
                lsize = len(lraw)
                if prod is not None:
                    prec = prod_samples.get(sid) or {}
                    if prec.get("logits_sha256") != lsha or int(prec.get("logits_size", -1)) != lsize:
                        raise ValueError(f"Reference logits digest mismatch for {sid!r} vs {PRODUCER_FILENAME}")
                ltensors, _ = _load_safetensors_verified(
                    lraw, expected_sha256=lsha, expected_size=lsize, source=str(lp)
                )
                _parse_reference_tensors(ltensors, source=str(lp), device="cpu")
                entry["has_reference_logits"] = True
                entry["logits_file"] = lrel
                entry["logits_size"] = lsize
                entry["logits_sha256"] = lsha
            elif prod is not None and (prod_samples.get(sid) or {}).get("logits_sha256") is not None:
                raise FileNotFoundError(
                    f"Sample {sid!r} missing reference logits file recorded in {PRODUCER_FILENAME}"
                )

            samples.append(entry)

        manifest: dict[str, Any] = {
            "format": CACHE_FORMAT,
            "model_name": str(model_name),
            "cut_layer": int(spec.cut_layer),
            "boundary_spec": spec.to_dict(),
            "spec_sha256": spec.spec_sha256(),
            "run_fingerprint": eff_fp,
            "binding_mode": "producer_verified" if prod is not None else "post_hoc_unverified",
            "producer_verified": prod is not None,
            "producer": (prod or {}).get("producer"),
            "provenance": eff_prov,
            "num_samples": len(samples),
            "total_tokens": sum(int(s["seq_len"]) for s in samples),
            "samples": samples,
        }
        self.write_manifest(manifest)
        return manifest

    def verify_manifest(
        self,
        *,
        expected_spec: BoundarySpec | None = None,
        expected_cut_layer: int | None = None,
        expected_run_fingerprint: str | None = None,
        expected_provenance: dict[str, Any] | None = None,
        expected_sequences: dict[str, str | list[int] | torch.Tensor] | None = None,
        require_producer_verified: bool = True,
    ) -> dict[str, Any]:
        """Validate manifest format, BoundarySpec, producer digests, provenance, and sequence coverage."""
        manifest = self.read_manifest()
        if manifest.get("format") != CACHE_FORMAT:
            raise ValueError(
                f"Unsupported BoundaryCache manifest format {manifest.get('format')!r} "
                f"(expected {CACHE_FORMAT!r}; catpt 0.3.0 requires canonical .safetensors caches)"
            )
        if expected_cut_layer is not None and int(manifest.get("cut_layer", -1)) != int(expected_cut_layer):
            raise ValueError(
                f"Manifest cut_layer={manifest.get('cut_layer')} != expected {expected_cut_layer}"
            )
        raw_spec = manifest.get("boundary_spec")
        if raw_spec is not None:
            got_spec = BoundarySpec.from_dict(raw_spec)
            if manifest.get("spec_sha256") and manifest["spec_sha256"] != got_spec.spec_sha256():
                raise ValueError("Manifest spec_sha256 disagrees with embedded boundary_spec")
            if expected_spec is not None and got_spec.spec_sha256() != expected_spec.spec_sha256():
                raise ValueError(
                    f"Manifest BoundarySpec mismatch: got {got_spec.schema_id} ({got_spec.spec_sha256()[:12]}), "
                    f"expected {expected_spec.schema_id} ({expected_spec.spec_sha256()[:12]})"
                )
        elif expected_spec is not None:
            raise ValueError("Manifest missing required 'boundary_spec'")

        if expected_run_fingerprint is not None and manifest.get("run_fingerprint") != expected_run_fingerprint:
            raise ValueError(
                f"Manifest run_fingerprint mismatch: got {manifest.get('run_fingerprint')!r}, "
                f"expected {expected_run_fingerprint!r}"
            )
        if require_producer_verified:
            if not manifest.get("producer_verified", False):
                raise ValueError(
                    f"BoundaryCache manifest is not producer_verified (binding_mode={manifest.get('binding_mode')!r})"
                )
            binding_mode = manifest.get("binding_mode")
            if binding_mode not in ("producer_verified", "direct_writer"):
                raise ValueError(f"Unsupported producer-verified binding_mode {binding_mode!r}")
            prod = self.read_producer_metadata()
            if prod is None:
                raise FileNotFoundError(
                    f"Producer-verified BoundaryCache missing required {PRODUCER_FILENAME}"
                )
            if int(prod.get("cut_layer", -1)) != int(manifest.get("cut_layer", -2)):
                raise ValueError(
                    f"{PRODUCER_FILENAME} cut_layer={prod.get('cut_layer')} != manifest {manifest.get('cut_layer')}"
                )
            # Bind producer.json boundary_spec + checkpoint/overlay provenance strictly to manifest!
            if prod.get("boundary_spec") is not None:
                prod_spec = BoundarySpec.from_dict(prod["boundary_spec"])
                if raw_spec is None:
                    raise ValueError("Manifest missing boundary_spec while producer.json recorded one")
                if prod_spec.spec_sha256() != BoundarySpec.from_dict(raw_spec).spec_sha256():
                    raise ValueError(
                        f"Manifest boundary_spec disagrees with {PRODUCER_FILENAME}"
                    )
            mf_prov = manifest.get("provenance") or {}
            if prod.get("checkpoint_provenance") is not None or mf_prov.get("checkpoint_provenance") is not None:
                if prod.get("checkpoint_provenance") != mf_prov.get("checkpoint_provenance"):
                    raise ValueError(
                        f"Manifest checkpoint_provenance disagrees with {PRODUCER_FILENAME}"
                    )
            if prod.get("overlay_provenance") is not None or mf_prov.get("overlay_provenance") is not None:
                if prod.get("overlay_provenance") != mf_prov.get("overlay_provenance"):
                    raise ValueError(
                        f"Manifest overlay_provenance disagrees with {PRODUCER_FILENAME}"
                    )
        else:
            # A direct writer can identify suffixes even if the manifest lost all prefix fields.
            prod = self.read_producer_metadata() if manifest.get("binding_mode") == "direct_writer" else None

        prod_samples = (prod or {}).get("sample_files") or {}
        prod_prefixes = (prod or {}).get("prefix_files") or {}
        for s in manifest.get("samples", []):
            sid = str(s["id"])
            prec = prod_samples.get(sid)
            if not require_producer_verified and not (prec or {}).get("suffix"):
                if not _SHARED_FIELDS.isdisjoint(s):
                    self.load_sample(sid, expected_spec=expected_spec)
                continue
            if s.get("format") != "safetensors":
                raise ValueError(f"Non-safetensors sample format {s.get('format')!r} for {sid!r}")
            if not isinstance(prec, dict):
                raise ValueError(f"Manifest sample {sid!r} missing from {PRODUCER_FILENAME}")
            if not s.get("sha256") or s.get("sha256") != prec.get("sha256") or int(s.get("size", -1)) != int(prec.get("size", -2)):
                raise ValueError(f"Manifest digest/size mismatch against {PRODUCER_FILENAME} for sample {sid!r}")
            if s.get("logits_sha256") != prec.get("logits_sha256") or s.get("logits_size") != prec.get("logits_size"):
                raise ValueError(
                    f"Manifest reference logits digest/size mismatch against {PRODUCER_FILENAME} for sample {sid!r}"
                )
            if _validate_suffix_binding(s, prec.get("suffix") or {}):
                pid = s["prefix_id"]
                pfrec = prod_prefixes.get(pid)
                if not isinstance(pfrec, dict):
                    raise ValueError(f"Manifest prefix {pid!r} for sample {sid!r} missing from {PRODUCER_FILENAME}")
                _validate_prefix_binding(s, pfrec)
                if any(s[f"prefix_{k}"] != pfrec.get(k) for k in ("file", "sha256", "size")):
                    raise ValueError(
                        f"Manifest prefix file/digest/size mismatch against {PRODUCER_FILENAME} for prefix {pid!r}"
                    )
        if expected_provenance:
            actual = manifest.get("provenance") or {}
            for k, v in expected_provenance.items():
                if v is None and k != "overlay_provenance":
                    continue
                if actual.get(k) != v:
                    raise ValueError(f"Provenance mismatch for {k!r}: got {actual.get(k)!r}, expected {v!r}")
        if expected_sequences is not None:
            by_id = self._manifest_index or {}
            for sid, want in expected_sequences.items():
                safe = _validate_sample_id(sid)
                entry = by_id.get(safe)
                if entry is None:
                    raise KeyError(f"Manifest missing required sample {safe!r}")
                want_h = want if isinstance(want, str) else sequence_ids_hash(want)
                if entry.get("ids_sha256") != want_h:
                    raise ValueError(
                        f"Manifest sequence hash mismatch for {safe!r}: "
                        f"got {entry.get('ids_sha256')!r}, expected {want_h!r}"
                    )
        return manifest

    validate_manifest = verify_manifest

    def _read_raw(self, rel_path: str) -> tuple[bytes, str]:
        safe_rel = _validate_rel_path(rel_path)
        if self._base_url is not None:
            raw = self._http_get(safe_rel)
            assert raw is not None
            return raw, f"{self._base_url}/{safe_rel}"
        p = self.root / safe_rel
        if not p.is_file():
            raise FileNotFoundError(f"Cache artifact not found: {p}")
        return p.read_bytes(), str(p)

    def load_reference(
        self,
        sample_id: str,
        *,
        expected_logits_sha256: str | None = None,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Explicitly load ONLY ``{id}.logits.safetensors`` (local or HTTP)."""
        safe = _validate_sample_id(sample_id)
        manifest = self.read_manifest()
        entry = (self._manifest_index or {}).get(safe)
        if entry is None:
            raise KeyError(f"Sample {safe!r} not listed in BoundaryCache manifest")
        rel_logits = entry.get("logits_file")
        if not rel_logits:
            raise FileNotFoundError(f"Sample {safe!r} has no reference logits recorded in manifest")
        want_sha = expected_logits_sha256 or entry.get("logits_sha256")
        want_size = entry.get("logits_size")
        if not want_sha or want_size is None:
            raise ValueError(f"Manifest entry for {safe!r} missing required logits_sha256/logits_size")
        lraw, lsrc = self._read_raw(str(rel_logits))
        ltensors, _ = _load_safetensors_verified(
            lraw, expected_sha256=want_sha, expected_size=want_size, source=lsrc
        )
        return _parse_reference_tensors(ltensors, source=lsrc, device=device)

    def load_sample(
        self,
        sample_id: str,
        *,
        include_reference: bool = False,
        require_reference: bool = False,
        expected_spec: BoundarySpec | None = None,
        expected_cut_layer: int | None = None,
        expected_run_fingerprint: str | None = None,
        expected_ids_sha256: str | None = None,
        device: str | torch.device = "cpu",
    ) -> BoundarySample:
        """Load one verified ``BoundarySample`` (local or HTTP).

        When ``include_reference=False`` (default), reference logits files are NEVER read or fetched.
        """
        safe = _validate_sample_id(sample_id)
        manifest = self.read_manifest()
        if manifest.get("format") != CACHE_FORMAT:
            raise ValueError(
                f"Unsupported BoundaryCache format {manifest.get('format')!r} (expected {CACHE_FORMAT!r})"
            )
        spec_raw = manifest.get("boundary_spec")
        spec = BoundarySpec.from_dict(spec_raw) if spec_raw is not None else None
        if expected_spec is not None:
            if spec is None or spec.spec_sha256() != expected_spec.spec_sha256():
                raise ValueError(
                    f"BoundarySpec mismatch loading {safe!r}: cache={spec.spec_sha256()[:12] if spec else None}, "
                    f"expected={expected_spec.spec_sha256()[:12]}"
                )
        if expected_cut_layer is not None and int(manifest.get("cut_layer", -1)) != int(expected_cut_layer):
            raise ValueError(
                f"cut_layer mismatch loading {safe!r}: cache={manifest.get('cut_layer')}, expected={expected_cut_layer}"
            )
        if expected_run_fingerprint is not None and manifest.get("run_fingerprint") != expected_run_fingerprint:
            raise ValueError(
                f"run_fingerprint mismatch loading {safe!r}: cache={manifest.get('run_fingerprint')!r}"
            )

        entry = (self._manifest_index or {}).get(safe)
        if entry is None:
            raise KeyError(f"Sample {safe!r} is not listed in BoundaryCache manifest")
        rel_file = str(entry.get("file") or "")
        if not rel_file.endswith(".safetensors") or rel_file.endswith(LOGITS_SUFFIX):
            raise ValueError(f"Invalid boundary sample path {rel_file!r} for {safe!r}")
        if not entry.get("sha256") or entry.get("size") is None:
            raise ValueError(f"Manifest entry for {safe!r} missing required sha256/size")

        raw, src = self._read_raw(rel_file)
        tensors, st_meta = _load_safetensors_verified(
            raw,
            expected_sha256=str(entry["sha256"]),
            expected_size=int(entry["size"]),
            source=src,
        )
        if "sample_id" in st_meta and st_meta["sample_id"] != safe:
            raise ValueError(f"Safetensors sample_id mismatch in {src}: {st_meta['sample_id']!r} vs {safe!r}")

        eff_spec = expected_spec or spec
        if _validate_suffix_binding(entry, st_meta):
            if eff_spec is None:
                raise ValueError(f"Shared-prefix sample {safe!r} requires a boundary_spec")
            _validate_shared_tensors(eff_spec, tensors, source=src, length=entry["suffix_len"])
            p_rel = entry["prefix_file"]
            p_sha = entry["prefix_sha256"]
            p_size = entry["prefix_size"]
            cache_key = (p_rel, p_sha, p_size)
            cached_pref = self._prefix_cache.get(cache_key)
            if cached_pref is None:
                p_raw, p_src = self._read_raw(p_rel)
                prefix_tensors, prefix_meta = _load_safetensors_verified(
                    p_raw,
                    expected_sha256=p_sha,
                    expected_size=p_size,
                    source=p_src,
                )
                if len(self._prefix_cache) >= 8:
                    self._prefix_cache.pop(next(iter(self._prefix_cache)))
                self._prefix_cache[cache_key] = (prefix_tensors, prefix_meta)
            else:
                prefix_tensors, prefix_meta = cached_pref
            if prefix_meta.get("cut_layer") != str(eff_spec.cut_layer):
                raise ValueError(f"Shared prefix {p_rel!r} cut_layer mismatch against {eff_spec.cut_layer}")
            if prefix_meta.get("schema_id") != eff_spec.schema_id:
                raise ValueError(f"Shared prefix {p_rel!r} schema_id mismatch against {eff_spec.schema_id!r}")
            if prefix_meta.get("spec_sha256") != eff_spec.spec_sha256():
                raise ValueError(f"Shared prefix {p_rel!r} spec_sha256 mismatch against {eff_spec.schema_id!r}")
            _validate_prefix_binding(entry, prefix_meta)
            _validate_shared_tensors(eff_spec, prefix_tensors, source=p_rel, length=entry["prefix_len"])
            if prefix_tensors.keys() != tensors.keys():
                raise ValueError(
                    f"Shared prefix tensor keys {sorted(prefix_tensors)} != suffix keys {sorted(tensors)} for {safe!r}"
                )
            tensors = {k: torch.cat([prefix_tensors[k], tensors[k]], dim=0) for k in prefix_tensors}
        if eff_spec is not None:
            if "cut_layer" in st_meta and int(st_meta["cut_layer"]) != int(eff_spec.cut_layer):
                raise ValueError(
                    f"Safetensors metadata cut_layer={st_meta['cut_layer']!r} != {eff_spec.cut_layer} in {src}"
                )
            if "schema_id" in st_meta and st_meta["schema_id"] != eff_spec.schema_id:
                raise ValueError(
                    f"Safetensors metadata schema_id={st_meta['schema_id']!r} != {eff_spec.schema_id!r} in {src}"
                )
            if "spec_sha256" in st_meta and st_meta["spec_sha256"] != eff_spec.spec_sha256():
                raise ValueError(
                    f"Safetensors metadata spec_sha256 mismatch in {src}"
                )
            eff_spec.validate_tensors(tensors, source=src)

        if "input_ids" not in tensors:
            raise ValueError(f"Boundary sample {src} missing 'input_ids'")
        actual_ids_sha = sequence_ids_hash(tensors["input_ids"])
        want_ids_sha = expected_ids_sha256 or entry.get("ids_sha256")
        if want_ids_sha is not None and actual_ids_sha != want_ids_sha:
            raise ValueError(
                f"input_ids SHA-256 mismatch in {src}: got {actual_ids_sha[:12]}, expected {want_ids_sha[:12]}"
            )

        moved = {k: v.to(device=device) for k, v in tensors.items()}
        input_ids = moved.pop("input_ids")

        ref_logits: torch.Tensor | None = None
        ref_positions: torch.Tensor | None = None
        if include_reference:
            if entry.get("logits_file"):
                ref_logits, ref_positions = self.load_reference(safe, device=device)
            elif require_reference:
                raise FileNotFoundError(
                    f"Sample {safe!r} has no reference logits recorded in manifest"
                )

        return BoundarySample(
            sample_id=safe,
            input_ids=input_ids,
            tensors=moved,
            spec=eff_spec,
            reference_logits=ref_logits,
            reference_positions=ref_positions,
            metadata=st_meta,
        )

    @contextlib.contextmanager
    def serve_http(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        on_request: Callable[[str], None] | None = None,
    ) -> Iterator[str]:
        """Serve this local cache read-only over HTTP for multi-node sample streaming."""
        self._require_writable("serve_http")
        handler = functools.partial(_QuietCacheHandler, directory=str(self.root), on_request=on_request)
        server = ThreadingHTTPServer((host, int(port)), handler)
        actual_host, actual_port = server.server_address[0], server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://{actual_host}:{actual_port}"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)
