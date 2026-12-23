"""Reusable 2-slot alternating layer-streamed activation harvesting runner.

Processes frozen trunk layers in bounded groups ``[start, end)`` while keeping
intermediate activations bounded to two alternating stores (in RAM or on NVMe),
so peak VRAM is proportional to ``layers_per_group`` rather than full trunk depth.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import re
import shutil
import tempfile
from typing import Callable, Generic, Sequence, TypeVar

from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file
import torch

GroupHandle = TypeVar("GroupHandle")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_stream_sample_id(sample_id: str) -> str:
    if (
        not sample_id
        or sample_id in (".", "..")
        or ".." in sample_id
        or sample_id.endswith(".logits")
        or not _SAFE_ID_RE.match(sample_id)
    ):
        raise ValueError(
            f"Unsafe sample_id {sample_id!r} for layer-streamed harvesting "
            "(allowed: [A-Za-z0-9._-]+, no '..', cannot end with '.logits')"
        )
    return sample_id


@dataclass(frozen=True)
class LayerStreamStats:
    num_sequences: int
    total_tokens: int
    cut_layer: int
    layers_per_group: int
    num_groups: int
    store_mode: str
    intermediate_io_bytes: int


class _AlternatingStore:
    """Two-slot (ping/pong) intermediate activation store in RAM or an isolated owned spill dir."""

    def __init__(self, mode: str = "ram", spill_dir: str | Path | None = None) -> None:
        if mode not in ("ram", "disk"):
            raise ValueError(f"store_mode must be 'ram' or 'disk', got {mode!r}")
        self.mode = mode
        self._run_dir: Path | None = None
        if mode == "disk":
            if spill_dir is None:
                self._run_dir = Path(tempfile.mkdtemp(prefix="catpt_stream_"))
            else:
                parent = Path(spill_dir)
                parent.mkdir(parents=True, exist_ok=True)
                # Always allocate a unique owned run directory under spill_dir so concurrent
                # runs never collide and cleanup removes ONLY this run's temporary activations.
                self._run_dir = Path(tempfile.mkdtemp(prefix="catpt_run_", dir=str(parent)))
            (self._run_dir / "slot_0").mkdir(parents=True, exist_ok=True)
            (self._run_dir / "slot_1").mkdir(parents=True, exist_ok=True)
        self._ram_slots: list[dict[str, dict[str, torch.Tensor]]] = [{}, {}]
        self.io_bytes = 0

    def _slot_file(self, slot: int, sample_id: str) -> Path:
        assert self._run_dir is not None
        safe_id = _validate_stream_sample_id(sample_id)
        slot_dir = (self._run_dir / f"slot_{slot}").resolve()
        dest = (slot_dir / f"{safe_id}.safetensors").resolve()
        if not dest.is_relative_to(slot_dir):
            raise ValueError(f"Spill destination escaped slot directory for sample_id={sample_id!r}")
        return dest

    def put(self, slot: int, sample_id: str, state: dict[str, torch.Tensor]) -> None:
        safe_id = _validate_stream_sample_id(sample_id)
        cpu_state = {k: v.detach().to("cpu").contiguous() for k, v in state.items()}
        nbytes = sum(t.numel() * t.element_size() for t in cpu_state.values())
        self.io_bytes += nbytes
        if self.mode == "ram":
            self._ram_slots[slot][safe_id] = cpu_state
        else:
            dest = self._slot_file(slot, safe_id)
            save_safetensors_file(cpu_state, str(dest))

    def get(self, slot: int, sample_id: str) -> dict[str, torch.Tensor]:
        safe_id = _validate_stream_sample_id(sample_id)
        if self.mode == "ram":
            state = self._ram_slots[slot][safe_id]
        else:
            dest = self._slot_file(slot, safe_id)
            state = load_safetensors_file(str(dest), device="cpu")
        self.io_bytes += sum(t.numel() * t.element_size() for t in state.values())
        return state

    def clear_slot(self, slot: int) -> None:
        if self.mode == "ram":
            self._ram_slots[slot].clear()
        else:
            assert self._run_dir is not None
            d = self._run_dir / f"slot_{slot}"
            if d.is_dir():
                for p in d.iterdir():
                    if p.is_file():
                        p.unlink(missing_ok=True)

    def close(self) -> None:
        self._ram_slots[0].clear()
        self._ram_slots[1].clear()
        if self._run_dir is not None:
            shutil.rmtree(self._run_dir, ignore_errors=True)
            self._run_dir = None


def _release_memory(device: torch.device | None = None) -> None:
    gc.collect()
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


class LayerStreamRunner(Generic[GroupHandle]):
    """Model-agnostic 2-slot layer-group streaming scheduler.

    Plugins supply four small callbacks:
      - ``embed_fn(input_ids) -> state_dict``
      - ``load_group(start, end) -> handle``
      - ``forward_group(handle, state_dict, input_ids) -> next_state_dict``
      - ``unload_group(handle) -> None``
    """

    def __init__(
        self,
        *,
        cut_layer: int,
        layers_per_group: int = 4,
        store_mode: str = "ram",
        spill_dir: str | Path | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if cut_layer < 0:
            raise ValueError(f"cut_layer must be >= 0, got {cut_layer}")
        if layers_per_group < 1:
            raise ValueError(f"layers_per_group must be >= 1, got {layers_per_group}")
        self.cut_layer = int(cut_layer)
        self.layers_per_group = int(layers_per_group)
        self.store_mode = store_mode
        self.spill_dir = spill_dir
        self.device = torch.device(device)

    def run(
        self,
        sequences: Sequence[tuple[str, torch.Tensor]],
        *,
        embed_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]],
        load_group: Callable[[int, int], GroupHandle],
        forward_group: Callable[[GroupHandle, dict[str, torch.Tensor], torch.Tensor], dict[str, torch.Tensor]],
        unload_group: Callable[[GroupHandle], None],
        on_sample_complete: Callable[[str, torch.Tensor, dict[str, torch.Tensor]], None],
    ) -> LayerStreamStats:
        # Validate EVERY sample ID up front before touching disk or GPU!
        validated_seqs = [(_validate_stream_sample_id(str(sid)), ids) for sid, ids in sequences]
        store = _AlternatingStore(mode=self.store_mode, spill_dir=self.spill_dir)
        groups = [
            (start, min(self.cut_layer, start + self.layers_per_group))
            for start in range(0, self.cut_layer, self.layers_per_group)
        ]
        total_tokens = sum(int(ids.numel()) for _, ids in validated_seqs)

        try:
            cur_slot = 0
            with torch.no_grad():
                for sid, ids in validated_seqs:
                    state = embed_fn(ids)
                    store.put(cur_slot, sid, state)
            _release_memory(self.device)

            for start, end in groups:
                next_slot = 1 - cur_slot
                store.clear_slot(next_slot)
                handle = load_group(start, end)
                try:
                    with torch.no_grad():
                        for sid, ids in validated_seqs:
                            in_state = store.get(cur_slot, sid)
                            out_state = forward_group(handle, in_state, ids)
                            store.put(next_slot, sid, out_state)
                finally:
                    unload_group(handle)
                    del handle
                    _release_memory(self.device)
                store.clear_slot(cur_slot)
                cur_slot = next_slot

            for sid, ids in validated_seqs:
                final_state = store.get(cur_slot, sid)
                on_sample_complete(sid, ids, final_state)

            return LayerStreamStats(
                num_sequences=len(validated_seqs),
                total_tokens=total_tokens,
                cut_layer=self.cut_layer,
                layers_per_group=self.layers_per_group,
                num_groups=len(groups),
                store_mode=self.store_mode,
                intermediate_io_bytes=store.io_bytes,
            )
        finally:
            store.close()
