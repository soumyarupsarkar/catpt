"""Tests for declarative HF architecture registration, LFM2/LFM3 support, and invariance guards."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import catpt
from catpt.models.hf_tail import (
    HFArchitectureSpec,
    HFTransformerTailPlugin,
    _build_layer_attention_mask,
    _build_meta_hf_causal_lm,
    _compute_position_embeddings,
    _inspect_hf_architecture,
    _select_layer_position_embeddings,
)


def _base_cfg(model_type: str = "llama", **overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "model_type": model_type,
        "num_hidden_layers": 16,
        "hidden_size": 1024,
        "vocab_size": 32000,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "intermediate_size": 2048,
        "tie_word_embeddings": True,
    }
    cfg.update(overrides)
    return cfg


def test_builtin_hf_architectures_include_lfm2_and_lfm3() -> None:
    archs = catpt.list_hf_architectures()
    assert "lfm2" in archs
    assert "lfm3" in archs
    assert archs["lfm2"]["final_norm_attr"] == "embedding_norm"
    assert archs["lfm2"]["non_attention_layer_types"] == ["conv"]
    assert archs["lfm3"]["final_norm_attr"] == "embedding_norm"
    assert archs["lfm3"]["non_attention_layer_types"] == ["conv"]
    assert archs["lfm3"]["requires_remote_code"] is True
    assert "o_proj" in archs["lfm3"]["default_target_projections"]
    assert "out_proj" in archs["lfm3"]["default_target_projections"]


def test_user_can_register_and_unregister_hf_architecture(tmp_path: Path) -> None:
    plugin = HFTransformerTailPlugin()
    cfg = _base_cfg("my_custom_seq_lm")
    assert plugin.supports_config(cfg) is False

    try:
        spec = catpt.register_hf_architecture(
            "my_custom_seq_lm",
            final_norm_attr="final_layernorm",
            default_target_projections=("q_proj", "k_proj", "v_proj", "o_proj"),
            non_attention_layer_types=("ssm",),
        )
        assert isinstance(spec, HFArchitectureSpec)
        assert catpt.get_hf_architecture("my_custom_seq_lm") == spec
        assert plugin.supports_config(cfg) is True

        # Duplicate registration fails loudly unless replace=True
        with pytest.raises(ValueError, match="already registered"):
            catpt.register_hf_architecture("my_custom_seq_lm")

        spec2 = catpt.register_hf_architecture(
            "my_custom_seq_lm",
            final_norm_attr="embedding_norm",
            replace=True,
        )
        assert spec2.final_norm_attr == "embedding_norm"

        mdir = tmp_path / "custom_lm"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        plan = catpt.plan(mdir, cut_layer=12, num_tokens=1024)
        assert plan.valid is True
        assert plan.extra["model_type"] == "my_custom_seq_lm"
        assert plan.extra["tail_layers"] == 4
    finally:
        catpt.unregister_hf_architecture("my_custom_seq_lm")

    assert plugin.supports_config(cfg) is False


@pytest.mark.parametrize(
    "bad_key,bad_val",
    [
        ("num_kv_shared_layers", 20),
        ("hidden_size_per_layer_input", 256),
        ("vocab_size_per_layer_input", 262144),
    ],
)
def test_cross_layer_kv_sharing_and_ple_rejected_even_when_registered(
    bad_key: str, bad_val: int
) -> None:
    plugin = HFTransformerTailPlugin()
    try:
        catpt.register_hf_architecture("gemma4_test_arch", replace=True)
        clean_cfg = _base_cfg("gemma4_test_arch", num_kv_shared_layers=0, hidden_size_per_layer_input=0)
        assert plugin.supports_config(clean_cfg) is True

        bad_cfg = _base_cfg("gemma4_test_arch", **{bad_key: bad_val})
        assert plugin.supports_config(bad_cfg) is False
        with pytest.raises(ValueError, match=bad_key):
            _inspect_hf_architecture(bad_cfg)
    finally:
        catpt.unregister_hf_architecture("gemma4_test_arch")


def test_auto_map_requires_explicit_trust_remote_code(tmp_path: Path) -> None:
    mdir = tmp_path / "remote_lfm3"
    mdir.mkdir()
    cfg = _base_cfg(
        "lfm3",
        auto_map={"AutoModelForCausalLM": "modeling_lfm3.Lfm3ForCausalLM"},
    )
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="trust_remote_code=True"):
        _build_meta_hf_causal_lm(mdir, trust_remote_code=False)


def test_non_attention_conv_layer_gets_none_mask_even_in_eager_mode() -> None:
    hf_cfg = SimpleNamespace(
        _attn_implementation="eager",
        sliding_window=4,
        layer_types=["conv", "full_attention", "sliding_attention"],
    )
    conv_mask = _build_layer_attention_mask(
        hf_cfg, 0, 8, dtype=torch.bfloat16, device=torch.device("cpu"), non_attention_layer_types=("conv",)
    )
    full_mask = _build_layer_attention_mask(
        hf_cfg, 1, 8, dtype=torch.bfloat16, device=torch.device("cpu"), non_attention_layer_types=("conv",)
    )
    slide_mask = _build_layer_attention_mask(
        hf_cfg, 2, 8, dtype=torch.bfloat16, device=torch.device("cpu"), non_attention_layer_types=("conv",)
    )
    assert conv_mask is None
    assert full_mask is not None and full_mask.shape == (1, 1, 8, 8)
    assert slide_mask is not None and slide_mask.shape == (1, 1, 8, 8)
    # Token 7 can attend to token 0 in full attention, but NOT in sliding window=4
    assert float(full_mask[0, 0, 7, 0]) == 0.0
    assert float(slide_mask[0, 0, 7, 0]) < -1e10


def test_per_layer_type_rotary_embeddings_dispatch() -> None:
    class _FakeMultiRoPE(torch.nn.Module):
        layer_types = ["full_attention", "sliding_attention"]

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str):
            val = 1.0 if layer_type == "full_attention" else 2.0
            return (
                torch.full((1, position_ids.shape[1], 4), val, dtype=x.dtype),
                torch.zeros((1, position_ids.shape[1], 4), dtype=x.dtype),
            )

    rope = _FakeMultiRoPE()
    hf_cfg = SimpleNamespace(layer_types=["conv", "full_attention", "sliding_attention"])
    h = torch.zeros(1, 5, 8)
    pos = torch.arange(5).unsqueeze(0)
    pe = _compute_position_embeddings(rope, h, pos)
    assert isinstance(pe, dict)
    assert _select_layer_position_embeddings(pe, hf_cfg, 0) is None
    full_pe = _select_layer_position_embeddings(pe, hf_cfg, 1)
    slide_pe = _select_layer_position_embeddings(pe, hf_cfg, 2)
    assert full_pe is not None and float(full_pe[0][0, 0, 0]) == 1.0
    assert slide_pe is not None and float(slide_pe[0][0, 0, 0]) == 2.0


def test_boundary_cache_open_requires_manifest(tmp_path: Path) -> None:
    empty_dir = tmp_path / "missing_cache"
    with pytest.raises(FileNotFoundError):
        catpt.BoundaryCache.open(empty_dir)

