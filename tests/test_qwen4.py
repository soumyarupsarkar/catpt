"""End-to-end tests for native Qwen4-MoE (``qwen4_moe`` / ``qwen4_exp``) streaming, tail, and PEFT interop."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import pytest
import torch

import catpt
from catpt.harvesters.qwen4_stream import Qwen4StreamHarvester
from catpt.models.qwen4_tail import Qwen4MoeTailPlugin
from catpt.testing import assert_plugin_conformance


def _build_tiny_qwen4_checkpoint(
    out_dir: Path,
    *,
    multimodal: bool = True,
    shard_ple: bool = True,
    fuse_experts: bool = True,
    num_ple_shards: int = 4,
):
    """Build a tiny real Qwen4Moe (transformers>=5.26) or Qwen4Exp (transformers 5.24-5.25) checkpoint."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(17)

    try:
        from transformers.models.qwen4_moe.configuration_qwen4_moe import (
            Qwen4MoeConfig as FullCfgCls,
            Qwen4MoeTextConfig as TextCfgCls,
            Qwen4MoeVisionConfig as VisCfgCls,
        )
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeForCausalLM as CausalCls,
            Qwen4MoeForConditionalGeneration as CondCls,
        )

        full_layer_name = "full_attention"
    except ImportError:
        try:
            from transformers.models.qwen4_exp.configuration_qwen4_exp import (
                Qwen4ExpConfig as FullCfgCls,
                Qwen4ExpTextConfig as TextCfgCls,
                Qwen4ExpVisionConfig as VisCfgCls,
            )
            from transformers.models.qwen4_exp.modeling_qwen4_exp import (
                Qwen4ExpForCausalLM as CausalCls,
                Qwen4ExpForConditionalGeneration as CondCls,
            )

            full_layer_name = "indexed_attention"
        except ImportError:
            pytest.skip("Neither qwen4_moe nor qwen4_exp available in installed transformers")

    text_cfg = TextCfgCls(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hc_count=4,
        hc_lowrank=16,
        full_attention_interval=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", full_layer_name],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        indexer_budget=8,
        indexer_compress_ratio=2,
        indexer_head_dim=16,
        indexer_kv_heads=1,
        indexer_n_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[2],  # 1-indexed -> decoder layer 1
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=num_ple_shards,
        tie_word_embeddings=False,
        eos_token_id=2,
        bos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
        },
    )

    if multimodal:
        vis_cfg = VisCfgCls(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=32,
        )
        cfg = FullCfgCls(text_config=text_cfg, vision_config=vis_cfg, tie_word_embeddings=False)
        model = CondCls(cfg).to(torch.bfloat16)
        layer_prefix = "model.language_model.layers"
    else:
        model = CausalCls(text_cfg).to(torch.bfloat16)
        layer_prefix = "model.layers"

    model.eval()
    model.save_pretrained(str(out_dir))

    # Handle both already-sharded (transformers save_pretrained conversion_mapping) and unsharded PLE saves,
    # and optionally fuse experts into 3D Hub format (matching official Qwen/Qwen4-35B-A3B).
    st_path = out_dir / "model.safetensors"
    sd = load_file(str(st_path), device="cpu")
    changed = False
    ple_key = f"{layer_prefix}.1.ple.ple_embedding.ngram_embedding.weight"
    shard0_key = f"{layer_prefix}.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    if shard_ple and ple_key in sd:
        full_emb = sd.pop(ple_key)
        for i, ch in enumerate(torch.chunk(full_emb, num_ple_shards, dim=0)):
            sd[f"{layer_prefix}.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"] = ch.contiguous()
        changed = True
    elif not shard_ple and shard0_key in sd:
        shard_keys = sorted(
            [k for k in sd if k.startswith(f"{layer_prefix}.1.ple.ple_embedding.ngram_embedding.shard_")],
            key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]),
        )
        sd[ple_key] = torch.cat([sd.pop(k) for k in shard_keys], dim=0).contiguous()
        changed = True
    if fuse_experts:
        for li in range(4):
            ep = f"{layer_prefix}.{li}.mlp.experts"
            if f"{ep}.0.gate_proj.weight" in sd:
                gu = torch.stack(
                    [torch.cat([sd.pop(f"{ep}.{e}.gate_proj.weight"), sd.pop(f"{ep}.{e}.up_proj.weight")], dim=0) for e in range(4)],
                    dim=0,
                ).contiguous()
                dn = torch.stack([sd.pop(f"{ep}.{e}.down_proj.weight") for e in range(4)], dim=0).contiguous()
                sd[f"{ep}.gate_up_proj"] = gu
                sd[f"{ep}.down_proj"] = dn
                changed = True
    if changed:
        save_file(sd, str(st_path))

    return model, layer_prefix, CondCls if multimodal else CausalCls


def test_qwen4_moe_sharded_ple_stream_parity_and_peft_interop(tmp_path: Path):
    """Verify bit-exact parity (RAM & disk streaming), sharded PLE zero-full-load, and real HF PEFT roundtrip."""
    ckpt = tmp_path / "qwen4_mm_sharded"
    full_model, layer_prefix, model_cls = _build_tiny_qwen4_checkpoint(ckpt, multimodal=True, shard_ple=True)

    seqs = [
        {"id": "p0", "ids": [1, 7, 13, 21, 5, 9, 17, 3, 11, 19], "dump_logits": True},
        {"id": "p1", "ids": [1, 4, 8, 12, 16, 20, 24, 28], "dump_logits": True},
        {"id": "t0", "ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]},
    ]

    # 1. Plan auto-selects qwen4_moe & confirms layer-1 PLE is excluded from cut_layer=2 tail!
    plan = catpt.plan(ckpt, cut_layer=2, num_tokens=30)
    assert plan.valid is True
    assert plan.model_family == "qwen4_moe"
    assert plan.extra["ple_layer_indices"] == [1]
    assert plan.extra["ple_excluded_from_tail"] is True
    assert plan.boundary_spec is not None
    assert plan.boundary_spec.tensors["hidden_states"].shape_hint == ("T", 4 * 32)

    # 2. Harvest with 2-slot disk streaming (layers_per_group=1) & auto-selected qwen4_stream harvester
    cache = catpt.harvest(
        ckpt,
        seqs,
        tmp_path / "cache_disk",
        cut_layer=2,
        layers_per_group=1,
        store_mode="disk",
        device="cpu",
    )
    assert cache.read_manifest()["producer"].startswith("qwen4_stream@")

    # 3. Load ONLY suffix layers 2..3 (PLE at layer 1 + vision encoder never loaded!), verify bit-exact parity
    tail = catpt.load_tail(ckpt, cache, lora_r=4, lora_alpha=8.0, device="cpu")
    assert set(tail.layers.keys()) == {"2", "3"}
    assert not hasattr(tail, "visual")

    rep = catpt.verify_parity(tail, cache, min_top1_agreement=1.0, max_mean_kl=1e-5, max_rel_l2=1e-3)
    assert rep.passed
    assert rep.top1_agreement == 1.0
    assert rep.max_abs_diff < 1e-3

    # Full-sequence logit parity against unmodified full multimodal model!
    for sid in ("p0", "t0"):
        sample = cache.load_sample(sid)
        with torch.no_grad():
            full_lg = full_model(input_ids=sample.input_ids.long().unsqueeze(0)).logits.squeeze(0).float()
            tail.set_adapter_enabled(False)
            tail_lg = tail.forward_sample(sample).float()
        assert (full_lg - tail_lg).abs().max().item() < 1e-3
    tail.set_adapter_enabled(True)

    # 4. Train 1 optimization step (covering both DeltaNet layer 2 & full/indexed attention layer 3!)
    opt = torch.optim.AdamW(tail.trainable_parameters(), lr=5e-2)
    sample = cache.load_sample("t0")
    logits = tail.forward_sample(sample)
    loss = torch.nn.functional.cross_entropy(logits[:-1].float(), sample.input_ids[1:].long())
    loss.backward()
    grads = [p.grad for p in tail.trainable_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert len(grads) > 0
    opt.step()

    # 5. Export standard PEFT directory and verify live PeftModel.from_pretrained matches adapted tail logits!
    peft_dir = tail.save_peft(tmp_path / "qwen4_peft", overwrite=True)
    peft = pytest.importorskip("peft")
    peft_full = peft.PeftModel.from_pretrained(full_model, str(peft_dir))
    peft_full.eval()
    tail.eval()
    with torch.no_grad():
        s0 = cache.load_sample("p0")
        tail_adapted = tail.forward_sample(s0).float()
        peft_adapted = peft_full(input_ids=s0.input_ids.long().unsqueeze(0)).logits.squeeze(0).float()
    assert (tail_adapted - peft_adapted).abs().max().item() < 2e-2
    assert (tail_adapted.argmax(dim=-1) == peft_adapted.argmax(dim=-1)).all()


def test_qwen4_text_only_and_plugin_conformance(tmp_path: Path):
    """Verify text-only Qwen4MoeForCausalLM (split experts + unsharded PLE) + full assert_plugin_conformance."""
    ckpt = tmp_path / "qwen4_text"
    _build_tiny_qwen4_checkpoint(ckpt, multimodal=False, shard_ple=False, fuse_experts=False)
    seqs = [
        {"id": "p0", "ids": [1, 5, 9, 13, 17, 21], "dump_logits": True},
        {"id": "p1", "ids": [1, 3, 6, 9, 12, 15, 18], "dump_logits": True},
        {"id": "t0", "ids": [1, 2, 4, 8, 16, 24, 32, 40]},
    ]
    report = assert_plugin_conformance(
        Qwen4StreamHarvester(),
        Qwen4MoeTailPlugin(),
        ckpt,
        seqs,
        cut_layer=2,
        tmp_path=tmp_path / "conf",
        harvest_kwargs={"layers_per_group": 1, "store_mode": "ram", "device": "cpu"},
        tail_kwargs={"lora_r": 4, "lora_alpha": 8.0, "device": "cpu"},
    )
    assert report["parity"]["passed"] is True
    assert report["delta_parity"]["passed"] is True
