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

    # 4. Train 1 optimization step and assert BOTH linear_attn (layer 2) AND self_attn (layer 3) get non-zero grads!
    opt = torch.optim.AdamW(tail.trainable_parameters(), lr=5e-2)
    sample = cache.load_sample("t0")
    logits = tail.forward_sample(sample)
    loss = torch.nn.functional.cross_entropy(logits[:-1].float(), sample.input_ids[1:].long())
    loss.backward()
    lin_grads = [
        m.lora_B.grad.abs().sum().item()
        for name, m in tail._lora_modules.items()
        if ".linear_attn." in name and m.lora_B.grad is not None
    ]
    full_grads = [
        m.lora_B.grad.abs().sum().item()
        for name, m in tail._lora_modules.items()
        if ".self_attn." in name and m.lora_B.grad is not None
    ]
    assert lin_grads and max(lin_grads) > 0.0, "linear_attn LoRA received zero grad"
    assert full_grads and max(full_grads) > 0.0, "self_attn LoRA received zero grad"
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
    """Verify text-only Qwen4MoeForCausalLM (explicit split experts + unsharded PLE) + full assert_plugin_conformance."""
    ckpt = tmp_path / "qwen4_text"
    _build_tiny_qwen4_checkpoint(ckpt, multimodal=False, shard_ple=False, fuse_experts=False)
    # Explicitly verify split expert keys exist (convert fused -> split if upstream saved fused)
    st_path = ckpt / "model.safetensors"
    sd = load_file(str(st_path), device="cpu")
    if "model.layers.0.mlp.experts.gate_up_proj" in sd:
        for li in range(4):
            ep = f"model.layers.{li}.mlp.experts"
            gu = sd.pop(f"{ep}.gate_up_proj")
            dn = sd.pop(f"{ep}.down_proj")
            for e in range(gu.shape[0]):
                g, u = gu[e].chunk(2, dim=0)
                sd[f"{ep}.{e}.gate_proj.weight"] = g.contiguous()
                sd[f"{ep}.{e}.up_proj.weight"] = u.contiguous()
                sd[f"{ep}.{e}.down_proj.weight"] = dn[e].contiguous()
        save_file(sd, str(st_path))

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
        harvest_kwargs={"layers_per_group": 2, "store_mode": "ram", "device": "cpu"},
        tail_kwargs={"lora_r": 4, "lora_alpha": 8.0, "device": "cpu"},
    )
    assert report["parity"]["passed"] is True
    assert report["delta_parity"]["passed"] is True


def test_qwen4_astra_audit_regressions(tmp_path: Path):
    """Regressions for Astra audit findings: wrong-cut spec, cut_layer=1 PLE-in-tail, long GDN, checkpointing, dtype override, migration, FP16 export, PEFT resave, and all-linear analytical plan."""
    ckpt = tmp_path / "qwen4_reg"
    full_model, layer_prefix, _ = _build_tiny_qwen4_checkpoint(ckpt, multimodal=True, shard_ple=True, fuse_experts=True)

    # Sequence crossing GDN chunk length (>64 tokens)
    long_ids = [1] + [((i * 17 + 3) % 250) + 3 for i in range(72)]
    seqs = [
        {"id": "long_p", "ids": long_ids, "dump_logits": True},
        {"id": "short_t", "ids": [1, 9, 14, 22, 31, 40, 5, 8, 12]},
    ]

    # 1. cut_layer=1 (PLE lives INSIDE the tail!) + layers_per_group=2 + long GDN parity
    cache_c1 = catpt.harvest(ckpt, seqs, tmp_path / "cache_c1", cut_layer=1, layers_per_group=2, device="cpu")
    tail_c1 = catpt.load_tail(ckpt, cache_c1, lora_r=4, lora_alpha=8.0, device="cpu")
    assert catpt.verify_parity(tail_c1, cache_c1, min_top1_agreement=1.0, max_mean_kl=1e-4, max_rel_l2=1e-2).passed

    # 2. Wrong-cut BoundarySample MUST be rejected (P0 #1)!
    cache_c3 = catpt.harvest(ckpt, seqs, tmp_path / "cache_c3", cut_layer=3, layers_per_group=2, device="cpu")
    tail_c3 = catpt.load_tail(ckpt, cache_c3, lora_r=4, lora_alpha=8.0, device="cpu")
    with pytest.raises(ValueError, match="BoundarySpec mismatch"):
        tail_c3.forward_sample(cache_c1.load_sample("short_t"))

    # 3. Compute dtype override (F32 tail on BF16 cache, P1 #11) + module `.to(dtype=torch.float32)` migration (P1 #12)
    tail_f32 = catpt.load_tail(ckpt, cache_c1, lora_r=4, lora_alpha=8.0, dtype=torch.float32, device="cpu")
    lg_f32 = tail_f32.forward_sample(cache_c1.load_sample("short_t"))
    assert lg_f32.dtype == torch.float32 and torch.isfinite(lg_f32).all()

    tail_c1.to(dtype=torch.float32)
    lg_migrated = tail_c1.forward_sample(cache_c1.load_sample("short_t"))
    assert lg_migrated.dtype == torch.float32 and torch.isfinite(lg_migrated).all()
    assert tail_c1.layers["1"].ple.ple_embedding.ngram_embedding.weight.device.type == "cpu"

    # 4. Gradient checkpointing equivalence (P2 #21)
    torch.manual_seed(99)
    t_no_gc = catpt.load_tail(ckpt, cache_c1, lora_r=4, lora_alpha=8.0, gradient_checkpointing=False, device="cpu")
    torch.manual_seed(99)
    t_gc = catpt.load_tail(ckpt, cache_c1, lora_r=4, lora_alpha=8.0, gradient_checkpointing=True, device="cpu")
    s_t = cache_c1.load_sample("short_t")
    l1 = torch.nn.functional.cross_entropy(t_no_gc.forward_sample(s_t)[:-1].float(), s_t.input_ids[1:].long())
    l1.backward()
    l2 = torch.nn.functional.cross_entropy(t_gc.forward_sample(s_t)[:-1].float(), s_t.input_ids[1:].long())
    l2.backward()
    assert abs(l1.item() - l2.item()) < 1e-4
    for p1, p2 in zip(t_no_gc.trainable_parameters(), t_gc.trainable_parameters()):
        assert torch.allclose(p1.grad.float(), p2.grad.float(), atol=1e-3, rtol=1e-2)

    # 5. FP16 compute export MUST NOT quantize BF16 LoRA params through FP16 (P1 #13: 2^-26 survives!)
    tail_f16 = catpt.load_tail(ckpt, cache_c3, lora_r=4, lora_alpha=8.0, dtype=torch.float16, device="cpu")
    tiny_val = torch.tensor(2.0**-26, dtype=torch.bfloat16)
    first_logical, first_mod = next(iter(tail_f16._lora_modules.items()))
    with torch.no_grad():
        first_mod.lora_B.fill_(tiny_val)
    f16_peft = tail_f16.save_peft(tmp_path / "f16_peft", overwrite=True)
    exported = load_file(str(f16_peft / "adapter_model.safetensors"))
    first_b = exported[f"base_model.model.{first_logical}.lora_B.weight"]
    assert first_b.dtype == torch.bfloat16 and float(first_b.abs().min().item()) > 0.0

    # 6. Standard PEFT resave (no catpt_config.json) AND metadata-only catpt_config.json (no 'cut_layer') on subset targets (P1 #14 & P2 #3)
    tail_sub = catpt.load_tail(ckpt, cache_c1, lora_r=4, lora_alpha=8.0, target_modules=("q_proj",), device="cpu")
    sub_dir = tail_sub.save_peft(tmp_path / "sub_peft", overwrite=True)
    (sub_dir / "catpt_config.json").unlink()
    tail_sub.load_peft(sub_dir)  # min adapted layer is 3 >= cut_layer=1 -> MUST succeed!
    (sub_dir / "catpt_config.json").write_text(
        json.dumps({"format": "catpt-peft-v1", "note": "metadata_only_no_cut_layer"}) + "\n", encoding="utf-8"
    )
    tail_sub.load_peft(sub_dir)  # metadata-only sidecar without cut_layer -> MUST ALSO succeed!

    # 7. Plan metric consistency (F32 vs BF16 scales ~2x, CPU PLE excluded from GPU weight at cut=1, P1 #8)
    p_bf16 = catpt.plan(ckpt, cut_layer=1, dtype="BF16")
    p_f32 = catpt.plan(ckpt, cut_layer=1, dtype="F32")
    assert p_f32.estimated_tail_weights_gib > 1.8 * p_bf16.estimated_tail_weights_gib
    assert p_bf16.extra["estimated_cpu_ple_table_gib"] >= 0.0

    # 8. All-linear Qwen4 config with indexer_*=None MUST NOT crash cold plan (P1 #9 & P2 #2)!
    lin_only = tmp_path / "qwen4_all_linear"
    lin_only.mkdir()
    raw_cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    raw_cfg["text_config"]["layer_types"] = ["linear_attention"] * 4
    for k in ("indexer_budget", "indexer_compress_ratio", "indexer_head_dim", "indexer_kv_heads", "indexer_n_heads"):
        raw_cfg["text_config"][k] = None
    (lin_only / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    p_lin = catpt.plan(lin_only, cut_layer=2, num_tokens=100)
    assert p_lin.valid and p_lin.estimated_tail_weights_gib > 0.0
    assert p_lin.extra["weight_estimate_source"] in ("meta_skeleton", "analytical")

    # 9. Multi-file sharded checkpoint (`model.safetensors.index.json` across 2 shard files) + `_apply` non-CPU routing guard (P2 #5)
    sharded_ckpt = tmp_path / "qwen4_multi_shard"
    sharded_ckpt.mkdir()
    (sharded_ckpt / "config.json").write_text((ckpt / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    orig_sd = load_file(str(ckpt / "model.safetensors"), device="cpu")
    keys_sorted = sorted(orig_sd.keys())
    mid = len(keys_sorted) // 2
    s0 = {k: orig_sd[k] for k in keys_sorted[:mid]}
    s1 = {k: orig_sd[k] for k in keys_sorted[mid:]}
    save_file(s0, str(sharded_ckpt / "model-00001-of-00002.safetensors"))
    save_file(s1, str(sharded_ckpt / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in s0}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in s1})
    (sharded_ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}, indent=2) + "\n", encoding="utf-8"
    )
    scache = catpt.harvest(sharded_ckpt, seqs, tmp_path / "multi_shard_cache", cut_layer=1, layers_per_group=2, device="cpu")
    stail = catpt.load_tail(sharded_ckpt, scache, lora_r=4, lora_alpha=8.0, device="cpu")
    assert catpt.verify_parity(stail, scache, min_top1_agreement=1.0, max_mean_kl=1e-4, max_rel_l2=1e-2).passed
    # Verify `_ShardedSafetensorsNGramEmbedding._apply` keeps dummy routing buffer strictly on CPU if moved off-CPU
    ple_emb = stail.layers["1"].ple.ple_embedding.ngram_embedding
    ple_emb._apply(lambda t: torch.empty_like(t, device="meta"))
    assert ple_emb.weight.device.type == "cpu"

    # 10. Malformed PLE shards (missing shard_1) MUST fail loudly (P2 #21)
    bad_ckpt = tmp_path / "bad_ple"
    bad_ckpt.mkdir()
    (bad_ckpt / "config.json").write_text((ckpt / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    bad_sd = load_file(str(ckpt / "model.safetensors"), device="cpu")
    bad_sd.pop(f"{layer_prefix}.1.ple.ple_embedding.ngram_embedding.shard_1.weight")
    save_file(bad_sd, str(bad_ckpt / "model.safetensors"))
    with pytest.raises(ValueError, match="Non-contiguous PLE n-gram shards"):
        catpt.harvest(bad_ckpt, seqs, tmp_path / "bad_cache", cut_layer=2, device="cpu")
