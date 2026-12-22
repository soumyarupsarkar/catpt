"""Standalone unit tests for catpt (Cached-Activation Tail post-training)."""

from __future__ import annotations

import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import struct
import threading

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from safetensors.torch import save_file

from catpt.cache import BoundaryCache, CATBIN_HEADER_FMT, CATBIN_MAGIC, sequence_ids_hash
from catpt.exl3 import (
    SafetensorsShardReader,
    bits_from_trellis_shape,
    codebook_np,
    dequant_exl3,
    exl3_matmul_from_wq,
    unpack_trellis,
)
from catpt.models.dsv41_tail import (
    CATLoRALinear,
    DeepSeekV41Config,
    Exl3RoutedExperts,
    apply_rope_tail,
    build_compressed_rope_cs,
    fp4_qd_nograd,
    fp4_unpack,
    fp8_qd_ste,
    hc_mixes,
    hc_post,
    hc_pre,
    sparse_attn_chunked,
)
from catpt.parity import verify_logit_parity


def test_exl3_codebooks_and_batched_dequant():
    torch.manual_seed(0)
    for name in ("mul1", "mcg", "3inst"):
        cb = codebook_np(name)
        assert cb.shape == (65536,)
        assert torch.isfinite(torch.from_numpy(cb.astype("float32"))).all()

    for bits in (2, 2.5, 3, 5):
        words = int(16 * bits)
        tr = torch.randint(-32768, 32767, (2, 8, 8, words), dtype=torch.int16)
        assert bits_from_trellis_shape(tr.shape) == float(bits)
        wq = unpack_trellis(tr, "mul1")
        assert wq.shape == (2, 128, 128)
        assert wq.dtype == torch.float16
        assert torch.equal(wq[0], unpack_trellis(tr[0], "mul1"))
        suh = torch.ones((2, 128), dtype=torch.float16)
        svh = torch.ones((2, 128), dtype=torch.float16)
        w = dequant_exl3(tr, suh, svh, "mul1", out_dtype=torch.bfloat16)
        assert w.shape == (2, 128, 128)
        assert torch.isfinite(w.float()).all()

    # Verify Hadamard-on-activations exl3_matmul_from_wq matches dequant_exl3 in forward & backward
    tr = torch.randint(-32768, 32767, (8, 8, 48), dtype=torch.int16)
    suh = torch.randn(128, dtype=torch.float16)
    svh = torch.randn(128, dtype=torch.float16)
    w_dense = dequant_exl3(tr, suh, svh, "mul1", out_dtype=torch.float32)
    wq = unpack_trellis(tr, "mul1")
    x1 = torch.randn(6, 128, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y_ref = x1 @ w_dense
    y_fast = exl3_matmul_from_wq(x2, wq, suh, svh)
    assert torch.allclose(y_fast, y_ref, atol=5e-2, rtol=2e-2)
    y_ref.sum().backward()
    y_fast.sum().backward()
    assert torch.allclose(x2.grad, x1.grad, atol=5e-2, rtol=2e-2)


def test_boundary_cache_roundtrip(tmp_path):
    cache = BoundaryCache(tmp_path / "bcache")
    cache.init(cut_layer=24, model_name="deepseek-v41-keys", provenance={"variant": "keys"})
    h = torch.randn(16, 4, 32, dtype=torch.bfloat16)
    pre = torch.rand(16, 4, dtype=torch.float32)
    cache.save_sample("s0", {"h": h, "pre": pre}, metadata={"len": 16})
    loaded = cache.load_sample("s0")
    assert torch.equal(loaded["h"], h)
    assert torch.equal(loaded["pre"], pre)
    assert len(cache.list_samples()) == 1


def _write_synthetic_catbin(dump_dir, sid: str, cut_layer: int, t: int = 8):
    hc, hidden, hd, ihd = 4, 16, 32, 32
    ids = np.arange(10, 10 + t, dtype=np.int32)
    h = torch.randn(t, hc, hidden, dtype=torch.bfloat16)
    pre = torch.rand(t, hc, dtype=torch.float32)
    cc = torch.randint(0, 255, (t, hd // 2), dtype=torch.uint8)
    cs = torch.randint(0, 255, (t, hd // 16), dtype=torch.uint8)
    ic = torch.randint(0, 255, (t, ihd // 2), dtype=torch.uint8)
    is_ = torch.randint(0, 255, (t, ihd // 32), dtype=torch.uint8)
    logits = np.linspace(-2.0, 2.0, 64, dtype=np.float32)

    payload = bytearray(struct.pack(CATBIN_HEADER_FMT, CATBIN_MAGIC, cut_layer, t, hc, hidden, hd, ihd))
    payload += ids.tobytes()
    payload += h.view(torch.uint16).numpy().tobytes()
    payload += pre.numpy().tobytes()
    payload += cc.numpy().tobytes()
    payload += cs.numpy().tobytes()
    payload += ic.numpy().tobytes()
    payload += is_.numpy().tobytes()
    (dump_dir / f"{sid}.catbin").write_bytes(bytes(payload))
    (dump_dir / f"{sid}.logits.f32").write_bytes(logits.tobytes())
    return ids, h, pre, cc, is_, logits


def test_catbin_roundtrip_and_http_streaming(tmp_path):
    dump_dir = tmp_path / "catdump"
    dump_dir.mkdir()
    ids, h, pre, cc, is_, logits = _write_synthetic_catbin(dump_dir, "s00001", cut_layer=24)

    cache = BoundaryCache(dump_dir)
    manifest = cache.index_catbin_dir(cut_layer=24, model_name="deepseek-v41-keys")
    assert len(manifest["samples"]) == 1
    assert manifest["samples"][0]["has_logits"] is True
    loaded = cache.load_sample("s00001", expected_cut_layer=24)
    assert torch.equal(loaded["input_ids"], torch.from_numpy(ids).long())
    assert torch.equal(loaded["h"], h)
    assert torch.equal(loaded["pre"], pre)
    assert torch.equal(loaded["comp_codes_20"], cc)
    assert torch.equal(loaded["idx_scales_20"], is_)
    assert torch.allclose(loaded["ref_logits"], torch.from_numpy(logits))
    with pytest.raises(ValueError, match="cut_layer mismatch"):
        cache.load_sample("s00001", expected_cut_layer=36)

    # Verify read-only HTTP streaming yields identical tensors
    class _Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(dump_dir)))
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        http_cache = BoundaryCache(f"http://127.0.0.1:{port}")
        assert http_cache.exists()
        assert http_cache.read_manifest()["cut_layer"] == 24
        hloaded = http_cache.load_sample("s00001", expected_cut_layer=24)
        assert torch.equal(hloaded["h"], h)
        assert torch.allclose(hloaded["ref_logits"], torch.from_numpy(logits))
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_parity_gate_and_exact_threshold():
    ref = torch.randn(8, 256)
    rep_ok = verify_logit_parity(ref, ref + 1e-4 * torch.randn_like(ref))
    assert rep_ok.passed
    assert rep_ok.top1_agreement == 1.0
    assert rep_ok.mean_kl_ref_to_test < 1e-5

    rep_bad = verify_logit_parity(ref, -ref)
    assert not rep_bad.passed
    assert rep_bad.top1_agreement < 0.2

    # 19/20 exact 0.95 must pass min_top1_agreement=0.95 (float64 precision)
    ref20 = torch.zeros(20, 8)
    ref20[:, 0] = 5.0
    tst20 = ref20.clone()
    tst20[0, 1] = 6.0
    rep20 = verify_logit_parity(ref20, tst20, min_top1_agreement=0.95, max_mean_kl=10.0, max_rel_l2=10.0)
    assert rep20.top1_agreement == pytest.approx(0.95, abs=1e-12)
    assert rep20.passed


def test_cat_lora_linear_zero_init_and_disable_adapter():
    state = {"enabled": True}
    w = torch.randn(64, 32, dtype=torch.bfloat16)
    lin = CATLoRALinear(w, adapter_state=state, lora_r=8, lora_alpha=16.0)
    x = torch.randn(4, 64, dtype=torch.bfloat16, requires_grad=True)

    y_on = lin(x)
    state["enabled"] = False
    y_off = lin(x)
    assert torch.equal(y_on, y_off)

    state["enabled"] = True
    with torch.no_grad():
        lin.lora_B.normal_(std=0.05)
    y_mod = lin(x)
    assert not torch.allclose(y_mod, y_off)
    y_mod.float().sum().backward()
    assert lin.lora_A.grad is not None and lin.lora_A.grad.abs().sum() > 0
    assert lin.lora_B.grad is not None and lin.lora_B.grad.abs().sum() > 0
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_dsv41_primitives_differentiable():
    cfg = DeepSeekV41Config(hidden=64, heads=4, head_dim=32, rope_dim=16)
    cos, sin = build_compressed_rope_cs(cfg, 32, device="cpu")
    x = torch.randn(10, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    y = apply_rope_tail(x, cos[:10], sin[:10], 16, inverse=False)
    z = apply_rope_tail(y, cos[:10], sin[:10], 16, inverse=True)
    assert torch.allclose(z.float(), x.float(), atol=2e-2, rtol=2e-2)
    z.float().sum().backward()
    assert x.grad is not None

    kv = torch.randn(6, 64, dtype=torch.bfloat16, requires_grad=True)
    fp8_qd_ste(kv, 32).float().sum().backward()
    assert torch.allclose(kv.grad.float(), torch.ones_like(kv.grad.float()))

    h = torch.randn(12, 4, 64, dtype=torch.bfloat16, requires_grad=True)
    fn = torch.randn(24, 4 * 64, dtype=torch.float32) * 0.02
    pre, post, comb = hc_mixes(h, fn, torch.ones(3), torch.zeros(24), cfg)
    hc_post(hc_pre(h, pre), h, post, comb).float().sum().backward()
    assert h.grad is not None

    q = torch.randn(10, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    keys = torch.randn(10, 32, dtype=torch.bfloat16, requires_grad=True)
    sink = torch.zeros(4, dtype=torch.float32)
    idx = torch.arange(10).unsqueeze(0).expand(10, 10)
    o_full = sparse_attn_chunked(q, keys, sink, idx, 32**-0.5, q_block=10)
    o_chunk = sparse_attn_chunked(q, keys, sink, idx, 32**-0.5, q_block=3)
    assert torch.allclose(o_full.float(), o_chunk.float(), atol=1e-3)
    o_chunk.float().sum().backward()
    assert q.grad is not None and keys.grad is not None

    raw = torch.randn(4, 64, dtype=torch.bfloat16)
    assert fp4_qd_nograd(raw, block=16, e4m3_scale=True).shape == raw.shape
    unp = fp4_unpack(torch.zeros((4, 32), dtype=torch.uint8), torch.full((4, 4), 127, dtype=torch.uint8), block=16, e4m3_scale=False)
    assert unp.shape == (4, 64) and (unp == 0).all()


def test_batched_exl3_routed_experts_matches_naive():
    """Verify batched CSR+bmm Exl3RoutedExperts matches naive per-expert loop in fwd & bwd."""
    torch.manual_seed(7)
    n_experts, d_in, d_mid, t, top_k = 6, 128, 128, 10, 2

    moe = Exl3RoutedExperts.__new__(Exl3RoutedExperts)
    torch.nn.Module.__init__(moe)
    moe.n_experts = n_experts
    moe.chunk_size = 3
    moe.codebook = "mul1"
    moe.register_buffer("shared_w1", torch.randn(d_in, d_mid, dtype=torch.bfloat16) * 0.05, persistent=False)
    moe.register_buffer("shared_w3", torch.randn(d_in, d_mid, dtype=torch.bfloat16) * 0.05, persistent=False)
    moe.register_buffer("shared_w2", torch.randn(d_mid, d_in, dtype=torch.bfloat16) * 0.05, persistent=False)

    moe._bucket_keys = [(2.0, 2.0, 2.0), (3.0, 3.0, 3.0)]
    moe._expert_to_bucket = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (1, 0), 4: (1, 1), 5: (1, 2)}

    for bi, words in ((0, 32), (1, 48)):
        for name in ("w1", "w3", "w2"):
            moe.register_buffer(f"b{bi}_{name}_tr", torch.randint(-32768, 32767, (3, 8, 8, words), dtype=torch.int16), persistent=False)
            moe.register_buffer(f"b{bi}_{name}_suh", torch.randn(3, 128, dtype=torch.float16) * 0.2, persistent=False)
            moe.register_buffer(f"b{bi}_{name}_svh", torch.randn(3, 128, dtype=torch.float16) * 0.2, persistent=False)

    pick = torch.tensor(
        [[0, 3], [0, 4], [0, 5], [0, 1], [1, 3], [3, 4], [4, 5], [0, 5], [1, 4], [5, 0]],
        dtype=torch.long,
    )
    x1 = torch.randn(t, d_in, dtype=torch.float32, requires_grad=True)
    w1 = torch.softmax(torch.randn(t, top_k, dtype=torch.float32), dim=-1).detach().requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    y_batched = moe(x1, pick, w1, swiglu_limit=10.0)
    (y_batched * torch.linspace(0.5, 1.5, d_in)).sum().backward()

    xb = x2.to(torch.bfloat16)
    sg = (xb @ moe.shared_w1).to(torch.float32).clamp(max=10.0)
    su = (xb @ moe.shared_w3).to(torch.float32).clamp(-10.0, 10.0)
    y_ref = ((F.silu(sg) * su).to(torch.bfloat16) @ moe.shared_w2).to(torch.float32)
    for eid in range(n_experts):
        rows, slots = torch.where(pick == eid)
        if rows.numel() == 0:
            continue
        bi, pos = moe._expert_to_bucket[eid]
        wq1 = unpack_trellis(getattr(moe, f"b{bi}_w1_tr")[pos], "mul1")
        wq3 = unpack_trellis(getattr(moe, f"b{bi}_w3_tr")[pos], "mul1")
        wq2 = unpack_trellis(getattr(moe, f"b{bi}_w2_tr")[pos], "mul1")
        xs = xb.index_select(0, rows)
        g = exl3_matmul_from_wq(xs, wq1, getattr(moe, f"b{bi}_w1_suh")[pos], getattr(moe, f"b{bi}_w1_svh")[pos]).clamp(max=10.0)
        u = exl3_matmul_from_wq(xs, wq3, getattr(moe, f"b{bi}_w3_suh")[pos], getattr(moe, f"b{bi}_w3_svh")[pos]).clamp(-10.0, 10.0)
        contrib = exl3_matmul_from_wq(F.silu(g) * u, wq2, getattr(moe, f"b{bi}_w2_suh")[pos], getattr(moe, f"b{bi}_w2_svh")[pos])
        y_ref = y_ref.index_add(0, rows, contrib * w2[rows, slots].unsqueeze(-1))
    (y_ref * torch.linspace(0.5, 1.5, d_in)).sum().backward()

    assert torch.allclose(y_batched, y_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(x1.grad, x2.grad, atol=2e-3, rtol=1e-2)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-4, rtol=1e-4)


def test_hadamard_cached_under_inference_mode_supports_later_autograd():
    from catpt import exl3

    exl3._HAD_TORCH_CACHE.clear()
    with torch.inference_mode():
        h = exl3.hadamard_128("cpu", torch.float32)
        assert not h.is_inference()
    x = torch.randn(4, 128, dtype=torch.float32, requires_grad=True)
    y = exl3.hadamard_rows(x)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_boundary_cache_validation_and_http_samples_logits(tmp_path):
    # Safetensors enforces expected_cut_layer and rejects unsafe sample IDs
    cache = BoundaryCache(tmp_path / "bcache")
    cache.init(cut_layer=24, model_name="deepseek-v41-keys")
    cache.save_sample("s0", {"h": torch.zeros(2, 4, 8, dtype=torch.bfloat16)})
    assert cache.load_sample("s0", expected_cut_layer=24)["h"].shape == (2, 4, 8)
    with pytest.raises(ValueError, match="cut_layer mismatch"):
        cache.load_sample("s0", expected_cut_layer=32)
    for bad_id in ("", ".", "..", "a/b", "a\\b", "../x"):
        with pytest.raises(ValueError, match="Invalid sample_id"):
            cache.save_sample(bad_id, {"h": torch.zeros(1)})

    # HTTP cache finds logits under samples/ fallback and blocks writes
    dump_root = tmp_path / "http_root"
    samples_dir = dump_root / "samples"
    samples_dir.mkdir(parents=True)
    _, h, _, _, _, logits = _write_synthetic_catbin(samples_dir, "s_nested", cut_layer=24)
    BoundaryCache(dump_root).index_catbin_dir(cut_layer=24, model_name="deepseek-v41-keys")

    class _Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(dump_root)))
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        http_cache = BoundaryCache(f"http://127.0.0.1:{port}")
        loaded = http_cache.load_sample("s_nested", expected_cut_layer=24)
        assert torch.equal(loaded["h"], h)
        assert torch.allclose(loaded["ref_logits"], torch.from_numpy(logits))
        for fn in (
            lambda: http_cache.write_manifest({}),
            lambda: http_cache.save_sample("x", {"h": h}),
            lambda: http_cache.index_catbin_dir(cut_layer=24, model_name="m"),
        ):
            with pytest.raises(RuntimeError, match="read-only HTTP"):
                fn()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_lora_load_export_strict_shapes_scale_and_serving_guard(tmp_path):
    import json
    from safetensors import safe_open
    from safetensors.torch import save_file
    from catpt.models.dsv41_tail import DeepSeekV41Tail

    state = {"enabled": True}
    tail = DeepSeekV41Tail.__new__(DeepSeekV41Tail)
    torch.nn.Module.__init__(tail)
    tail.cut_layer = 24
    tail.lora_r = 4
    tail.lora_alpha = 8.0
    tail.target_projections = ("wkv",)
    no_lora = CATLoRALinear(torch.zeros(8, 8, dtype=torch.bfloat16), adapter_state=state, lora_r=0)
    wkv = CATLoRALinear(torch.zeros(8, 16, dtype=torch.bfloat16), adapter_state=state, lora_r=4, lora_alpha=8.0)

    class _DummyLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_idx = 24
            self.wq_a = no_lora
            self.wq_b = no_lora
            self.wkv = wkv
            self.wo_b = no_lora
            self.wo_a = torch.nn.ModuleList([])

    tail.layers = torch.nn.ModuleList([_DummyLayer()])

    # 1. Rank-1 tensor must NOT broadcast into rank-4 parameter; weights must remain untouched on error.
    orig_a = wkv.lora_A.detach().clone()
    bad_rank_dir = tmp_path / "bad_rank_peft"
    bad_rank_dir.mkdir()
    save_file(
        {
            "base_model.model.layers.24.attn.wkv.lora_A.weight": torch.ones(1, 8, dtype=torch.bfloat16),
            "base_model.model.layers.24.attn.wkv.lora_B.weight": torch.ones(16, 1, dtype=torch.bfloat16),
        },
        str(bad_rank_dir / "adapter_model.safetensors"),
        metadata={"format": "pt"},
    )
    (bad_rank_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "inference_mode": True,
                "r": 1,
                "lora_alpha": 2,
                "bias": "none",
                "fan_in_fan_out": False,
                "target_modules": ["layers.24.attn.wkv"],
            }
        )
    )
    with pytest.raises(ValueError, match="rank mismatch"):
        tail.load_lora_peft(bad_rank_dir)
    assert torch.equal(wkv.lora_A, orig_a)

    # 2. Extra unexpected key must fail BEFORE mutating parameters.
    extra_dir = tmp_path / "extra_peft"
    extra_dir.mkdir()
    save_file(
        {
            "base_model.model.layers.24.attn.wkv.lora_A.weight": torch.full((4, 8), 3.0, dtype=torch.bfloat16),
            "base_model.model.layers.24.attn.wkv.lora_B.weight": torch.full((16, 4), 2.0, dtype=torch.bfloat16),
            "base_model.model.layers.24.attn.wq_a.lora_A.weight": torch.zeros(4, 8, dtype=torch.bfloat16),
            "base_model.model.layers.24.attn.wq_a.lora_B.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
        },
        str(extra_dir / "adapter_model.safetensors"),
        metadata={"format": "pt"},
    )
    (extra_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "inference_mode": True,
                "r": 4,
                "lora_alpha": 8,
                "bias": "none",
                "fan_in_fan_out": False,
                "target_modules": ["layers.24.attn.wkv", "layers.24.attn.wq_a"],
            }
        )
    )
    with pytest.raises(ValueError, match="Unexpected LoRA tensors"):
        tail.load_lora_peft(extra_dir)
    assert torch.equal(wkv.lora_A, orig_a)

    # 3. Loading a custom scale (without optional catpt_config.json!) updates tail.lora_alpha so re-export preserves scale.
    good_dir = tmp_path / "good_peft"
    good_dir.mkdir()
    save_file(
        {
            "base_model.model.layers.24.attn.wkv.lora_A.weight": torch.full((4, 8), 1.5, dtype=torch.bfloat16),
            "base_model.model.layers.24.attn.wkv.lora_B.weight": torch.full((16, 4), 0.5, dtype=torch.bfloat16),
        },
        str(good_dir / "adapter_model.safetensors"),
        metadata={"format": "pt"},
    )
    (good_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "inference_mode": True,
                "r": 4,
                "lora_alpha": 12.0,
                "lora_dropout": 0.0,
                "bias": "none",
                "fan_in_fan_out": False,
                "target_modules": ["layers.24.attn.wkv"],
            }
        )
    )
    info = tail.load_lora_peft(good_dir)
    assert info.catpt_config_path is None
    assert wkv.scale == pytest.approx(3.0)
    assert tail.lora_alpha == pytest.approx(12.0)
    reexport_dir = tmp_path / "reexport_peft"
    tail.save_lora_peft(reexport_dir, base_model_name_or_path="org/model")
    cfg = json.loads((reexport_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["peft_type"] == "LORA"
    assert cfg["r"] == 4
    assert cfg["lora_alpha"] == 12 and isinstance(cfg["lora_alpha"], int)
    assert cfg["target_modules"] == ["layers.24.attn.wkv"]
    assert cfg["base_model_name_or_path"] == "org/model"
    assert "cut_layer" not in cfg
    with safe_open(str(reexport_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        assert f.metadata() == {"format": "pt"}
        assert sorted(f.keys()) == [
            "base_model.model.layers.24.attn.wkv.lora_A.weight",
            "base_model.model.layers.24.attn.wkv.lora_B.weight",
        ]

    # 4. Exporting wo_a.slice.* is blocked by default for serving compatibility unless opted in.
    tail.layers[0].wo_a = torch.nn.ModuleList(
        [CATLoRALinear(torch.zeros(8, 8, dtype=torch.bfloat16), adapter_state=state, lora_r=4, lora_alpha=8.0)]
    )
    with pytest.raises(ValueError, match="Unsupported CAT-LoRA tensor key"):
        tail.save_lora_peft(tmp_path / "wo_a_blocked")
    out = tail.save_lora_peft(tmp_path / "wo_a_ok", allow_non_serving=True)
    assert (out / "adapter_model.safetensors").is_file()
    assert (out / "adapter_config.json").is_file()


def test_exl3_mixed_codebook_buckets_and_invalid_chunk_size():
    torch.manual_seed(11)
    moe = Exl3RoutedExperts.__new__(Exl3RoutedExperts)
    torch.nn.Module.__init__(moe)
    moe.n_experts = 2
    moe.chunk_size = 2
    moe.codebook = "mul1"
    moe.register_buffer("shared_w1", torch.zeros(128, 128, dtype=torch.bfloat16), persistent=False)
    moe.register_buffer("shared_w3", torch.zeros(128, 128, dtype=torch.bfloat16), persistent=False)
    moe.register_buffer("shared_w2", torch.zeros(128, 128, dtype=torch.bfloat16), persistent=False)
    moe._bucket_keys = [(2.0, 2.0, 2.0, "mul1", "mcg", "3inst"), (2.0, 2.0, 2.0, "3inst", "mul1", "mcg")]
    moe._bucket_codebooks = [("mul1", "mcg", "3inst"), ("3inst", "mul1", "mcg")]
    moe._expert_to_bucket = {0: (0, 0), 1: (1, 0)}
    for bi in (0, 1):
        for name in ("w1", "w3", "w2"):
            moe.register_buffer(f"b{bi}_{name}_tr", torch.randint(-32768, 32767, (1, 8, 8, 32), dtype=torch.int16), persistent=False)
            moe.register_buffer(f"b{bi}_{name}_suh", torch.randn(1, 128, dtype=torch.float16) * 0.2, persistent=False)
            moe.register_buffer(f"b{bi}_{name}_svh", torch.randn(1, 128, dtype=torch.float16) * 0.2, persistent=False)
    x = torch.randn(2, 128, dtype=torch.float32)
    pick = torch.tensor([[0], [1]], dtype=torch.long)
    wts = torch.ones(2, 1, dtype=torch.float32)
    y = moe(x, pick, wts)
    # Reference using exact per-bucket (w1, w3, w2) codebooks
    xb = x.to(torch.bfloat16)
    y_ref = torch.zeros_like(y)
    for eid, (cb1, cb3, cb2) in enumerate(moe._bucket_codebooks):
        wq1 = unpack_trellis(getattr(moe, f"b{eid}_w1_tr")[0], cb1)
        wq3 = unpack_trellis(getattr(moe, f"b{eid}_w3_tr")[0], cb3)
        wq2 = unpack_trellis(getattr(moe, f"b{eid}_w2_tr")[0], cb2)
        g = exl3_matmul_from_wq(xb[eid : eid + 1], wq1, getattr(moe, f"b{eid}_w1_suh")[0], getattr(moe, f"b{eid}_w1_svh")[0]).clamp(max=10.0)
        u = exl3_matmul_from_wq(xb[eid : eid + 1], wq3, getattr(moe, f"b{eid}_w3_suh")[0], getattr(moe, f"b{eid}_w3_svh")[0]).clamp(-10.0, 10.0)
        y_ref[eid : eid + 1] = exl3_matmul_from_wq(F.silu(g) * u, wq2, getattr(moe, f"b{eid}_w2_suh")[0], getattr(moe, f"b{eid}_w2_svh")[0])
    assert torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4)

    moe.chunk_size = -1
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        moe(x, pick, wts)


def test_exl3_overlay_codebook_replacement(tmp_path):
    """Overlays switching EXL3 codebooks (.mul1 -> .mcg or implicit 3inst) must clear stale markers."""
    torch.manual_seed(23)
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    prefix = "model.layers.0.self_attn.wo_b"
    base_tr = torch.randint(-32768, 32767, (8, 8, 32), dtype=torch.int16)
    base_suh = torch.randn(128, dtype=torch.float16) * 0.25
    base_svh = torch.randn(128, dtype=torch.float16) * 0.25
    save_file(
        {
            f"{prefix}.trellis": base_tr,
            f"{prefix}.suh": base_suh,
            f"{prefix}.svh": base_svh,
            f"{prefix}.mul1": torch.ones(1, dtype=torch.uint32),
        },
        str(base_dir / "model.safetensors"),
    )

    ov_tr = torch.randint(-32768, 32767, (8, 8, 32), dtype=torch.int16)
    ov_suh = torch.randn(128, dtype=torch.float16) * 0.25
    ov_svh = torch.randn(128, dtype=torch.float16) * 0.25

    # Case 1: Base uses .mul1, overlay replaces tensor with .mcg
    ov_mcg = tmp_path / "overlay_mcg.safetensors"
    save_file(
        {
            f"{prefix}.trellis": ov_tr,
            f"{prefix}.suh": ov_suh,
            f"{prefix}.svh": ov_svh,
            f"{prefix}.mcg": torch.ones(1, dtype=torch.uint32),
        },
        str(ov_mcg),
    )
    reader_mcg = SafetensorsShardReader(base_dir, overlay_file=ov_mcg)
    assert reader_mcg.codebook(prefix) == "mcg"
    got_mcg = reader_mcg.dequant_linear(prefix, device="cpu", out_dtype=torch.float32)
    want_mcg = dequant_exl3(ov_tr, ov_suh, ov_svh, "mcg", out_dtype=torch.float32)
    wrong_mul1 = dequant_exl3(ov_tr, ov_suh, ov_svh, "mul1", out_dtype=torch.float32)
    assert torch.allclose(got_mcg, want_mcg, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(got_mcg, wrong_mul1, atol=1e-3)

    # Case 2: Base uses .mul1, overlay replaces tensor with implicit 3inst (no marker)
    ov_3inst = tmp_path / "overlay_3inst.safetensors"
    save_file(
        {
            f"{prefix}.trellis": ov_tr,
            f"{prefix}.suh": ov_suh,
            f"{prefix}.svh": ov_svh,
        },
        str(ov_3inst),
    )
    reader_3inst = SafetensorsShardReader(base_dir, overlay_file=ov_3inst)
    assert reader_3inst.codebook(prefix) == "3inst"
    got_3inst = reader_3inst.dequant_linear(prefix, device="cpu", out_dtype=torch.float32)
    want_3inst = dequant_exl3(ov_tr, ov_suh, ov_svh, "3inst", out_dtype=torch.float32)
    assert torch.allclose(got_3inst, want_3inst, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(got_3inst, wrong_mul1, atol=1e-3)

    # Case 3: Ambiguous overlay carrying both .mul1 and .mcg raises clearly
    ov_bad = tmp_path / "overlay_ambiguous.safetensors"
    save_file(
        {
            f"{prefix}.trellis": ov_tr,
            f"{prefix}.suh": ov_suh,
            f"{prefix}.svh": ov_svh,
            f"{prefix}.mul1": torch.ones(1, dtype=torch.uint32),
            f"{prefix}.mcg": torch.ones(1, dtype=torch.uint32),
        },
        str(ov_bad),
    )
    reader_bad = SafetensorsShardReader(base_dir, overlay_file=ov_bad)
    with pytest.raises(ValueError, match="Ambiguous EXL3 codebook markers"):
        reader_bad.codebook(prefix)


def test_boundary_cache_run_binding_and_stale_sample_rejection(tmp_path):
    """Cache reuse across different runs/models or stale/orphan samples must be rejected (local + HTTP)."""
    cache_dir = tmp_path / "cache"
    ids_a = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    ids_b = torch.tensor([9, 8, 7, 6], dtype=torch.long)

    # 1. Initialize for model A and save s00000
    c_a = BoundaryCache(cache_dir)
    c_a.init(cut_layer=24, model_name="model_A", run_fingerprint="fp_model_a", provenance={"model": "A"})
    c_a.save_sample("s00000", {"h": torch.randn(4, 8, dtype=torch.bfloat16), "input_ids": ids_a})
    stale_copy = tmp_path / "stale_s00000.safetensors"
    stale_copy.write_bytes((cache_dir / "samples" / "s00000.safetensors").read_bytes())

    # 2. Reinitializing same directory without overwrite=True must fail
    with pytest.raises(FileExistsError, match="overwrite=True"):
        BoundaryCache(cache_dir).init(cut_layer=24, model_name="model_B", run_fingerprint="fp_model_b")

    # 3. Reinitializing with overwrite=True removes stale s00000
    c_b = BoundaryCache(cache_dir)
    c_b.init(
        cut_layer=24,
        model_name="model_B",
        run_fingerprint="fp_model_b",
        provenance={"model": "B"},
        overwrite=True,
    )
    assert not (cache_dir / "samples" / "s00000.safetensors").exists()
    with pytest.raises(KeyError, match="not listed in BoundaryCache manifest"):
        c_b.load_sample("s00000")

    # 4. Even if an orphan s00000 file exists on disk, unindexed loads fail
    (cache_dir / "samples" / "s00000.safetensors").write_bytes(stale_copy.read_bytes())
    with pytest.raises(KeyError, match="not listed in BoundaryCache manifest"):
        c_b.load_sample("s00000")

    # 5. Save valid sample under model B and validate fingerprint/token-ID checks locally
    c_b.save_sample("s00000", {"h": torch.randn(4, 8, dtype=torch.bfloat16), "input_ids": ids_b})
    hash_b = sequence_ids_hash(ids_b)

    reader = BoundaryCache(cache_dir)
    reader.validate_manifest(
        expected_cut_layer=24,
        expected_run_fingerprint="fp_model_b",
        expected_provenance={"model": "B"},
        expected_sequences={"s00000": hash_b},
    )
    with pytest.raises(ValueError, match="run_fingerprint mismatch"):
        reader.validate_manifest(expected_cut_layer=24, expected_run_fingerprint="fp_model_a")
    with pytest.raises(ValueError, match="sequence hash mismatch"):
        reader.validate_manifest(expected_cut_layer=24, expected_sequences={"s00000": sequence_ids_hash(ids_a)})
    with pytest.raises(ValueError, match="run_fingerprint mismatch"):
        reader.load_sample("s00000", expected_cut_layer=24, expected_run_fingerprint="fp_model_a")
    with pytest.raises(ValueError, match="token-ID hash mismatch"):
        reader.load_sample("s00000", expected_cut_layer=24, expected_ids_sha256=sequence_ids_hash(ids_a))
    loaded = reader.load_sample(
        "s00000",
        expected_cut_layer=24,
        expected_run_fingerprint="fp_model_b",
        expected_ids_sha256=hash_b,
    )
    assert torch.equal(loaded["input_ids"], ids_b)

    # 6. index_catbin_dir validates exact expected_sequences (rejects missing, extra, or wrong tokens)
    #    and enforces manifest + per-sample checks over BOTH local FS and HTTP streaming
    cb_dir = tmp_path / "catbin_bound"
    cb_dir.mkdir()
    ids_np, *_ = _write_synthetic_catbin(cb_dir, "s00000", cut_layer=24, t=4)
    want_hash = sequence_ids_hash(ids_np)

    cb = BoundaryCache(cb_dir)
    with pytest.raises(ValueError, match="token-ID mismatch"):
        cb.index_catbin_dir(
            cut_layer=24, model_name="m", run_fingerprint="fp_cb", expected_sequences={"s00000": "0" * 64}
        )
    with pytest.raises(ValueError, match="sample set mismatch"):
        cb.index_catbin_dir(
            cut_layer=24,
            model_name="m",
            run_fingerprint="fp_cb",
            expected_sequences={"s00000": want_hash, "s00001": want_hash},
        )
    manifest = cb.index_catbin_dir(
        cut_layer=24, model_name="m", run_fingerprint="fp_cb", expected_sequences={"s00000": want_hash}
    )
    assert manifest["run_fingerprint"] == "fp_cb"
    by_id = {s["id"]: s for s in manifest["samples"]}
    assert by_id["s00000"]["ids_sha256"] == want_hash

    class _Quiet(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(cb_dir)))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        http_cb = BoundaryCache(f"http://127.0.0.1:{srv.server_address[1]}")
        for rdr in (BoundaryCache(cb_dir), http_cb):
            rdr.validate_manifest(
                expected_cut_layer=24,
                expected_run_fingerprint="fp_cb",
                expected_sequences={"s00000": want_hash},
            )
            with pytest.raises(ValueError, match="run_fingerprint mismatch"):
                rdr.validate_manifest(expected_cut_layer=24, expected_run_fingerprint="fp_wrong")
            with pytest.raises(ValueError, match="sequence hash mismatch"):
                rdr.validate_manifest(expected_cut_layer=24, expected_sequences={"s00000": "0" * 64})
            with pytest.raises(ValueError, match="run_fingerprint mismatch"):
                rdr.load_sample("s00000", expected_cut_layer=24, expected_run_fingerprint="fp_wrong")
            with pytest.raises(ValueError, match="token-ID hash mismatch"):
                rdr.load_sample("s00000", expected_cut_layer=24, expected_ids_sha256="0" * 64)
            out_cb = rdr.load_sample(
                "s00000",
                expected_cut_layer=24,
                expected_run_fingerprint="fp_cb",
                expected_ids_sha256=want_hash,
            )
            assert torch.equal(out_cb["input_ids"], torch.from_numpy(ids_np).to(torch.long))

        # Drop an unexpected extra .catbin file: rejected both as orphan load (local+HTTP) and on re-index
        _write_synthetic_catbin(cb_dir, "s99999", cut_layer=24, t=4)
        for rdr in (BoundaryCache(cb_dir), http_cb):
            with pytest.raises(KeyError, match="not listed in BoundaryCache manifest"):
                rdr.load_sample("s99999")
    finally:
        srv.shutdown()
        srv.server_close()

    with pytest.raises(ValueError, match="sample set mismatch"):
        cb.index_catbin_dir(
            cut_layer=24, model_name="m", run_fingerprint="fp_cb", expected_sequences={"s00000": want_hash}
        )


def _write_catbin_with_fill(dest_dir, sid: str, cut_layer: int, ids: np.ndarray, h_fill: float, logits_val: float | None = None):
    t = int(ids.shape[0])
    hc, hidden, hd, ihd = 4, 16, 32, 32
    h = torch.full((t, hc, hidden), h_fill, dtype=torch.bfloat16)
    pre = torch.full((t, hc), 0.25, dtype=torch.float32)
    payload = bytearray(struct.pack(CATBIN_HEADER_FMT, CATBIN_MAGIC, cut_layer, t, hc, hidden, hd, ihd))
    payload += ids.astype(np.int32).tobytes()
    payload += h.view(torch.uint16).numpy().tobytes()
    payload += pre.numpy().tobytes()
    payload += np.zeros((t, hd // 2), dtype=np.uint8).tobytes()
    payload += np.zeros((t, hd // 16), dtype=np.uint8).tobytes()
    payload += np.zeros((t, ihd // 2), dtype=np.uint8).tobytes()
    payload += np.zeros((t, ihd // 32), dtype=np.uint8).tobytes()
    (dest_dir / f"{sid}.catbin").write_bytes(bytes(payload))
    if logits_val is not None:
        (dest_dir / f"{sid}.logits.f32").write_bytes(np.full(64, logits_val, dtype=np.float32).tobytes())


def test_catbin_canonical_paths_and_duplicate_location_rejection(tmp_path):
    """Local and HTTP readers must resolve the exact manifest-indexed path; duplicate locations must fail."""
    ids_x = np.array([11, 22, 33, 44], dtype=np.int32)
    hash_x = sequence_ids_hash(ids_x)

    class _Quiet(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    def _serve_and_check(cache_dir, expected_rel, expected_fill, expected_logit):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(cache_dir)))
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            local_c = BoundaryCache(cache_dir)
            http_c = BoundaryCache(f"http://127.0.0.1:{srv.server_address[1]}")
            manifest = local_c.read_manifest()
            by_id = {s["id"]: s for s in manifest["samples"]}
            assert by_id["s00000"]["file"] == expected_rel
            for rdr in (local_c, http_c):
                got = rdr.load_sample(
                    "s00000",
                    expected_cut_layer=24,
                    expected_run_fingerprint="fp_loc",
                    expected_ids_sha256=hash_x,
                )
                assert torch.allclose(got["h"].float(), torch.full_like(got["h"].float(), expected_fill))
                assert torch.allclose(got["ref_logits"], torch.full((64,), expected_logit, dtype=torch.float32))
        finally:
            srv.shutdown()
            srv.server_close()

    # 1. Root-only layout
    root_only = tmp_path / "root_only"
    root_only.mkdir()
    _write_catbin_with_fill(root_only, "s00000", 24, ids_x, h_fill=1.0, logits_val=1.5)
    BoundaryCache(root_only).index_catbin_dir(
        cut_layer=24, model_name="m", run_fingerprint="fp_loc", expected_sequences={"s00000": hash_x}
    )
    _serve_and_check(root_only, "s00000.catbin", 1.0, 1.5)

    # 2. samples/-only layout
    sub_only = tmp_path / "sub_only"
    (sub_only / "samples").mkdir(parents=True)
    _write_catbin_with_fill(sub_only / "samples", "s00000", 24, ids_x, h_fill=2.0, logits_val=2.5)
    BoundaryCache(sub_only).index_catbin_dir(
        cut_layer=24, model_name="m", run_fingerprint="fp_loc", expected_sequences={"s00000": hash_x}
    )
    _serve_and_check(sub_only, "samples/s00000.catbin", 2.0, 2.5)

    # 3. Mixed non-overlapping layout (s00000 in root, s00001 in samples/): both readers agree per sample
    mixed_ok = tmp_path / "mixed_ok"
    (mixed_ok / "samples").mkdir(parents=True)
    ids_y = np.array([55, 66, 77, 88], dtype=np.int32)
    hash_y = sequence_ids_hash(ids_y)
    _write_catbin_with_fill(mixed_ok, "s00000", 24, ids_x, h_fill=1.0, logits_val=1.0)
    _write_catbin_with_fill(mixed_ok / "samples", "s00001", 24, ids_y, h_fill=2.0, logits_val=2.0)
    BoundaryCache(mixed_ok).index_catbin_dir(
        cut_layer=24,
        model_name="m",
        run_fingerprint="fp_mixed",
        expected_sequences={"s00000": hash_x, "s00001": hash_y},
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(mixed_ok)))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for rdr in (BoundaryCache(mixed_ok), BoundaryCache(f"http://127.0.0.1:{srv.server_address[1]}")):
            g0 = rdr.load_sample("s00000", expected_cut_layer=24, expected_run_fingerprint="fp_mixed", expected_ids_sha256=hash_x)
            g1 = rdr.load_sample("s00001", expected_cut_layer=24, expected_run_fingerprint="fp_mixed", expected_ids_sha256=hash_y)
            assert torch.allclose(g0["h"].float(), torch.full_like(g0["h"].float(), 1.0))
            assert torch.allclose(g1["h"].float(), torch.full_like(g1["h"].float(), 2.0))
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. Mixed-layout duplicate sample ID (identical token IDs X, hidden states 1 vs 2) MUST be rejected
    dup_dir = tmp_path / "dup_mixed"
    (dup_dir / "samples").mkdir(parents=True)
    _write_catbin_with_fill(dup_dir, "s00000", 24, ids_x, h_fill=1.0)
    _write_catbin_with_fill(dup_dir / "samples", "s00000", 24, ids_x, h_fill=2.0)
    with pytest.raises(ValueError, match="Conflicting duplicate sample_id"):
        BoundaryCache(dup_dir).index_catbin_dir(
            cut_layer=24, model_name="m", run_fingerprint="fp_dup", expected_sequences={"s00000": hash_x}
        )


def test_producer_metadata_verification_and_rebinding_refusal(tmp_path):
    """Producer identity is verified on bind; incompatible rebinding and post-hoc spoofing are rejected."""
    ids_x = np.array([1, 2, 3, 4], dtype=np.int32)
    hash_x = sequence_ids_hash(ids_x)
    ckpt_a = {"config_sha256": "aaa", "weights_fingerprint": "w_aaa"}
    ckpt_b = {"config_sha256": "aaa", "weights_fingerprint": "w_bbb"}
    ov_a = {"size": 100, "sha256": "ov_aaa"}

    d = tmp_path / "prod_cache"
    d.mkdir()
    _write_catbin_with_fill(d, "s00000", 24, ids_x, h_fill=1.0)
    cache = BoundaryCache(d)

    # Without producer.json, require_producer=True fails; require_producer=False marks producer_verified=False
    with pytest.raises(FileNotFoundError, match="producer.json"):
        cache.index_catbin_dir(
            cut_layer=24,
            model_name="A",
            run_fingerprint="fp_a",
            provenance={"checkpoint_provenance": ckpt_a, "overlay_provenance": ov_a},
            expected_sequences={"s00000": hash_x},
            require_producer=True,
        )
    m_post = cache.index_catbin_dir(
        cut_layer=24,
        model_name="A",
        run_fingerprint="fp_a",
        provenance={"checkpoint_provenance": ckpt_a, "overlay_provenance": ov_a},
        expected_sequences={"s00000": hash_x},
        require_producer=False,
    )
    assert m_post["producer_verified"] is False
    assert m_post["binding_mode"] == "post_hoc_unverified"
    with pytest.raises(ValueError, match="producer_verified"):
        cache.validate_manifest(expected_cut_layer=24, expected_run_fingerprint="fp_a", require_producer_verified=True)

    # Incompatible rebinding of already-bound cache to B MUST fail even with identical tokens
    with pytest.raises(ValueError, match="Cannot rebind BoundaryCache"):
        cache.index_catbin_dir(
            cut_layer=24,
            model_name="B",
            run_fingerprint="fp_b",
            provenance={"checkpoint_provenance": ckpt_b, "overlay_provenance": ov_a},
            expected_sequences={"s00000": hash_x},
            require_producer=False,
        )

    # Fresh dump with dump-time producer.json for A
    d2 = tmp_path / "prod_verified"
    d2.mkdir()
    _write_catbin_with_fill(d2, "s00000", 24, ids_x, h_fill=1.0)
    c2 = BoundaryCache(d2)
    c2.write_producer_metadata(
        cut_layer=24,
        producer="unit-dumper",
        checkpoint_provenance=ckpt_a,
        overlay_provenance=ov_a,
    )
    # Binding as B fails against A's producer.json
    with pytest.raises(ValueError, match="Producer checkpoint mismatch"):
        c2.index_catbin_dir(
            cut_layer=24,
            model_name="B",
            run_fingerprint="fp_b",
            provenance={"checkpoint_provenance": ckpt_b, "overlay_provenance": ov_a},
            expected_sequences={"s00000": hash_x},
            require_producer=True,
        )
    # Binding as A succeeds with producer_verified=True and passes strict validate_manifest
    m_ok = c2.index_catbin_dir(
        cut_layer=24,
        model_name="A",
        run_fingerprint="fp_a",
        provenance={"checkpoint_provenance": ckpt_a, "overlay_provenance": ov_a},
        expected_sequences={"s00000": hash_x},
        require_producer=True,
    )
    assert m_ok["producer_verified"] is True
    assert m_ok["binding_mode"] == "producer_verified"
    c2.validate_manifest(expected_cut_layer=24, expected_run_fingerprint="fp_a", require_producer_verified=True)
    # Idempotent re-index for A still succeeds, while rebinding to B fails
    c2.index_catbin_dir(
        cut_layer=24,
        model_name="A",
        run_fingerprint="fp_a",
        provenance={"checkpoint_provenance": ckpt_a, "overlay_provenance": ov_a},
        expected_sequences={"s00000": hash_x},
        require_producer=True,
    )
    with pytest.raises(ValueError, match="Cannot rebind BoundaryCache"):
        c2.index_catbin_dir(
            cut_layer=24,
            model_name="B",
            run_fingerprint="fp_b",
            provenance={"checkpoint_provenance": ckpt_b, "overlay_provenance": ov_a},
            expected_sequences={"s00000": hash_x},
            require_producer=True,
        )


def test_load_sample_verifies_consumed_catbin_and_logits_digests_local_and_http(tmp_path):
    """Ordinary local & HTTP load_sample must reject tampered activations or ref logits against recorded SHA-256s."""
    import json

    ids_x = np.array([7, 8, 9, 10], dtype=np.int32)
    hash_x = sequence_ids_hash(ids_x)
    ckpt_a = {"config_sha256": "aaa", "weights_fingerprint": "w_aaa"}
    ov_a = {"size": 100, "sha256": "ov_aaa"}

    d = tmp_path / "integrity_cache"
    d.mkdir()
    _write_catbin_with_fill(d, "s00000", 24, ids_x, h_fill=1.0, logits_val=1.5)
    orig_catbin = (d / "s00000.catbin").read_bytes()
    orig_logits = (d / "s00000.logits.f32").read_bytes()

    local_cache = BoundaryCache(d)
    local_cache.write_producer_metadata(
        cut_layer=24,
        producer="unit-dumper",
        checkpoint_provenance=ckpt_a,
        overlay_provenance=ov_a,
    )
    manifest = local_cache.index_catbin_dir(
        cut_layer=24,
        model_name="A",
        run_fingerprint="fp_a",
        provenance={"checkpoint_provenance": ckpt_a, "overlay_provenance": ov_a},
        expected_sequences={"s00000": hash_x},
        require_producer=True,
    )
    assert manifest["samples"][0]["catbin_sha256"]
    assert manifest["samples"][0]["logits_sha256"]

    class _Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(d)))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        http_cache = BoundaryCache(f"http://127.0.0.1:{srv.server_address[1]}")

        # 1. Valid freshly bound cache validates and loads cleanly both locally and over HTTP
        for rdr in (local_cache, http_cache):
            rdr.validate_manifest(
                expected_cut_layer=24,
                expected_run_fingerprint="fp_a",
                expected_sequences={"s00000": hash_x},
                require_producer_verified=True,
            )
            loaded = rdr.load_sample(
                "s00000",
                expected_cut_layer=24,
                expected_run_fingerprint="fp_a",
                expected_ids_sha256=hash_x,
            )
            assert torch.allclose(loaded["h"].float(), torch.full_like(loaded["h"].float(), 1.0))
            assert torch.allclose(loaded["ref_logits"], torch.full_like(loaded["ref_logits"], 1.5))

        # 2. Same-header, same-token-ID activation replacement (1.0 -> 2.0) MUST be rejected on consumption
        _write_catbin_with_fill(d, "s00000", 24, ids_x, h_fill=2.0, logits_val=1.5)
        for rdr in (local_cache, http_cache):
            with pytest.raises(ValueError, match="CATBIN SHA-256 mismatch"):
                rdr.load_sample(
                    "s00000",
                    expected_cut_layer=24,
                    expected_run_fingerprint="fp_a",
                    expected_ids_sha256=hash_x,
                )

        # 3. Restore valid .catbin and tamper with .logits.f32 -> MUST be rejected on consumption
        (d / "s00000.catbin").write_bytes(orig_catbin)
        (d / "s00000.logits.f32").write_bytes(np.full(32, 9.5, dtype=np.float32).tobytes())
        for rdr in (local_cache, http_cache):
            with pytest.raises(ValueError, match="Reference logits SHA-256 mismatch"):
                rdr.load_sample(
                    "s00000",
                    expected_cut_layer=24,
                    expected_run_fingerprint="fp_a",
                    expected_ids_sha256=hash_x,
                )

        # 4. Missing .logits.f32 when logits_sha256 is recorded -> MUST be rejected
        (d / "s00000.logits.f32").unlink()
        for rdr in (local_cache, http_cache):
            with pytest.raises(FileNotFoundError, match="Reference logits sidecar missing"):
                rdr.load_sample(
                    "s00000",
                    expected_cut_layer=24,
                    expected_run_fingerprint="fp_a",
                    expected_ids_sha256=hash_x,
                )

        # 5. Stripping catbin_sha256 from manifest.json while claiming producer_verified=True MUST fail validate_manifest
        (d / "s00000.logits.f32").write_bytes(orig_logits)
        orig_manifest_text = (d / "manifest.json").read_text(encoding="utf-8")
        stripped = json.loads(orig_manifest_text)
        del stripped["samples"][0]["catbin_sha256"]
        (d / "manifest.json").write_text(json.dumps(stripped), encoding="utf-8")
        for rdr in (BoundaryCache(d), BoundaryCache(f"http://127.0.0.1:{srv.server_address[1]}")):
            with pytest.raises(ValueError, match="catbin_sha256 mismatch against producer.json"):
                rdr.validate_manifest(
                    expected_cut_layer=24,
                    expected_run_fingerprint="fp_a",
                    require_producer_verified=True,
                )

        # 6. Explicit legacy compatibility: manifest without catbin_sha256/logits_sha256 still loads when not producer-verified
        legacy_dir = tmp_path / "legacy_nodigest"
        legacy_dir.mkdir()
        _write_catbin_with_fill(legacy_dir, "s00000", 24, ids_x, h_fill=3.0, logits_val=3.5)
        (legacy_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "format": "catpt-boundary-cache-v1",
                    "model_name": "legacy",
                    "cut_layer": 24,
                    "samples": [{"id": "s00000", "file": "s00000.catbin", "format": "catbin01", "ids_sha256": hash_x}],
                }
            ),
            encoding="utf-8",
        )
        leg_out = BoundaryCache(legacy_dir).load_sample("s00000", expected_cut_layer=24)
        assert torch.allclose(leg_out["h"].float(), torch.full_like(leg_out["h"].float(), 3.0))
        assert torch.allclose(leg_out["ref_logits"], torch.full_like(leg_out["ref_logits"], 3.5))
    finally:
        srv.shutdown()
        srv.server_close()


def test_catbin02_fp8_kv_roundtrip_and_indexing(tmp_path: Path) -> None:
    """Verify CATBIN02 (upstream TensorFold fp8_bf16 KV + FP8 index keys) decoding, indexing, and tamper checks."""
    import json

    from catpt.cache import CATBIN02_MAGIC, CATBIN_HEADER_FMT, BoundaryCache, sequence_ids_hash

    d = tmp_path / "catbin02"
    d.mkdir()
    t, hc, hidden, head_dim, idx_dim = 3, 4, 8, 512, 128
    ids = np.array([101, 202, 303], dtype="<i4")
    h_bf16 = torch.full((t, hc, hidden), 1.5, dtype=torch.bfloat16)
    pre_f32 = torch.full((t, hc), 0.25, dtype=torch.float32)

    # Encode known fp8_bf16 KV rows: 7 tiles of 64 NoPE e4m3 values with scale 2^(129-127)=4.0, plus 64 bf16 RoPE dims
    comp_v = np.zeros((t, 576), dtype=np.uint8)
    comp_s = np.zeros((t, 8), dtype=np.uint8)
    nope_q = torch.full((t, 448), 1.5, dtype=torch.float8_e4m3fn).view(torch.uint8).numpy()
    rope_u16 = torch.full((t, 64), -2.25, dtype=torch.bfloat16).view(torch.uint16).numpy()
    comp_v[:, :448] = nope_q
    comp_v[:, 448:576] = rope_u16.view(np.uint8)
    comp_s[:, :7] = 129  # 2^(129 - 127) = 4.0 -> 1.5 * 4.0 = 6.0

    # Encode known FP8 index keys: 128 e4m3 values = 2.0, scale = 0.5 -> 1.0
    idx_k = np.zeros((t, 132), dtype=np.uint8)
    idx_k[:, :128] = torch.full((t, 128), 2.0, dtype=torch.float8_e4m3fn).view(torch.uint8).numpy()
    idx_k[:, 128:132] = np.full((t, 1), 0.5, dtype="<f4").view(np.uint8)

    hdr = struct.pack(CATBIN_HEADER_FMT, CATBIN02_MAGIC, 24, t, hc, hidden, head_dim, idx_dim)
    payload = (
        hdr
        + ids.tobytes()
        + h_bf16.view(torch.uint16).numpy().tobytes()
        + pre_f32.numpy().tobytes()
        + comp_v.tobytes()
        + comp_s.tobytes()
        + idx_k.tobytes()
    )
    (d / "p000.catbin").write_bytes(payload)

    cache = BoundaryCache(d)
    cache.index_catbin_dir(
        model_name="dsv41-1214",
        cut_layer=24,
        run_fingerprint="fp_1214",
        expected_sequences={"p000": sequence_ids_hash(ids)},
    )
    meta = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert meta["samples"][0]["format"] == "catbin02"

    loaded = cache.load_sample(
        "p000",
        expected_cut_layer=24,
        expected_run_fingerprint="fp_1214",
        expected_ids_sha256=sequence_ids_hash(ids),
    )
    assert loaded["comp_kv_20"].shape == (t, 512)
    assert loaded["comp_kv_20"].dtype == torch.bfloat16
    assert torch.allclose(loaded["comp_kv_20"][:, :448].float(), torch.full((t, 448), 6.0))
    assert torch.allclose(loaded["comp_kv_20"][:, 448:].float(), torch.full((t, 64), -2.25))
    assert loaded["idx_k_20"].shape == (t, 128)
    assert loaded["idx_k_20"].dtype == torch.bfloat16
    assert torch.allclose(loaded["idx_k_20"].float(), torch.full((t, 128), 1.0))

    # Flip one KV byte -> SHA-256 tamper check MUST reject
    tampered = bytearray(payload)
    tampered[-10] ^= 0x01
    (d / "p000.catbin").write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="CATBIN SHA-256 mismatch"):
        cache.load_sample(
            "p000",
            expected_cut_layer=24,
            expected_run_fingerprint="fp_1214",
            expected_ids_sha256=sequence_ids_hash(ids),
        )

    # Finding #8: direct_writer MUST reject catbin02 samples under require_producer_verified=True
    (d / "p000.catbin").write_bytes(payload)
    spoof = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    spoof["binding_mode"] = "direct_writer"
    spoof["producer_verified"] = True
    (d / "manifest.json").write_text(json.dumps(spoof), encoding="utf-8")
    with pytest.raises(ValueError, match="non-safetensors"):
        BoundaryCache(d).validate_manifest(expected_cut_layer=24, require_producer_verified=True)

    # Finding #9: unexpected logits sidecar when producer recorded logits_sha256=None MUST fail,
    # and standalone logits-only dumps MUST record logits_files in producer.json
    d_nologits = tmp_path / "catbin02_nologits"
    d_nologits.mkdir()
    (d_nologits / "p000.catbin").write_bytes(payload)
    c_nl = BoundaryCache(d_nologits)
    c_nl.write_producer_metadata(cut_layer=24, producer="unit-dumper")
    (d_nologits / "p000.logits.f32").write_bytes(np.zeros(16, dtype=np.float32).tobytes())
    with pytest.raises(ValueError, match="Producer logits SHA-256 mismatch"):
        c_nl.index_catbin_dir(
            model_name="dsv41-1214",
            cut_layer=24,
            run_fingerprint="fp_nl",
            require_producer=True,
        )

    d_only_logits = tmp_path / "logits_only"
    d_only_logits.mkdir()
    (d_only_logits / "probe0.logits.f32").write_bytes(np.arange(16, dtype=np.float32).tobytes())
    prod_l = BoundaryCache(d_only_logits).write_producer_metadata(
        cut_layer=24,
        producer="unit-dumper",
        lora_overlay_provenance={"size": 123, "sha256": "deadbeef"},
    )
    assert "probe0" in prod_l["logits_files"]
    assert prod_l["logits_files"]["probe0"]["size"] == 64


def _make_tiny_exl3_dsv41_checkpoint(ckpt_dir, *, n_experts: int = 6, layers: int = 26, cut_layer: int = 24):
    """Create a tiny valid EXL3 DeepSeek-V4.1 checkpoint (~2 MB) on disk for CPU EP/tail tests."""
    import json
    from pathlib import Path

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hidden = 128
    heads = 2
    head_dim = 128
    rope_dim = 64
    q_lora = 128
    o_lora = 256
    o_groups = 2
    expert_width = 128
    idx_heads = 2
    idx_head_dim = 128
    vocab = 128
    hc = 4

    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "text_config": {
            "num_hidden_layers": layers,
            "hidden_size": hidden,
            "vocab_size": vocab,
            "num_attention_heads": heads,
            "head_dim": head_dim,
            "qk_rope_head_dim": rope_dim,
            "q_lora_rank": q_lora,
            "o_lora_rank": o_lora,
            "o_groups": o_groups,
            "sliding_window": 16,
            "n_routed_experts": n_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": expert_width,
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-6,
            "hc_mult": hc,
            "hc_sinkhorn_iters": 4,
            "hc_eps": 1e-6,
            "index_n_heads": idx_heads,
            "index_head_dim": idx_head_dim,
            "index_topk": 8,
            "index_source_layer_ids": [20, 24],
            "kv_source_layer_ids": [20],
            "compress_rope_theta": 160000.0,
            "rope_scaling": {
                "factor": 16.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "original_max_position_embeddings": 65536,
            },
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    g = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}

    def add_exl3(prefix: str, k_in: int, n_out: int, bits: int = 2) -> None:
        words = 16 * bits
        tensors[f"{prefix}.trellis"] = torch.randint(
            -32768, 32767, (k_in // 16, n_out // 16, words), dtype=torch.int16, generator=g
        )
        tensors[f"{prefix}.suh"] = (torch.randn(k_in, generator=g) * 0.08).to(torch.float16)
        tensors[f"{prefix}.svh"] = (torch.randn(n_out, generator=g) * 0.08).to(torch.float16)
        tensors[f"{prefix}.mul1"] = torch.tensor([1], dtype=torch.int8)

    def add_bf16_weight(prefix: str, k_in: int, n_out: int) -> None:
        add_exl3(prefix, k_in, n_out, bits=2)

    for li in range(cut_layer, layers):
        p = f"layers.{li}"
        tensors[f"{p}.hc_attn_fn"] = (torch.randn(hc * (hc + 2), hc * hidden, generator=g) * 0.02).to(torch.float32)
        tensors[f"{p}.hc_attn_scale"] = torch.ones(3, dtype=torch.float32) * 0.1
        tensors[f"{p}.hc_attn_base"] = torch.zeros(hc * (hc + 2), dtype=torch.float32)
        tensors[f"{p}.hc_ffn_fn"] = (torch.randn(hc * (hc + 2), hc * hidden, generator=g) * 0.02).to(torch.float32)
        tensors[f"{p}.hc_ffn_scale"] = torch.ones(3, dtype=torch.float32) * 0.1
        tensors[f"{p}.hc_ffn_base"] = torch.zeros(hc * (hc + 2), dtype=torch.float32)
        tensors[f"{p}.attn_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[f"{p}.ffn_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[f"{p}.attn.q_norm.weight"] = torch.ones(q_lora, dtype=torch.bfloat16)
        tensors[f"{p}.attn.kv_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors[f"{p}.attn.attn_sink"] = torch.zeros(heads, dtype=torch.float32)

        add_bf16_weight(f"{p}.attn.wq_a", hidden, q_lora)
        add_bf16_weight(f"{p}.attn.wq_b", q_lora, heads * head_dim)
        add_bf16_weight(f"{p}.attn.wkv", hidden, head_dim)
        for og in range(o_groups):
            add_bf16_weight(f"{p}.attn.wo_a.slice.{og}", (heads // o_groups) * head_dim, o_lora // o_groups)
        add_bf16_weight(f"{p}.attn.wo_b", o_lora, hidden)
        if li in (20, 24):
            add_bf16_weight(f"{p}.attn.indexer.wq_b", q_lora, idx_heads * idx_head_dim)
            tensors[f"{p}.attn.indexer.weights_proj.weight"] = (
                torch.randn(idx_heads, hidden, generator=g) * 0.05
            ).to(torch.float32)

        tensors[f"{p}.ffn.gate.weight"] = (torch.randn(n_experts, hidden, generator=g) * 0.15).to(torch.float16)
        tensors[f"{p}.ffn.gate.bias"] = torch.zeros(n_experts, dtype=torch.float32)
        add_bf16_weight(f"{p}.ffn.shared_experts.w1", hidden, expert_width)
        add_bf16_weight(f"{p}.ffn.shared_experts.w3", hidden, expert_width)
        add_bf16_weight(f"{p}.ffn.shared_experts.w2", expert_width, hidden)
        for eid in range(n_experts):
            bits = 2 if (eid % 2 == 0) else 3
            add_exl3(f"{p}.ffn.experts.{eid}.w1", hidden, expert_width, bits=bits)
            add_exl3(f"{p}.ffn.experts.{eid}.w3", hidden, expert_width, bits=bits)
            add_exl3(f"{p}.ffn.experts.{eid}.w2", expert_width, hidden, bits=bits)

    tensors["norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    add_bf16_weight("head", hidden, vocab)

    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(ckpt_dir / shard))
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard for k in tensors}}, indent=2),
        encoding="utf-8",
    )
    return ckpt_dir


def _ep_tail_parity_worker(rank: int, world_size: int, port: int, ckpt_str: str, out_dir_str: str, kv_format: str):
    import os
    from pathlib import Path
    import torch.distributed as dist
    from catpt.models.dsv41_tail import DeepSeekV41Tail

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        # M1 regression: explicit ep_rank/ep_size overrides disagreeing with ep_group MUST raise.
        with pytest.raises(ValueError, match="disagrees with ep_group"):
            DeepSeekV41Tail.from_checkpoint(
                ckpt_str,
                cut_layer=24,
                lora_r=4,
                lora_alpha=8.0,
                device="cpu",
                max_seq_len=64,
                kv_format=kv_format,
                ep_group=dist.group.WORLD,
                ep_rank=1 - rank,
            )
        torch.manual_seed(77)
        tail = DeepSeekV41Tail.from_checkpoint(
            ckpt_str,
            cut_layer=24,
            lora_r=4,
            lora_alpha=8.0,
            device="cpu",
            max_seq_len=64,
            fp8_wo_a=True,
            grad_checkpointing=True,
            expert_chunk_size=2,
            kv_format=kv_format,
            ep_group=dist.group.WORLD,
        )
        # Non-zero LoRA B so gradients flow non-trivially through both A and B.
        with torch.no_grad():
            for p in tail.trainable_parameters():
                p.normal_(std=0.05)
                dist.broadcast(p.data, src=0)
        assert tail.layers[0].experts.n_local_experts == 3
        assert tail.layers[0].experts.expert_start == rank * 3

        inputs = torch.load(Path(out_dir_str) / "inputs.pt", weights_only=True)
        out_dir = Path(out_dir_str)

        # Case 1: asymmetric T_0=7, T_1=11 forward + backward with grad_checkpointing=True
        key = f"r{rank}"
        logits = tail(inputs[f"h_{key}"], inputs[f"pre_{key}"], inputs[f"ckv_{key}"], inputs[f"ik_{key}"])
        loss = (logits.float() * inputs[f"w_{key}"]).sum()
        loss.backward()
        grads = {
            name: p.grad.detach().clone()
            for name, p in tail.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        torch.save({"logits": logits.detach().cpu(), "grads": grads}, out_dir / f"case1_r{rank}.pt")

        # Case 2: T==0 idle peer participation (Rank 0 runs T=9, Rank 1 calls forward_ep_empty)
        for p in tail.trainable_parameters():
            p.grad = None
        if rank == 0:
            logits2 = tail(inputs["h_idle"], inputs["pre_idle"], inputs["ckv_idle"], inputs["ik_idle"])
            (logits2.float() * inputs["w_idle"]).sum().backward()
            grads2 = {
                name: p.grad.detach().clone()
                for name, p in tail.named_parameters()
                if p.requires_grad and p.grad is not None
            }
            torch.save({"logits": logits2.detach().cpu(), "grads": grads2}, out_dir / "case2_r0.pt")
        else:
            dummy = tail.forward_ep_empty("cpu")
            assert dummy.shape[0] == 0
            (dummy.sum() * 0.0).backward()
            non_none = [name for name, p in tail.named_parameters() if p.requires_grad and p.grad is not None]
            torch.save({"non_none": non_none}, out_dir / "case2_r1.pt")

        # Case 3: N_recv==0 on Rank 1 while any_remote==True (all tokens on both ranks route to experts 0, 1)
        for p in tail.trainable_parameters():
            p.grad = None
        with torch.no_grad():
            for ly in tail.layers:
                ly.gate_b.copy_(torch.tensor([20.0, 20.0, -20.0, -20.0, -20.0, -20.0], dtype=torch.float32))
        logits3 = tail(inputs[f"h_{key}"], inputs[f"pre_{key}"], inputs[f"ckv_{key}"], inputs[f"ik_{key}"])
        (logits3.float() * inputs[f"w_{key}"]).sum().backward()
        grads3 = {
            name: p.grad.detach().clone()
            for name, p in tail.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        torch.save({"logits": logits3.detach().cpu(), "grads": grads3}, out_dir / f"case3_r{rank}.pt")

        # Case 4: any_remote==False (Rank 0 routes only to local experts 0, 1; Rank 1 has T=0)
        for p in tail.trainable_parameters():
            p.grad = None
        if rank == 0:
            logits4 = tail(inputs["h_idle"], inputs["pre_idle"], inputs["ckv_idle"], inputs["ik_idle"])
            (logits4.float() * inputs["w_idle"]).sum().backward()
            grads4 = {
                name: p.grad.detach().clone()
                for name, p in tail.named_parameters()
                if p.requires_grad and p.grad is not None
            }
            torch.save({"logits": logits4.detach().cpu(), "grads": grads4}, out_dir / "case4_r0.pt")
        else:
            dummy4 = tail.forward_ep_empty("cpu")
            (dummy4.sum() * 0.0).backward()
            torch.save({"ok": True}, out_dir / "case4_r1.pt")

        # Save initialized LoRA weights from rank 0 so parent builds exact single-rank reference
        if rank == 0:
            tail.save_lora_peft(out_dir / "ref_init_lora")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("kv_format", ["fp8_bf16", "fp4"])
def test_dsv41_tail_ep_matches_single_rank_forward_and_backward(tmp_path, kv_format):
    """Verify All-to-All EP=2 matches single-rank ep_size=1 in forward logits & LoRA gradients."""
    import socket
    import torch.multiprocessing as mp
    from catpt.models.dsv41_tail import DeepSeekV41Tail

    ckpt_dir = _make_tiny_exl3_dsv41_checkpoint(tmp_path / f"ckpt_{kv_format}")
    out_dir = tmp_path / f"ep_out_{kv_format}"
    out_dir.mkdir()

    g = torch.Generator().manual_seed(2026)

    def mk_inputs(t: int):
        h = torch.randn(t, 4, 128, generator=g).to(torch.bfloat16)
        pre = torch.softmax(torch.randn(t, 4, generator=g), dim=-1).to(torch.float32)
        ckv = torch.randn(t, 128, generator=g).to(torch.bfloat16)
        ik = torch.randn(t, 128, generator=g).to(torch.bfloat16)
        w = torch.randn(t, 128, generator=g).to(torch.float32) * 0.05
        return h, pre, ckv, ik, w

    h0, pre0, ckv0, ik0, w0 = mk_inputs(7)
    h1, pre1, ckv1, ik1, w1 = mk_inputs(11)
    hi, prei, ckvi, iki, wi = mk_inputs(9)
    torch.save(
        {
            "h_r0": h0, "pre_r0": pre0, "ckv_r0": ckv0, "ik_r0": ik0, "w_r0": w0,
            "h_r1": h1, "pre_r1": pre1, "ckv_r1": ckv1, "ik_r1": ik1, "w_r1": w1,
            "h_idle": hi, "pre_idle": prei, "ckv_idle": ckvi, "ik_idle": iki, "w_idle": wi,
        },
        out_dir / "inputs.pt",
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    mp.spawn(
        _ep_tail_parity_worker,
        args=(2, port, str(ckpt_dir), str(out_dir), kv_format),
        nprocs=2,
        join=True,
    )

    # Single-rank ep_size=1 reference with exact same LoRA weights
    ref = DeepSeekV41Tail.from_checkpoint(
        ckpt_dir,
        cut_layer=24,
        lora_r=4,
        lora_alpha=8.0,
        device="cpu",
        max_seq_len=64,
        fp8_wo_a=True,
        grad_checkpointing=True,
        expert_chunk_size=2,
        kv_format=kv_format,
    )
    ref.load_lora_peft(out_dir / "ref_init_lora")

    # Verify Case 1: asymmetric T_0=7, T_1=11 forward + combined LoRA gradients
    c1_r0 = torch.load(out_dir / "case1_r0.pt", weights_only=True)
    c1_r1 = torch.load(out_dir / "case1_r1.pt", weights_only=True)
    ref_l0 = ref(h0, pre0, ckv0, ik0)
    (ref_l0.float() * w0).sum().backward()
    ref_l1 = ref(h1, pre1, ckv1, ik1)
    (ref_l1.float() * w1).sum().backward()
    assert torch.allclose(c1_r0["logits"].float(), ref_l0.detach().float(), atol=2e-3, rtol=2e-3)
    assert torch.allclose(c1_r1["logits"].float(), ref_l1.detach().float(), atol=2e-3, rtol=2e-3)
    for name, p in ref.named_parameters():
        if p.requires_grad:
            ep_grad = c1_r0["grads"][name].float() + c1_r1["grads"][name].float()
            assert torch.allclose(ep_grad, p.grad.float(), atol=5e-3, rtol=5e-3), f"Case 1 grad mismatch on {name}"

    # Verify Case 2: T==0 idle peer participation
    for p in ref.trainable_parameters():
        p.grad = None
    c2_r0 = torch.load(out_dir / "case2_r0.pt", weights_only=True)
    c2_r1 = torch.load(out_dir / "case2_r1.pt", weights_only=True)
    assert c2_r1["non_none"] == []
    ref_li = ref(hi, prei, ckvi, iki)
    (ref_li.float() * wi).sum().backward()
    assert torch.allclose(c2_r0["logits"].float(), ref_li.detach().float(), atol=2e-3, rtol=2e-3)
    for name, p in ref.named_parameters():
        if p.requires_grad:
            assert torch.allclose(c2_r0["grads"][name].float(), p.grad.float(), atol=5e-3, rtol=5e-3), (
                f"Case 2 grad mismatch on {name}"
            )

    # Verify Case 3: N_recv==0 on Rank 1 while any_remote==True
    for p in ref.trainable_parameters():
        p.grad = None
    with torch.no_grad():
        for ly in ref.layers:
            ly.gate_b.copy_(torch.tensor([20.0, 20.0, -20.0, -20.0, -20.0, -20.0], dtype=torch.float32))
    c3_r0 = torch.load(out_dir / "case3_r0.pt", weights_only=True)
    c3_r1 = torch.load(out_dir / "case3_r1.pt", weights_only=True)
    ref3_l0 = ref(h0, pre0, ckv0, ik0)
    (ref3_l0.float() * w0).sum().backward()
    ref3_l1 = ref(h1, pre1, ckv1, ik1)
    (ref3_l1.float() * w1).sum().backward()
    assert torch.allclose(c3_r0["logits"].float(), ref3_l0.detach().float(), atol=2e-3, rtol=2e-3)
    assert torch.allclose(c3_r1["logits"].float(), ref3_l1.detach().float(), atol=2e-3, rtol=2e-3)
    for name, p in ref.named_parameters():
        if p.requires_grad:
            ep_grad = c3_r0["grads"][name].float() + c3_r1["grads"][name].float()
            assert torch.allclose(ep_grad, p.grad.float(), atol=5e-3, rtol=5e-3), f"Case 3 grad mismatch on {name}"

    # Verify Case 4: any_remote==False with T==0 idle peer
    for p in ref.trainable_parameters():
        p.grad = None
    c4_r0 = torch.load(out_dir / "case4_r0.pt", weights_only=True)
    ref4_li = ref(hi, prei, ckvi, iki)
    (ref4_li.float() * wi).sum().backward()
    assert torch.allclose(c4_r0["logits"].float(), ref4_li.detach().float(), atol=2e-3, rtol=2e-3)
    for name, p in ref.named_parameters():
        if p.requires_grad:
            assert torch.allclose(c4_r0["grads"][name].float(), p.grad.float(), atol=5e-3, rtol=5e-3), (
                f"Case 4 grad mismatch on {name}"
            )


def test_peft_adapter_validation_digest_and_legacy_conversion(tmp_path):
    """Comprehensive tests for PEFT-only catpt 0.2.0 adapter contract & legacy converter."""
    import json
    from safetensors.torch import save_file
    from catpt.adapter import (
        compute_adapter_provenance,
        convert_legacy_to_peft,
        inspect_peft_adapter,
        load_peft_adapter,
        save_peft_adapter,
    )

    torch.manual_seed(7)
    tensors = {
        "layers.24.attn.wq_a.lora_A": torch.randn(8, 16, dtype=torch.bfloat16),
        "layers.24.attn.wq_a.lora_B": torch.randn(12, 8, dtype=torch.bfloat16),
        "layers.25.attn.wo_b.lora_A": torch.randn(8, 24, dtype=torch.bfloat16),
        "layers.25.attn.wo_b.lora_B": torch.randn(16, 8, dtype=torch.bfloat16),
    }

    # 1. Save PEFT directory & verify exact byte-for-byte reload without catpt_config.json
    peft_dir = tmp_path / "peft_subset"
    info = save_peft_adapter(
        peft_dir,
        tensors,
        lora_r=8,
        lora_alpha=12.5,
        cut_layer=24,
        base_model_name_or_path="Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8",
        catpt_metadata={"step": 80, "parallel_mode": "ep_dp"},
    )
    assert info.r == 8
    assert info.lora_alpha == pytest.approx(12.5)
    assert info.scale == pytest.approx(12.5 / 8.0)
    assert info.pair_count == 2
    assert info.target_projections == ("wq_a", "wo_b")
    assert (peft_dir / "catpt_config.json").is_file()

    # Removing optional catpt_config.json must still inspect and load cleanly
    (peft_dir / "catpt_config.json").unlink()
    info_no_sidecar, loaded = load_peft_adapter(peft_dir)
    assert info_no_sidecar.catpt_config_path is None
    assert info_no_sidecar.adapter_digest == info.adapter_digest
    for k, orig in tensors.items():
        assert torch.equal(loaded[k].view(torch.uint16), orig.view(torch.uint16))

    # 2. Config-only tamper MUST change adapter_digest even with byte-identical weights
    prov_before = compute_adapter_provenance(peft_dir)
    cfg_path = peft_dir / "adapter_config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["lora_alpha"] = 24
    cfg_path.write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")
    prov_after = compute_adapter_provenance(peft_dir)
    assert prov_after["weights_sha256"] == prov_before["weights_sha256"]
    assert prov_after["config_sha256"] != prov_before["config_sha256"]
    assert prov_after["adapter_digest"] != prov_before["adapter_digest"]

    # 3. Unsupported active PEFT features MUST be rejected cleanly
    for bad_patch, match in (
        ({"use_dora": True}, "use_dora"),
        ({"use_rslora": True}, "use_rslora"),
        ({"bias": "all"}, "bias"),
        ({"fan_in_fan_out": True}, "fan_in_fan_out"),
        ({"rank_pattern": {"wq_a": 4}}, "rank_pattern"),
        ({"alpha_pattern": {"wq_a": 8}}, "alpha_pattern"),
        ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
        ({"alora_invocation_tokens": [1, 2]}, "alora_invocation_tokens"),
        ({"layer_replication": [[0, 40]]}, "layer_replication"),
        ({"peft_type": "IA3"}, "peft_type"),
        ({"target_modules": ["wq_a"]}, "target_modules"),
        ({"target_modules": ["layers.024.attn.wq_a"]}, "target_modules"),
        ({"r": 257}, "rank"),
        ({"lora_alpha": -4}, "lora_alpha"),
        ({"lora_dropout": 1.0}, "lora_dropout"),
    ):
        bad_dir = tmp_path / f"bad_{next(iter(bad_patch))}_{abs(hash(str(bad_patch))) % 10000}"
        bad_dir.mkdir()
        (bad_dir / "adapter_model.safetensors").write_bytes((peft_dir / "adapter_model.safetensors").read_bytes())
        cfg_bad = dict(raw_cfg)
        cfg_bad.update(bad_patch)
        (bad_dir / "adapter_config.json").write_text(json.dumps(cfg_bad), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            inspect_peft_adapter(bad_dir)

    # 3b. Trailing unclaimed bytes in safetensors MUST be rejected
    trailing_dir = tmp_path / "trailing_bytes"
    trailing_dir.mkdir()
    (trailing_dir / "adapter_config.json").write_bytes((peft_dir / "adapter_config.json").read_bytes())
    (trailing_dir / "adapter_model.safetensors").write_bytes(
        (peft_dir / "adapter_model.safetensors").read_bytes() + b"\x00\x00\x00\x00"
    )
    with pytest.raises(ValueError, match="trailing unclaimed"):
        inspect_peft_adapter(trailing_dir)

    # 4. Legacy single-file is rejected by inspect_peft_adapter, and converted byte-identically by convert_legacy_to_peft
    legacy_parent = tmp_path / "legacy_box"
    legacy_parent.mkdir()
    legacy_path = legacy_parent / "legacy_v1.safetensors"
    sibling_note = legacy_parent / "keep_me.txt"
    sibling_note.write_text("important sibling\n", encoding="utf-8")
    save_file(
        tensors,
        str(legacy_path),
        metadata={
            "format": "catpt-dsv41-lora-v1",
            "cut_layer": "24",
            "lora_r": "8",
            "lora_alpha": "16.0",
            "lora_scale": "2.0",
            "step": "80",
        },
    )
    with pytest.raises(ValueError, match="PEFT adapter directory"):
        inspect_peft_adapter(legacy_path)

    # C1 regressions: converter MUST refuse parent directory containing source, symlink destinations,
    # and unrelated existing files (even with overwrite=True), leaving all original files intact.
    with pytest.raises(ValueError, match="contain the legacy source"):
        convert_legacy_to_peft(legacy_path, legacy_parent, overwrite=True)
    assert legacy_path.is_file() and sibling_note.is_file()

    sym_dst = tmp_path / "sym_out"
    sym_dst.symlink_to(tmp_path / "sym_target")
    with pytest.raises(ValueError, match="symlink"):
        convert_legacy_to_peft(legacy_path, sym_dst, overwrite=True)

    unrelated_dir = tmp_path / "has_unrelated"
    unrelated_dir.mkdir()
    (unrelated_dir / "unrelated.txt").write_text("do not delete\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        save_peft_adapter(unrelated_dir, tensors, lora_r=8, lora_alpha=16)
    with pytest.raises(ValueError, match="unrecognized"):
        save_peft_adapter(unrelated_dir, tensors, lora_r=8, lora_alpha=16, overwrite=True)
    assert (unrelated_dir / "unrelated.txt").is_file()

    conv_dir = tmp_path / "converted_peft"
    conv_info = convert_legacy_to_peft(
        legacy_path,
        conv_dir,
        base_model_name_or_path="Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw",
    )
    assert conv_info.r == 8
    assert conv_info.lora_alpha == 16 and isinstance(conv_info.lora_alpha, int)
    assert conv_info.scale == pytest.approx(2.0)
    assert conv_info.catpt_config is not None
    assert conv_info.catpt_config["converted_from_format"] == "catpt-dsv41-lora-v1"
    assert conv_info.catpt_config["step"] == 80
    _, conv_loaded = load_peft_adapter(conv_dir)
    for k, orig in tensors.items():
        assert torch.equal(conv_loaded[k].view(torch.uint16), orig.view(torch.uint16))

    # Overwriting a positively-identified PEFT dir fails without overwrite=True and succeeds with overwrite=True
    with pytest.raises(FileExistsError):
        convert_legacy_to_peft(legacy_path, conv_dir)
    conv_info2 = convert_legacy_to_peft(legacy_path, conv_dir, overwrite=True)
    assert conv_info2.adapter_digest == conv_info.adapter_digest

    # 5. Conflicting legacy metadata is rejected by convert_legacy_to_peft
    bad_legacy = tmp_path / "bad_legacy.safetensors"
    save_file(
        tensors,
        str(bad_legacy),
        metadata={"format": "catpt-dsv41-lora-v1", "lora_r": "8", "lora_alpha": "16.0", "lora_scale": "3.0"},
    )
    with pytest.raises(ValueError, match="Conflicting legacy metadata"):
        convert_legacy_to_peft(bad_legacy, tmp_path / "should_fail")


def test_producer_bound_cache_ignores_unrecorded_logits_and_checks_magic(tmp_path: Path) -> None:
    """M3 regression: producer-bound samples without logits_file never consume adjacent .logits.f32,
    and manifest format label must match actual CATBIN magic bytes.
    """
    import json
    from catpt.cache import CATBIN02_MAGIC, CATBIN_HEADER_FMT, BoundaryCache

    d = tmp_path / "catbin02_bound"
    d.mkdir()
    t, hc, hidden, head_dim, idx_dim = 4, 4, 16, 128, 32
    ids = np.arange(1, t + 1, dtype="<i4")
    h = np.zeros((t, hc, hidden), dtype=np.uint16)
    pre = np.ones((t, hc), dtype="<f4")
    comp_v = np.zeros((t, 64 + 128), dtype=np.uint8)
    comp_s = np.full((t, 8), 127, dtype=np.uint8)
    idx_k = np.zeros((t, idx_dim + 4), dtype=np.uint8)
    hdr = struct.pack(CATBIN_HEADER_FMT, CATBIN02_MAGIC, 24, t, hc, hidden, head_dim, idx_dim)
    (d / "s0.catbin").write_bytes(
        hdr + ids.tobytes() + h.tobytes() + pre.tobytes() + comp_v.tobytes() + comp_s.tobytes() + idx_k.tobytes()
    )

    cache = BoundaryCache(d)
    cache.write_producer_metadata(cut_layer=24, producer="unit-test")
    cache.index_catbin_dir(model_name="dsv41-test", cut_layer=24, run_fingerprint="fp_m3", require_producer=True)

    # Drop an unrecorded rogue .logits.f32 file after indexing
    (d / "s0.logits.f32").write_bytes(np.zeros((32,), dtype=np.float32).tobytes())
    loaded = cache.load_sample("s0", expected_cut_layer=24, expected_run_fingerprint="fp_m3")
    assert "ref_logits" not in loaded

    # Mislabeling catbin02 as catbin01 in manifest MUST fail magic check
    mf_path = d / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["samples"][0]["format"] = "catbin01"
    mf_path.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    cache2 = BoundaryCache(d)
    with pytest.raises(ValueError, match="CATBIN magic mismatch"):
        cache2.load_sample("s0", expected_cut_layer=24, expected_run_fingerprint="fp_m3")


def test_peft_shared_config_fixtures_and_nonfinite_rejection(tmp_path) -> None:
    """Python PEFT validator must match shared Zig fixtures (including lora_dropout: null) and reject non-finite tensors on save & load."""
    import json
    from pathlib import Path
    from safetensors.torch import save_file
    from catpt.adapter import load_peft_adapter, save_peft_adapter, validate_peft_config

    fixtures_path = Path(__file__).resolve().parent / "peft_config_fixtures.json"
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    for case in fixtures["valid"]:
        norm = validate_peft_config(case["config"], allow_non_serving=False)
        assert norm["r"] == case["expect_r"], case["name"]
        assert norm["scale"] == pytest.approx(case["expect_scale"]), case["name"]
        assert len(norm["target_modules"]) == case["expect_count"], case["name"]
    for case in fixtures["invalid"]:
        with pytest.raises(ValueError, match=".*"):
            validate_peft_config(case["config"], allow_non_serving=False)

    # Non-finite tensors (NaN, Inf, and FP32 value overflowing to Inf on BF16 cast) MUST be rejected on save
    good_a = torch.randn(4, 8, dtype=torch.bfloat16) * 0.1
    good_b = torch.randn(8, 4, dtype=torch.bfloat16) * 0.1
    for label, bad_b in (
        ("nan", torch.tensor([[float("nan")] * 4] * 8, dtype=torch.bfloat16)),
        ("inf", torch.tensor([[float("inf")] * 4] * 8, dtype=torch.bfloat16)),
        ("bf16_overflow", torch.full((8, 4), 1e100, dtype=torch.float64)),
    ):
        out_bad = tmp_path / f"bad_save_{label}"
        with pytest.raises(ValueError, match="Non-finite"):
            save_peft_adapter(
                out_bad,
                {
                    "layers.24.attn.wq_a.lora_A": good_a,
                    "layers.24.attn.wq_a.lora_B": bad_b,
                },
                lora_r=4,
                lora_alpha=8,
                cut_layer=24,
            )
        assert not out_bad.exists()

    # Crafted PEFT directory containing NaN in adapter_model.safetensors MUST be rejected on load
    bad_load_dir = tmp_path / "bad_load_nan"
    save_peft_adapter(
        bad_load_dir,
        {
            "layers.24.attn.wq_a.lora_A": good_a,
            "layers.24.attn.wq_a.lora_B": good_b,
        },
        lora_r=4,
        lora_alpha=8,
        cut_layer=24,
    )
    nan_b = good_b.clone()
    nan_b[0, 0] = float("nan")
    save_file(
        {
            "base_model.model.layers.24.attn.wq_a.lora_A.weight": good_a,
            "base_model.model.layers.24.attn.wq_a.lora_B.weight": nan_b,
        },
        str(bad_load_dir / "adapter_model.safetensors"),
        metadata={"format": "pt"},
    )
    with pytest.raises(ValueError, match="Non-finite"):
        load_peft_adapter(bad_load_dir)


def test_peft_real_hf_peft_64_pair_interoperability(tmp_path: Path) -> None:
    """Exercise real Hugging Face PeftModel on a tiny 40-layer DeepSeek-compatible tree: load all 64 pairs, verify effect, save/reload."""
    import copy
    import torch.nn as nn

    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from catpt.adapter import inspect_peft_adapter, save_peft_adapter

    class TinyAttn(nn.Module):
        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.wq_a = nn.Linear(d, d, bias=False)
            self.wq_b = nn.Linear(d, d, bias=False)
            self.wkv = nn.Linear(d, d, bias=False)
            self.wo_b = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.wo_b(self.wq_b(self.wq_a(x)) + self.wkv(x))

    class TinyLayer(nn.Module):
        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.attn = TinyAttn(d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.attn(x)

    class TinyDSV41Config(transformers.PretrainedConfig):
        model_type = "tiny_dsv41_peft_test"

    class TinyDSV41Model(transformers.PreTrainedModel):
        config_class = TinyDSV41Config

        def __init__(self, config: TinyDSV41Config) -> None:
            super().__init__(config)
            self.layers = nn.ModuleList([TinyLayer(8) for _ in range(40)])

        def prepare_inputs_for_generation(self, *args, **kwargs):
            return kwargs

        def forward(self, inputs_embeds: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
            assert inputs_embeds is not None
            x = inputs_embeds
            for ly in self.layers[24:]:
                x = ly(x)
            return x

    torch.manual_seed(17)
    base = TinyDSV41Model(TinyDSV41Config()).to(torch.bfloat16).eval()
    base_reload = copy.deepcopy(base)

    tensors: dict[str, torch.Tensor] = {}
    for layer_idx in range(24, 40):
        for proj in ("wq_a", "wq_b", "wkv", "wo_b"):
            tensors[f"layers.{layer_idx}.attn.{proj}.lora_A"] = torch.randn(4, 8, dtype=torch.bfloat16) * 0.1
            tensors[f"layers.{layer_idx}.attn.{proj}.lora_B"] = torch.randn(8, 4, dtype=torch.bfloat16) * 0.1

    exported = tmp_path / "exported_64"
    info = save_peft_adapter(exported, tensors, lora_r=4, lora_alpha=8, cut_layer=24)
    assert info.pair_count == 64

    x = torch.randn(3, 8, dtype=torch.bfloat16)
    with torch.no_grad():
        y_base = base(inputs_embeds=x)

    pm = peft.PeftModel.from_pretrained(base, str(exported), is_trainable=False, autocast_adapter_dtype=False)
    pm_params = dict(pm.named_parameters())
    loaded_a = [k for k in pm_params if ".lora_A." in k]
    loaded_b = [k for k in pm_params if ".lora_B." in k]
    assert len(loaded_a) == 64 and len(loaded_b) == 64
    for layer_idx in range(24, 40):
        for proj in ("wq_a", "wq_b", "wkv", "wo_b"):
            ka = f"base_model.model.layers.{layer_idx}.attn.{proj}.lora_A.default.weight"
            kb = f"base_model.model.layers.{layer_idx}.attn.{proj}.lora_B.default.weight"
            assert torch.equal(pm_params[ka].view(torch.uint16), tensors[f"layers.{layer_idx}.attn.{proj}.lora_A"].view(torch.uint16))
            assert torch.equal(pm_params[kb].view(torch.uint16), tensors[f"layers.{layer_idx}.attn.{proj}.lora_B"].view(torch.uint16))

    with torch.no_grad():
        y_adapted = pm(inputs_embeds=x)
        with pm.disable_adapter():
            y_disabled = pm(inputs_embeds=x)
    assert (y_adapted.float() - y_base.float()).abs().max().item() > 1e-2
    assert torch.equal(y_disabled, y_base)

    resaved = tmp_path / "hf_resaved_64"
    pm.save_pretrained(str(resaved))
    pm_reloaded = peft.PeftModel.from_pretrained(
        base_reload, str(resaved), is_trainable=False, autocast_adapter_dtype=False
    )
    with torch.no_grad():
        y_reloaded = pm_reloaded(inputs_embeds=x)
    assert torch.equal(y_reloaded, y_adapted)

    # HF-resaved directory remains cleanly inspectable by catpt's strict validator
    reinspected = inspect_peft_adapter(resaved)
    assert reinspected.pair_count == 64
    assert reinspected.r == 4
    assert reinspected.scale == pytest.approx(2.0)


def test_adapter_delta_parity_long_inputs_cached_decode_and_fault_detection(tmp_path: Path) -> None:
    """Centered adapter-on minus adapter-off delta parity passes on long/cached sequences and detects disabled adapter or omitted projection."""
    from catpt.models.dsv41_tail import DeepSeekV41Tail
    from catpt.parity import verify_adapter_delta_parity, verify_logit_parity

    g = torch.Generator().manual_seed(99)
    # 1. Long-input [B=2, T=128, V=256] matching deltas with realistic BF16 jitter + global shift invariance
    ref_base = torch.randn(2, 128, 256, generator=g) * 6.0
    delta_true = torch.randn(2, 128, 256, generator=g) * 0.15
    ref_adapted = ref_base + delta_true
    # Add constant per-position logit shift (softmax-invariant) and small runtime noise
    shift = torch.randn(2, 128, 1, generator=g) * 3.0
    test_base = ref_base + shift + torch.randn(2, 128, 256, generator=g) * 0.003
    test_adapted = ref_adapted + shift + torch.randn(2, 128, 256, generator=g) * 0.003
    target_ids = torch.randint(0, 256, (256,), generator=g)

    rep_long = verify_adapter_delta_parity(ref_base, ref_adapted, test_base, test_adapted, target_ids=target_ids)
    assert rep_long.n_rows == 256
    assert rep_long.adapter_effect_detected is True
    assert rep_long.delta_cosine_mean > 0.99
    assert rep_long.delta_rel_l2 < 0.05
    assert rep_long.max_abs_logprob_diff < 0.02
    assert rep_long.passed is True

    # 2. Disabled adapter on test side MUST fail delta parity even when full-logit parity looks high!
    full_disabled = verify_logit_parity(
        ref_adapted.reshape(-1, 256),
        (ref_base + torch.randn(2, 128, 256, generator=g) * 0.003).reshape(-1, 256),
        min_top1_agreement=0.80,
        max_mean_kl=0.10,
        max_rel_l2=0.12,
    )
    assert full_disabled.cosine_sim_mean > 0.99  # full logits dominated by base model!
    rep_disabled = verify_adapter_delta_parity(ref_base, ref_adapted, test_base, test_base)
    assert rep_disabled.adapter_effect_detected is False
    assert rep_disabled.passed is False

    # 3. Real DeepSeekV41Tail probe (prefill + simulated cached decode steps): omitting wo_b on one side is clearly detected
    ckpt_dir = _make_tiny_exl3_dsv41_checkpoint(tmp_path / "ckpt_delta")
    tail = DeepSeekV41Tail.from_checkpoint(
        ckpt_dir,
        cut_layer=24,
        lora_r=4,
        lora_alpha=8.0,
        device="cpu",
        max_seq_len=128,
        fp8_wo_a=True,
        grad_checkpointing=False,
        expert_chunk_size=2,
        kv_format="fp8_bf16",
    )
    tail.eval()
    with torch.no_grad():
        for p in tail.trainable_parameters():
            p.normal_(0.0, 0.08, generator=g)

    # Build a longer sequence (T=64) and evaluate both full sequence & incremental cached-decode positions
    t_len = 64
    h = torch.randn(t_len, 4, 128, generator=g).to(torch.bfloat16)
    pre = torch.softmax(torch.randn(t_len, 4, generator=g), dim=-1).to(torch.float32)
    ckv = torch.randn(t_len, 128, generator=g).to(torch.bfloat16)
    ik = torch.randn(t_len, 128, generator=g).to(torch.bfloat16)

    with torch.no_grad():
        with tail.disable_adapter():
            lg_base_full = tail(h, pre, ckv, ik, all_logits=True)
        lg_adap_full = tail(h, pre, ckv, ik, all_logits=True)

        # Simulate incremental decode step-by-step on last 8 positions using exact prefix KV/inputs
        dec_base_rows, dec_adap_rows = [], []
        for pos in range(t_len - 8, t_len):
            with tail.disable_adapter():
                dec_base_rows.append(tail(h[: pos + 1], pre[: pos + 1], ckv[: pos + 1], ik[: pos + 1], all_logits=False))
            dec_adap_rows.append(tail(h[: pos + 1], pre[: pos + 1], ckv[: pos + 1], ik[: pos + 1], all_logits=False))
        lg_base_dec = torch.cat(dec_base_rows, dim=0)
        lg_adap_dec = torch.cat(dec_adap_rows, dim=0)

    rep_dec = verify_adapter_delta_parity(
        lg_base_full[t_len - 8 :],
        lg_adap_full[t_len - 8 :],
        lg_base_dec,
        lg_adap_dec,
    )
    assert rep_dec.adapter_effect_detected is True
    assert rep_dec.delta_cosine_mean > 0.999
    assert rep_dec.passed is True

    # Now omit wo_b LoRA on the test side (zero its lora_B) and verify delta parity detects the missing projection!
    saved_wo_b = {
        name: p.detach().clone()
        for name, p in tail.named_parameters()
        if "wo_b.lora_B" in name
    }
    assert saved_wo_b, "Expected wo_b.lora_B parameters"
    with torch.no_grad():
        for name, p in tail.named_parameters():
            if "wo_b.lora_B" in name:
                p.zero_()
        lg_omit_wo_b = tail(h, pre, ckv, ik, all_logits=True)
        for name, p in tail.named_parameters():
            if name in saved_wo_b:
                p.copy_(saved_wo_b[name])

    rep_omit = verify_adapter_delta_parity(lg_base_full, lg_adap_full, lg_base_full, lg_omit_wo_b)
    assert rep_omit.adapter_effect_detected is True
    assert rep_omit.passed is False
    assert rep_omit.delta_rel_l2 > 0.25 or rep_omit.delta_cosine_mean < 0.95

    # 4. High-magnitude large-vocab logits (like real EXL3 DeepSeek-V4.1 with max_logit~50, V=8192):
    #    1.5% scale jitter causes large log_softmax shift on 1e-20 dead tail tokens, yet
    #    strict MAX over salient active tokens (p >= 1e-3) stays tiny -> passes; shifting ANY
    #    salient token (even in a 100-active-token flat distribution!) MUST fail immediately!
    big_base = torch.randn(4, 8192, generator=g) * 2.0
    big_base[:, 0] = 48.0
    big_base[:, 1] = 46.5
    big_delta = torch.randn(4, 8192, generator=g) * 1.2
    big_delta[:, 0] = -12.0
    big_delta[:, 1] = -10.5
    big_adap = big_base + big_delta
    big_test_base = big_base * 0.985 + torch.randn(4, 8192, generator=g) * 0.01
    big_test_adap = big_adap * 0.985 + torch.randn(4, 8192, generator=g) * 0.01
    rep_big_ok = verify_adapter_delta_parity(big_base, big_adap, big_test_base, big_test_adap)
    assert rep_big_ok.max_abs_logprob_diff > 0.15  # dead tail has large raw logprob shift
    assert rep_big_ok.salient_max_abs_logprob_diff is not None
    assert rep_big_ok.salient_max_abs_logprob_diff < 0.05
    assert rep_big_ok.passed is True

    # Perturb top-1 vs top-2 adapted delta on test side -> MUST fail salient-max gate!
    big_test_bad = big_test_adap.clone()
    big_test_bad[:, 1] += 0.4
    rep_big_bad = verify_adapter_delta_parity(big_base, big_adap, big_test_base, big_test_bad)
    assert rep_big_bad.salient_max_abs_logprob_diff is not None
    assert rep_big_bad.salient_max_abs_logprob_diff > 0.05
    assert rep_big_bad.passed is False

    # 100-active-token counterexample (a weighted mean would miss +1.0 on 1 of 100 active tokens;
    # strict salient-max MUST reject it immediately!)
    flat_base = torch.full((2, 8192), -30.0)
    flat_base[:, :100] = 0.0
    flat_adap = flat_base + torch.randn(2, 8192, generator=g) * 0.25
    flat_adap[:, :100] = 0.0
    flat_test_bad = flat_adap.clone()
    flat_test_bad[:, 0] += 1.0  # flips top-1 among 100 active tokens (~1% -> ~2.7%)
    rep_flat_bad = verify_adapter_delta_parity(flat_base, flat_adap, flat_base, flat_test_bad)
    assert rep_flat_bad.salient_max_abs_logprob_diff is not None
    assert rep_flat_bad.salient_max_abs_logprob_diff > 0.9
    assert rep_flat_bad.passed is False

    # Backward-compatible construction of DeltaParityReport without the new defaulted field
    from catpt.parity import DeltaParityReport

    legacy_dict = {k: v for k, v in rep_big_ok.to_dict().items() if k != "salient_max_abs_logprob_diff"}
    restored = DeltaParityReport(**legacy_dict)
    assert restored.passed is True and restored.salient_max_abs_logprob_diff is None


def test_dsv41_tail_cut_layer_20_single_and_peft_roundtrip(tmp_path: Path) -> None:
    """DeepSeekV41Tail supports cut_layer=20 (last ratio-1 kv_source) with PEFT export & ratio-2 rejection."""
    import json
    from catpt.adapter import inspect_peft_adapter
    from catpt.models.dsv41_tail import DeepSeekV41Config, DeepSeekV41Tail

    ckpt_dir = _make_tiny_exl3_dsv41_checkpoint(tmp_path / "ckpt_l20", n_experts=6, layers=26, cut_layer=20)
    # Add compress_ratios matching DeepSeek-V4.1 topology (0..19 ratio 2/0, 20..25 ratio 1)
    cfg_path = ckpt_dir / "config.json"
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_raw["text_config"]["compress_ratios"] = [0, 0] + [2] * 18 + [1] * 6
    cfg_path.write_text(json.dumps(cfg_raw), encoding="utf-8")

    tail = DeepSeekV41Tail.from_checkpoint(
        ckpt_dir,
        cut_layer=20,
        lora_r=4,
        lora_alpha=8.0,
        device="cpu",
        max_seq_len=64,
        fp8_wo_a=True,
        grad_checkpointing=True,
        expert_chunk_size=2,
        kv_format="fp8_bf16",
    )
    assert tail.cut_layer == 20
    assert [ly.layer_idx for ly in tail.layers] == [20, 21, 22, 23, 24, 25]
    assert tail.layers[0].is_index_source is True
    assert tail.layers[1].is_index_source is False
    assert tail.layers[4].is_index_source is True

    g = torch.Generator().manual_seed(2020)
    with torch.no_grad():
        for p in tail.trainable_parameters():
            p.normal_(0.0, 0.05, generator=g)

    h = torch.randn(10, 4, 128, generator=g).to(torch.bfloat16)
    pre = torch.softmax(torch.randn(10, 4, generator=g), dim=-1).to(torch.float32)
    ckv = torch.randn(10, 128, generator=g).to(torch.bfloat16)
    ik = torch.randn(10, 128, generator=g).to(torch.bfloat16)

    logits = tail(h, pre, ckv, ik, all_logits=True)
    assert logits.shape == (10, 128)
    assert torch.isfinite(logits).all()
    logits.float().square().mean().backward()
    # Every layer 20..25 trainable LoRA param must receive finite non-zero gradients
    for name, p in tail.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
            assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"

    # PEFT export/reload roundtrip preserves cut_layer=20 and exact logits
    peft_dir = tmp_path / "peft_l20"
    tail.save_lora_peft(peft_dir)
    info = inspect_peft_adapter(peft_dir)
    assert info.cut_layer == 20
    assert info.pair_count == 6 * 4  # layers 20..25 x 4 serving projections

    tail2 = DeepSeekV41Tail.from_checkpoint(
        ckpt_dir,
        cut_layer=20,
        lora_r=4,
        lora_alpha=8.0,
        device="cpu",
        max_seq_len=64,
        fp8_wo_a=True,
        grad_checkpointing=False,
        expert_chunk_size=2,
        kv_format="fp8_bf16",
    )
    tail2.load_lora_peft(peft_dir)
    with torch.no_grad():
        assert torch.allclose(tail2(h, pre, ckv, ik), logits.detach(), atol=1e-4, rtol=1e-4)

    # Rejects cut_layer <= max(engram_layers) / missing prev ratio-2 source and rejects compress_ratio != 1
    with pytest.raises(ValueError, match="earlier ratio-2 kv_source|non-index|Engram"):
        DeepSeekV41Tail.from_checkpoint(ckpt_dir, cut_layer=14, device="cpu")
    with pytest.raises(ValueError, match="must be an index_source >="):
        DeepSeekV41Tail.from_checkpoint(ckpt_dir, cut_layer=21, device="cpu")
    bad_cfg = DeepSeekV41Config(
        layers=26,
        index_sources=(20, 24),
        kv_sources=(20,),
        engram_layers=(1, 14),
        compress_ratios=(0, 0) + (2,) * 19 + (1,) * 5,
    )
    with pytest.raises(ValueError, match="compress_ratios"):
        DeepSeekV41Tail(cfg=bad_cfg, cut_layer=20, reader=None, device="cpu")  # type: ignore[arg-type]


def _write_synthetic_catbin03(
    dump_dir: Path,
    sid: str,
    cut_layer: int,
    t: int,
    *,
    hc: int = 4,
    hidden: int = 128,
    head_dim: int = 512,
    index_topk: int = 8,
    seed: int = 77,
    cidx_override: np.ndarray | None = None,
    logits: np.ndarray | None = None,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from catpt.cache import CATBIN03_MAGIC

    g = torch.Generator().manual_seed(seed)
    ids = np.arange(10, 10 + t, dtype="<i4")
    h = (torch.randn(t, hc, hidden, generator=g) * 0.2).to(torch.bfloat16)
    pre = torch.softmax(torch.randn(t, hc, generator=g), dim=-1).to(torch.float32)
    n_comp = t // 2
    nope = head_dim - 64
    v_b = nope + 128
    s_b = (((nope // 64) + 7) // 8) * 8
    comp_v = np.zeros((n_comp, v_b), dtype=np.uint8)
    comp_s = np.full((n_comp, s_b), 127, dtype=np.uint8)
    if n_comp > 0:
        nope_fp8 = (torch.randn(n_comp, nope, generator=g) * 0.3).to(torch.float8_e4m3fn)
        rope_bf16 = (torch.randn(n_comp, 64, generator=g) * 0.3).to(torch.bfloat16)
        comp_v[:, :nope] = nope_fp8.view(torch.uint8).numpy()
        comp_v[:, nope:] = rope_bf16.view(torch.uint16).numpy().view(np.uint8)
    if cidx_override is not None:
        cidx_np = np.asarray(cidx_override, dtype="<i4")
    else:
        cidx_np = np.full((t, index_topk), -1, dtype="<i4")
        for r in range(t):
            nvis = min(index_topk, (r + 1) // 2)
            for j in range(nvis):
                cidx_np[r, j] = j

    hdr = struct.pack(CATBIN_HEADER_FMT, CATBIN03_MAGIC, cut_layer, t, hc, hidden, head_dim, index_topk)
    payload = (
        hdr
        + ids.tobytes()
        + h.view(torch.uint16).numpy().tobytes()
        + pre.numpy().tobytes()
        + comp_v.tobytes()
        + comp_s.tobytes()
        + cidx_np.tobytes()
    )
    (dump_dir / f"{sid}.catbin").write_bytes(payload)
    if logits is not None:
        (dump_dir / f"{sid}.logits.f32").write_bytes(np.asarray(logits, dtype="<f4").tobytes())
    return ids, h, pre, torch.from_numpy(comp_v), torch.from_numpy(cidx_np).long()


def test_catbin03_roundtrip_http_and_validation(tmp_path: Path) -> None:
    """CATBIN03 roundtrips T=1 (n_comp=0), T=2, and T=17 locally and over HTTP, rejecting invalid cidx."""
    dump_dir = tmp_path / "catbin03_dump"
    dump_dir.mkdir()
    ids1, h1, pre1, _, cidx1 = _write_synthetic_catbin03(dump_dir, "s_t1", 15, t=1, seed=1)
    ids2, h2, pre2, _, cidx2 = _write_synthetic_catbin03(dump_dir, "s_t2", 15, t=2, seed=2)
    lg17 = np.linspace(-1.5, 1.5, 128, dtype=np.float32)
    ids17, h17, pre17, _, cidx17 = _write_synthetic_catbin03(dump_dir, "s_t17", 15, t=17, seed=17, logits=lg17)

    cache = BoundaryCache(dump_dir)
    cache.write_producer_metadata(
        cut_layer=15,
        producer="unit-catbin03",
        checkpoint_provenance={"config_sha256": "c15", "weights_fingerprint": "w15"},
    )
    manifest = cache.index_catbin_dir(
        cut_layer=15,
        model_name="dsv41-l15",
        run_fingerprint="fp_l15",
        provenance={"checkpoint_provenance": {"config_sha256": "c15", "weights_fingerprint": "w15"}},
        expected_sequences={
            "s_t1": sequence_ids_hash(ids1),
            "s_t2": sequence_ids_hash(ids2),
            "s_t17": sequence_ids_hash(ids17),
        },
        require_producer=True,
    )
    assert manifest["producer_verified"] is True
    assert all(s["format"] == "catbin03" for s in manifest["samples"])

    class _Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(dump_dir)))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        http_cache = BoundaryCache(f"http://127.0.0.1:{httpd.server_address[1]}")
        for rdr in (cache, http_cache):
            rdr.validate_manifest(
                expected_cut_layer=15,
                expected_run_fingerprint="fp_l15",
                require_producer_verified=True,
            )
            g1 = rdr.load_sample("s_t1", expected_cut_layer=15, expected_run_fingerprint="fp_l15")
            assert g1["comp_kv_prev"].shape == (0, 512)
            assert torch.equal(g1["cidx_prev"], cidx1)
            assert (g1["cidx_prev"] == -1).all()
            assert torch.equal(g1["h"], h1)

            g2 = rdr.load_sample("s_t2", expected_cut_layer=15, expected_run_fingerprint="fp_l15")
            assert g2["comp_kv_prev"].shape == (1, 512)
            assert torch.equal(g2["cidx_prev"], cidx2)

            g17 = rdr.load_sample("s_t17", expected_cut_layer=15, expected_run_fingerprint="fp_l15")
            assert g17["comp_kv_prev"].shape == (8, 512)
            assert torch.equal(g17["cidx_prev"], cidx17)
            assert torch.allclose(g17["ref_logits"], torch.from_numpy(lg17))
    finally:
        httpd.shutdown()
        httpd.server_close()

    # Reject non-causal cidx (row 0 referencing index 0 when nvis=0) and out-of-range cidx
    bad_dir = tmp_path / "catbin03_bad"
    bad_dir.mkdir()
    bad_causal = np.full((4, 8), -1, dtype="<i4")
    bad_causal[0, 0] = 0  # row 0 has max_vis = (0+1)//2 = 0!
    _write_synthetic_catbin03(bad_dir, "s_noncausal", 15, t=4, cidx_override=bad_causal)
    with pytest.raises(ValueError, match="Non-causal CATBIN03"):
        BoundaryCache(bad_dir).load_sample("s_noncausal", expected_cut_layer=15, require_in_manifest=False)

    bad_oob = np.full((4, 8), -1, dtype="<i4")
    bad_oob[3, 0] = 2  # n_comp = 2, valid indices are 0, 1
    _write_synthetic_catbin03(bad_dir, "s_oob", 15, t=4, cidx_override=bad_oob)
    with pytest.raises(ValueError, match="Out-of-range CATBIN03"):
        BoundaryCache(bad_dir).load_sample("s_oob", expected_cut_layer=15, require_in_manifest=False)

    bad_t1 = np.zeros((1, 8), dtype="<i4")
    _write_synthetic_catbin03(bad_dir, "s_t1_bad", 15, t=1, cidx_override=bad_t1)
    with pytest.raises(ValueError, match="Out-of-range CATBIN03"):
        BoundaryCache(bad_dir).load_sample("s_t1_bad", expected_cut_layer=15, require_in_manifest=False)


def test_dsv41_tail_cut_layer_15_live_compressor_grad_flow_and_peft(tmp_path: Path) -> None:
    """cut_layer=15 loads Layer 20 live compressor (plain F16 & EXL3), backprops through comp_kv_20 into L15..19, and roundtrips PEFT."""
    import json
    from catpt.adapter import inspect_peft_adapter
    from catpt.models.dsv41_tail import DeepSeekV41Tail

    ckpt_dir = _make_tiny_exl3_dsv41_checkpoint(tmp_path / "ckpt_l15", n_experts=6, layers=26, cut_layer=15)
    # Configure realistic DeepSeek-V4.1 topology: Engram at 1,14; ratio-2 kv/idx at 14; ratio-1 kv/idx at 20; reindex at 24
    cfg_path = ckpt_dir / "config.json"
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_raw["text_config"]["engram_layer_ids"] = [1, 14]
    cfg_raw["text_config"]["kv_source_layer_ids"] = [14, 20]
    cfg_raw["text_config"]["index_source_layer_ids"] = [14, 20, 24]
    cfg_raw["text_config"]["compress_ratios"] = [0, 0] + [2] * 18 + [1] * 6
    cfg_path.write_text(json.dumps(cfg_raw), encoding="utf-8")

    # Add Layer 20 plain F16 compressor weights (matching real 1214 checkpoint layout!)
    g = torch.Generator().manual_seed(1515)
    comp_tensors = {
        "layers.20.attn.compressor.wkv.weight": (torch.randn(128, 128, generator=g) * 0.08).to(torch.float16),
        "layers.20.attn.compressor.norm.weight": torch.ones(128, dtype=torch.bfloat16),
        "layers.20.attn.indexer.wk.weight": (torch.randn(128, 128, generator=g) * 0.08).to(torch.float16),
        "layers.20.attn.indexer.k_norm.weight": torch.ones(128, dtype=torch.bfloat16),
    }
    save_file(comp_tensors, str(ckpt_dir / "model-00002-of-00002.safetensors"))

    tail_ckpt = DeepSeekV41Tail.from_checkpoint(
        ckpt_dir,
        cut_layer=15,
        lora_r=4,
        lora_alpha=8.0,
        device="cpu",
        max_seq_len=64,
        fp8_wo_a=True,
        grad_checkpointing=True,
        expert_chunk_size=2,
        kv_format="fp8_bf16",
    )
    assert tail_ckpt.cut_layer == 15
    assert tail_ckpt.expects_prev_reuse is True
    assert tail_ckpt.live_kv_source_layer == 20
    assert [ly.layer_idx for ly in tail_ckpt.layers] == list(range(15, 26))
    assert tail_ckpt.layers[0].is_index_source is False and tail_ckpt.layers[0].load_compressor is False
    assert tail_ckpt.layers[5].layer_idx == 20 and tail_ckpt.layers[5].load_compressor is True and tail_ckpt.layers[5].is_index_source is True

    with torch.no_grad():
        for p in tail_ckpt.trainable_parameters():
            p.normal_(0.0, 0.05, generator=g)

    # 1. T=1 edge case (n_comp=0, all cidx_prev=-1) must run cleanly forward + backward
    h1 = torch.randn(1, 4, 128, generator=g).to(torch.bfloat16)
    pre1 = torch.softmax(torch.randn(1, 4, generator=g), dim=-1).to(torch.float32)
    ckv1 = torch.empty((0, 128), dtype=torch.bfloat16)
    cidx1 = torch.full((1, 8), -1, dtype=torch.long)
    lg1 = tail_ckpt(h1, pre1, ckv1, None, cidx_init=cidx1, all_logits=True)
    assert lg1.shape == (1, 128) and torch.isfinite(lg1).all()

    # 2. Odd length T=11 (n_comp=5): grad_checkpointing=True MUST match grad_checkpointing=False in logits & grads,
    #    and EVERY layer 15..25 LoRA parameter must receive finite non-zero gradients!
    t_len = 11
    h = torch.randn(t_len, 4, 128, generator=g).to(torch.bfloat16)
    pre = torch.softmax(torch.randn(t_len, 4, generator=g), dim=-1).to(torch.float32)
    ckv = torch.randn(t_len // 2, 128, generator=g).to(torch.bfloat16)
    cidx = torch.full((t_len, 8), -1, dtype=torch.long)
    for r in range(t_len):
        for j in range(min(8, (r + 1) // 2)):
            cidx[r, j] = j

    lg_ckpt = tail_ckpt(h, pre, ckv, None, cidx_init=cidx, all_logits=True)
    assert lg_ckpt.shape == (t_len, 128) and torch.isfinite(lg_ckpt).all()
    lg_ckpt.float().square().mean().backward()
    grads_ckpt = {}
    for name, p in tail_ckpt.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
            assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"
            grads_ckpt[name] = p.grad.detach().clone()

    # Verify PEFT export/reload roundtrip (11 layers x 4 serving projs = 44 pairs, cut_layer=15)
    # and exact parity with grad_checkpointing=False!
    peft_dir = tmp_path / "peft_l15"
    tail_ckpt.save_lora_peft(peft_dir)
    info = inspect_peft_adapter(peft_dir)
    assert info.cut_layer == 15
    assert info.pair_count == 11 * 4

    tail_nockpt = DeepSeekV41Tail.from_checkpoint(
        ckpt_dir,
        cut_layer=15,
        lora_r=4,
        lora_alpha=8.0,
        device="cpu",
        max_seq_len=64,
        fp8_wo_a=True,
        grad_checkpointing=False,
        expert_chunk_size=2,
        kv_format="fp8_bf16",
    )
    tail_nockpt.load_lora_peft(peft_dir)
    lg_nockpt = tail_nockpt(h, pre, ckv, None, cidx_init=cidx, all_logits=True)
    assert torch.allclose(lg_nockpt.detach(), lg_ckpt.detach(), atol=1e-4, rtol=1e-4)
    lg_nockpt.float().square().mean().backward()
    for name, p in tail_nockpt.named_parameters():
        if p.requires_grad:
            assert torch.allclose(p.grad.float(), grads_ckpt[name].float(), atol=1e-3, rtol=1e-2), f"Grad mismatch on {name}"

    # Verify live comp_kv_20 actually receives gradient signal from upper layers back into L15!
    # Perturbing ONLY Layer 15 wo_b must alter Layer 20's live comp_kv_20 output.
    def _capture_l20_comp(mod: DeepSeekV41Tail) -> torch.Tensor:
        captured: list[torch.Tensor] = []
        orig_fn = mod.layers[5].compute_compressed_kv
        def _hook(hh, pp, cs, sn):
            ck, ik = orig_fn(hh, pp, cs, sn)
            captured.append(ck.detach().clone())
            return ck, ik
        mod.layers[5].compute_compressed_kv = _hook  # type: ignore[method-assign]
        try:
            with torch.no_grad():
                mod(h, pre, ckv, None, cidx_init=cidx, all_logits=False)
        finally:
            mod.layers[5].compute_compressed_kv = orig_fn  # type: ignore[method-assign]
        return captured[0]

    ckv20_before = _capture_l20_comp(tail_nockpt)
    with torch.no_grad():
        tail_nockpt.layers[0].wo_b.lora_B.add_(0.2)
    ckv20_after = _capture_l20_comp(tail_nockpt)
    assert (ckv20_after.float() - ckv20_before.float()).abs().max().item() > 1e-3

    # Reject Engram layer 14 and missing cidx_init
    with pytest.raises(ValueError, match="Engram"):
        DeepSeekV41Tail.from_checkpoint(ckpt_dir, cut_layer=14, device="cpu")
    with pytest.raises(ValueError, match="requires cidx_init"):
        tail_nockpt(h, pre, ckv, None, all_logits=False)

