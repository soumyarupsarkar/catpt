"""Offline unit tests for CATPT's Mia 1214 patch numbering and automated verification script."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "verify_mia_patches.py"
PATCH_DIR = REPO_ROOT / "patches" / "mia-1214"


def _load_verifier():
    spec = importlib.util.spec_from_file_location("verify_mia_patches", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")


def test_mia_1214_patches_use_reserved_9000_range():
    mod = _load_verifier()
    upstream_v150_like = [
        "0087-dsv41-0087-bounded-vision-sidecar-health.patch",
        "0088-dsv41-0088-image-prompt-cache.patch",
        "0090-session-marks.patch",
        "0091-prefill-pieces-on-marks.patch",
        "0092-marcas-nos-pedacos.patch",
        "0093-dsv41-0093-codex-v142-review-fixes.patch",
        "0112-dsv41-0112-omit-unused-ix_wq_b-from-decode-site-.x-L.patch",
        "0113-dsv41-0113-bound-Engram-io_uring-flushSq-deadline-wi.patch",
    ]
    tf_patches, start_patch = mod.validate_patch_numbering(PATCH_DIR, upstream_v150_like)
    assert [p.name for p in tf_patches] == [
        "9000-dsv41-lora-serving.patch",
        "9001-dsv41-cat-dump.patch",
    ]
    assert start_patch.name == "start-sh-lora-overlay.patch"


def test_validate_patch_numbering_rejects_low_or_colliding_prefix(tmp_path: Path):
    mod = _load_verifier()
    (tmp_path / "start-sh-lora-overlay.patch").write_text("", encoding="utf-8")
    (tmp_path / "0090-dsv41-lora-serving.patch").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="below reserved range"):
        mod.validate_patch_numbering(tmp_path, ["0090-session-marks.patch"])


def test_verify_patch_stack_end_to_end_synthetic_repos(tmp_path: Path):
    mod = _load_verifier()

    # 1. Synthetic upstream TensorFold repo
    tf_repo = tmp_path / "tf"
    _init_git_repo(tf_repo)
    (tf_repo / "engine.zig").write_text("const base = 1;\nconst tail = 2;\n", encoding="utf-8")
    _git(tf_repo, "add", "engine.zig")
    _git(tf_repo, "commit", "-q", "-m", "base")
    tf_ref = _git(tf_repo, "rev-parse", "HEAD")

    # Make an upstream Mia patch (0090) touching line 1
    (tf_repo / "engine.zig").write_text("const base = 10;\nconst tail = 2;\n", encoding="utf-8")
    mia_0090 = _git(tf_repo, "diff") + "\n"
    _git(tf_repo, "checkout", "--", "engine.zig")

    # Apply 0090 to index so git diff produces only the incremental 9000 patch
    subprocess.run(["git", "-C", str(tf_repo), "apply"], input=mia_0090, text=True, check=True)
    _git(tf_repo, "add", "engine.zig")
    (tf_repo / "engine.zig").write_text("const base = 10;\nconst tail = 20;\n", encoding="utf-8")
    catpt_9000 = _git(tf_repo, "diff") + "\n"
    _git(tf_repo, "add", "engine.zig")
    (tf_repo / "engine.zig").write_text("const base = 10;\nconst tail = 20;\nconst dump = 30;\n", encoding="utf-8")
    catpt_9001 = _git(tf_repo, "diff") + "\n"
    _git(tf_repo, "reset", "--hard", "-q", tf_ref)

    # 2. Synthetic Mia recipe repo
    mia_repo = tmp_path / "mia"
    _init_git_repo(mia_repo)
    (mia_repo / "scripts").mkdir()
    (mia_repo / "zig" / "patches-upstream").mkdir(parents=True)
    (mia_repo / "scripts" / "config.sh").write_text(
        f'TF_REPO="${{TF_REPO:-{tf_repo}}}"\nTF_REF="${{TF_REF:-{tf_ref}}}"\n',
        encoding="utf-8",
    )
    (mia_repo / "start.sh").write_text("#!/usr/bin/env bash\necho serve\n", encoding="utf-8")
    (mia_repo / "zig" / "patches-upstream" / "0090-session-marks.patch").write_text(mia_0090, encoding="utf-8")
    _git(mia_repo, "add", ".")
    _git(mia_repo, "commit", "-q", "-m", "mia v1.5.0")
    _git(mia_repo, "tag", "v1.5.0")
    mia_commit = _git(mia_repo, "rev-parse", "HEAD")

    # Generate start-sh-lora-overlay.patch
    (mia_repo / "start.sh").write_text("#!/usr/bin/env bash\necho serve-lora\n", encoding="utf-8")
    start_patch = _git(mia_repo, "diff") + "\n"
    _git(mia_repo, "checkout", "--", "start.sh")

    # 3. Synthetic CATPT patch dir (serving 9000 + dump 9001 + start.sh overlay)
    catpt_dir = tmp_path / "catpt-patches"
    catpt_dir.mkdir()
    (catpt_dir / "9000-dsv41-lora-serving.patch").write_text(catpt_9000, encoding="utf-8")
    (catpt_dir / "9001-dsv41-cat-dump.patch").write_text(catpt_9001, encoding="utf-8")
    (catpt_dir / "start-sh-lora-overlay.patch").write_text(start_patch, encoding="utf-8")

    # Default pinned SHA check rejects synthetic commit when PINNED_MIA_COMMIT does not match
    with pytest.raises(RuntimeError, match="expected pinned commit"):
        mod.verify_patch_stack(
            catpt_patch_dir=catpt_dir,
            mia_dir=mia_repo,
            mia_ref="v1.5.0",
            tf_dir=tf_repo,
        )

    # Matching expected_mia_commit passes and independently verifies both serving-only (2) and serving+dump (3)
    res = mod.verify_patch_stack(
        catpt_patch_dir=catpt_dir,
        mia_dir=mia_repo,
        mia_ref="v1.5.0",
        expected_mia_commit=mia_commit,
        tf_dir=tf_repo,
    )
    assert res["mia_patch_count"] == 1
    assert res["serving_patches"] == ["9000-dsv41-lora-serving.patch"]
    assert res["catpt_patches"] == ["9000-dsv41-lora-serving.patch", "9001-dsv41-cat-dump.patch"]
    assert res["serving_only_applied"] == 2
    assert res["serving_and_dump_applied"] == 3
    assert res["start_sh_patch_ok"] is True

    # Explicit override (expected_mia_commit="") allows testing a newer unpinned revision
    res_override = mod.verify_patch_stack(
        catpt_patch_dir=catpt_dir,
        mia_dir=mia_repo,
        mia_ref="v1.5.0",
        expected_mia_commit="",
        tf_dir=tf_repo,
    )
    assert res_override["expected_mia_commit"] is None
    assert res_override["serving_and_dump_applied"] == 3


def test_start_sh_lora_overlay_blocks_conflicting_variant_before_rsync(tmp_path: Path):
    """start-sh-lora-overlay.patch must reject stock/DERISKED MODEL_DIR & WORKER_MODEL_DIR conflicts BEFORE any rsync."""
    import os
    import shutil

    mia_sibling = REPO_ROOT.parent / "DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks"
    work = tmp_path / "mia_run"
    (work / "scripts").mkdir(parents=True)

    fake_home = tmp_path / "home"
    stock_dir = fake_home / "models" / "hf" / "DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
    derisked_dir = fake_home / "models" / "hf" / "DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw"
    stock_dir.mkdir(parents=True)
    derisked_dir.mkdir(parents=True)
    (stock_dir / "sentinel_stock.bin").write_bytes(b"STOCK-WEIGHTS")
    (derisked_dir / "sentinel_derisked.bin").write_bytes(b"DERISKED-WEIGHTS")

    # Mock rsync on PATH that records invocations and simulates --delete damage if ever reached.
    mock_bin = tmp_path / "mock_bin"
    mock_bin.mkdir()
    rsync_log = tmp_path / "rsync_called.log"
    rsync_bin = mock_bin / "rsync"
    rsync_bin.write_text(
        f"#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$*\" >> {str(rsync_log)!r}\n"
        f"exit 0\n",
        encoding="utf-8",
    )
    rsync_bin.chmod(0o755)

    # Extract real v1.5.0 start.sh + scripts/config.sh if Mia repo exists, else synthesize matching harness
    if (mia_sibling / ".git").exists():
        archive = subprocess.run(
            ["git", "-C", str(mia_sibling), "archive", "v1.5.0", "start.sh", "scripts/config.sh"],
            check=True,
            capture_output=True,
        )
        subprocess.run(["tar", "-xf", "-", "-C", str(work)], input=archive.stdout, check=True)
        subprocess.run(
            ["git", "apply", str(PATCH_DIR / "start-sh-lora-overlay.patch")],
            cwd=str(work),
            check=True,
        )
    else:
        patch_txt = (PATCH_DIR / "start-sh-lora-overlay.patch").read_text(encoding="utf-8")
        guard_lines = [
            ln[1:]
            for ln in patch_txt.splitlines()
            if ln.startswith("+") and not ln.startswith("+++")
        ]
        guard_start = next(i for i, l in enumerate(guard_lines) if l.startswith("_check_model_variant_dir()"))
        guard_end = next(i for i, l in enumerate(guard_lines) if l.startswith("_check_model_variant_dir WORKER_MODEL_DIR"))
        guard_block = "\n".join(guard_lines[guard_start : guard_end + 1])
        (work / "scripts" / "config.sh").write_text(
            "#!/usr/bin/env bash\n"
            "if [[ -f ./scripts/local.sh ]]; then\n"
            "  declare -A _e=(); while IFS= read -r _n; do _e[$_n]=${!_n}; done < <(compgen -e)\n"
            "  source ./scripts/local.sh\n"
            "  for _n in \"${!_e[@]}\"; do [[ \"${!_n-}\" == \"${_e[$_n]}\" ]] || export \"$_n=${_e[$_n]}\"; done\n"
            "fi\n"
            "if [[ -f ./.env ]]; then\n"
            "  while IFS='=' read -r _k _v; do\n"
            "    [[ -z \"$_k\" || \"$_k\" == \\#* ]] && continue\n"
            "    _v=\"${_v%\\\"}\"; _v=\"${_v#\\\"}\"\n"
            "    [[ -n \"${!_k+set}\" ]] || export \"$_k=$_v\"\n"
            "  done < ./.env\n"
            "fi\n"
            "DERISKED=\"${DERISKED:-0}\"\n"
            "if [[ \"$DERISKED\" == 1 ]]; then\n"
            "  MODEL_DIR=\"${MODEL_DIR:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw}\"\n"
            "else\n"
            "  MODEL_DIR=\"${MODEL_DIR:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw}\"\n"
            "fi\n"
            "WORKER_MODEL_DIR=\"${WORKER_MODEL_DIR:-$MODEL_DIR}\"\n"
            "CONTEXT=4096 POOL_TOKENS=4096 PARALLEL=1 MAX_TOKENS=1024 REASONING_EFFORT=low\n"
            "SPARK_ATTIC=0 SPARK_ATTIC_MIB=auto SPARK_ATTIC_MAX_MIB=1024 IMAGES_MODE=off OWN_PREFILL=1\n",
            encoding="utf-8",
        )
        (work / "start.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$(readlink -f \"$0\")\")\"\n"
            "source ./scripts/config.sh\nsource ./scripts/nodes.sh\n"
            f"{guard_block}\n"
            "nccl_extra_collect\n",
            encoding="utf-8",
        )

    # Stub nodes.sh so that if execution EVER gets past the variant guard, it triggers mocked rsync and exits 99
    (work / "scripts" / "nodes.sh").write_text(
        "die() { printf '[ERR] %s\\n' \"$*\" >&2; exit 1; }\n"
        "nccl_extra_collect() { rsync --delete \"$MODEL_DIR/\" \"$WORKER_MODEL_DIR/\"; exit 99; }\n"
        "check_workers() { return 0; }\n"
        "need_workers() { return 0; }\n",
        encoding="utf-8",
    )
    (work / "start.sh").chmod(0o755)

    base_env = {
        "PATH": f"{mock_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(fake_home),
        "LANG": "C.UTF-8",
    }

    def _run_case(local_sh: str | None, dot_env: str | None, extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        for p in (work / "scripts" / "local.sh", work / ".env", rsync_log):
            p.unlink(missing_ok=True)
        if local_sh is not None:
            (work / "scripts" / "local.sh").write_text(local_sh, encoding="utf-8")
        if dot_env is not None:
            (work / ".env").write_text(dot_env, encoding="utf-8")
        env = dict(base_env)
        env.update(extra_env)
        return subprocess.run(
            ["bash", str(work / "start.sh")],
            cwd=str(work),
            env=env,
            capture_output=True,
            text=True,
        )

    # 1. Env-only DERISKED=1 + saved stock WORKER_MODEL_DIR in scripts/local.sh -> blocked BEFORE rsync!
    r1 = _run_case(f'WORKER_MODEL_DIR="{stock_dir}"\n', None, {"DERISKED": "1"})
    assert r1.returncode != 0 and r1.returncode != 99, (r1.returncode, r1.stdout, r1.stderr)
    assert "WORKER_MODEL_DIR" in r1.stderr
    assert not rsync_log.exists()
    assert (stock_dir / "sentinel_stock.bin").read_bytes() == b"STOCK-WEIGHTS"

    # 2. Env-only DERISKED=0 + saved DERISKED WORKER_MODEL_DIR in scripts/local.sh -> blocked BEFORE rsync!
    r2 = _run_case(f'WORKER_MODEL_DIR="{derisked_dir}"\n', None, {"DERISKED": "0"})
    assert r2.returncode != 0 and r2.returncode != 99, (r2.returncode, r2.stdout, r2.stderr)
    assert "WORKER_MODEL_DIR" in r2.stderr
    assert not rsync_log.exists()
    assert (derisked_dir / "sentinel_derisked.bin").read_bytes() == b"DERISKED-WEIGHTS"

    # 3. Env-only DERISKED=0 + saved DERISKED MODEL_DIR in scripts/local.sh -> blocked BEFORE rsync!
    r3 = _run_case(f'MODEL_DIR="{derisked_dir}"\n', None, {"DERISKED": "0"})
    assert r3.returncode != 0 and r3.returncode != 99, (r3.returncode, r3.stdout, r3.stderr)
    assert "MODEL_DIR" in r3.stderr
    assert not rsync_log.exists()

    # 4. Env-only DERISKED=1 + saved stock WORKER_MODEL_DIR in .env -> blocked BEFORE rsync!
    r4 = _run_case(None, f'WORKER_MODEL_DIR="{stock_dir}"\n', {"DERISKED": "1"})
    assert r4.returncode != 0 and r4.returncode != 99, (r4.returncode, r4.stdout, r4.stderr)
    assert "WORKER_MODEL_DIR" in r4.stderr
    assert not rsync_log.exists()

    # 4b. Trailing "/." dot-segment bypass attempt on stock path under DERISKED=1 -> MUST still block BEFORE rsync!
    r4b = _run_case(f'WORKER_MODEL_DIR="{stock_dir}/."\n', None, {"DERISKED": "1"})
    assert r4b.returncode != 0 and r4b.returncode != 99, (r4b.returncode, r4b.stdout, r4b.stderr)
    assert "WORKER_MODEL_DIR" in r4b.stderr
    assert not rsync_log.exists()

    # 4c. Symlink with innocent name pointing at stock dir under DERISKED=1 -> MUST still block BEFORE rsync!
    sym_stock = fake_home / "models" / "my_active_model"
    sym_stock.symlink_to(stock_dir)
    r4c = _run_case(f'MODEL_DIR="{sym_stock}"\n', None, {"DERISKED": "1"})
    assert r4c.returncode != 0 and r4c.returncode != 99, (r4c.returncode, r4c.stdout, r4c.stderr)
    assert "MODEL_DIR" in r4c.stderr
    assert not rsync_log.exists()

    # 5. Matching DERISKED=1 + DERISKED MODEL_DIR & WORKER_MODEL_DIR passes guard cleanly (reaches rc=99 stub)
    r5 = _run_case(f'WORKER_MODEL_DIR="{derisked_dir}"\n', None, {"DERISKED": "1"})
    assert r5.returncode == 99, (r5.returncode, r5.stdout, r5.stderr)
    assert rsync_log.exists()


def test_zig_lora_overlay_matches_shared_peft_fixtures(tmp_path: Path):
    """Run Zig unit tests + shared peft_config_fixtures.json against 9000-dsv41-lora-serving.patch when Zig image is present."""
    import re
    import shutil

    mia_sibling = REPO_ROOT.parent / "DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks"
    fixtures = REPO_ROOT / "tests" / "peft_config_fixtures.json"
    assert fixtures.is_file()

    if not (mia_sibling / ".git").exists():
        pytest.skip("Sibling Mia 1214 repo not present")
    if shutil.which("docker") is None:
        pytest.skip("docker not available")
    img_ls = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}", "tensorfold-dsv41"],
        capture_output=True,
        text=True,
    )
    images = [ln.strip() for ln in img_ls.stdout.splitlines() if ln.strip() and not ln.endswith(":<none>")]
    if not images:
        pytest.skip("No local tensorfold-dsv41 Zig image present")
    image = images[0]

    cfg_txt = subprocess.run(
        ["git", "-C", str(mia_sibling), "show", "v1.5.0:scripts/config.sh"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    m_ref = re.search(r'^\s*TF_REF="\$\{TF_REF:-([^}]+)\}"', cfg_txt, re.M)
    assert m_ref is not None
    tf_ref = m_ref.group(1).strip()

    tf = tmp_path / "tf"
    tf.mkdir()
    _git(tf, "init", "-q")
    _git(tf, "remote", "add", "origin", "https://github.com/ashhart/TensorFold.git")
    fetch = subprocess.run(["git", "-C", str(tf), "fetch", "-q", "--depth", "1", "origin", tf_ref], capture_output=True)
    if fetch.returncode != 0:
        pytest.skip("Network unavailable to fetch upstream TensorFold commit for Zig test")
    _git(tf, "checkout", "-q", "FETCH_HEAD")

    # Apply Mia v1.5.0 upstream patches (clean from git archive) + CATPT 9000 serving patch
    mia_clean = tmp_path / "mia_clean"
    mia_clean.mkdir()
    arch = subprocess.run(
        ["git", "-C", str(mia_sibling), "archive", "v1.5.0", "zig/patches-upstream"],
        check=True,
        capture_output=True,
    )
    subprocess.run(["tar", "-xf", "-", "-C", str(mia_clean)], input=arch.stdout, check=True)
    for p in sorted((mia_clean / "zig" / "patches-upstream").glob("*.patch")):
        subprocess.run(["git", "-C", str(tf), "apply", str(p)], check=True)
    subprocess.run(["git", "-C", str(tf), "apply", str(PATCH_DIR / "9000-dsv41-lora-serving.patch")], check=True)

    dsv_dir = tf / "zig" / "src" / "families" / "deepseek_v41"
    shutil.copy2(fixtures, dsv_dir / "peft_config_fixtures.json")
    (dsv_dir / "lora_fixture_test.zig").write_text(
        '''const std = @import("std");
const lo = @import("lora_overlay.zig");

test "lora_overlay builtin tests" {
    _ = lo;
}

test "parsePeftConfig matches shared peft_config_fixtures.json" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const ta = arena.allocator();

    const raw = @embedFile("peft_config_fixtures.json");
    const parsed = try std.json.parseFromSlice(std.json.Value, ta, raw, .{});
    const root = parsed.value.object;

    for (root.get("valid").?.array.items) |entry| {
        const obj = entry.object;
        const cfg_json = try std.json.Stringify.valueAlloc(ta, obj.get("config").?, .{});
        const res = try lo.parsePeftConfig(ta, cfg_json, 40);
        try std.testing.expectEqual(@as(u32, @intCast(obj.get("expect_r").?.integer)), res.r);
        const want_scale: f32 = switch (obj.get("expect_scale").?) {
            .float => |f| @floatCast(f),
            .integer => |i| @floatFromInt(i),
            else => unreachable,
        };
        try std.testing.expectApproxEqAbs(want_scale, res.scale, 1e-6);
        try std.testing.expectEqual(@as(u64, @intCast(obj.get("expect_count").?.integer)), res.expected_count);
    }

    for (root.get("invalid").?.array.items) |entry| {
        const obj = entry.object;
        const cfg_json = try std.json.Stringify.valueAlloc(ta, obj.get("config").?, .{});
        if (lo.parsePeftConfig(ta, cfg_json, 40)) |_| {
            return error.ExpectedInvalidConfigToFail;
        } else |_| {}
    }
}
''',
        encoding="utf-8",
    )

    res = subprocess.run(
        [
            "docker", "run", "--rm",
            "-v", f"{tf}:/tf:ro",
            "-w", "/tf/zig",
            "--entrypoint", "/opt/zig/zig",
            image,
            "test",
            "--global-cache-dir", "/tmp/zig-cache",
            "--cache-dir", "/tmp/zig-local-cache",
            "--dep", "core",
            "--dep", "cuda",
            "-Mroot=src/families/deepseek_v41/lora_fixture_test.zig",
            "-Mcore=src/core/root.zig",
            "-Mcuda=src/cuda/root.zig",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"zig test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "All 6 tests passed." in res.stderr

