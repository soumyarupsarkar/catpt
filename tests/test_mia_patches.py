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
    upstream_v142_like = [
        "0087-dsv41-0087-bounded-vision-sidecar-health.patch",
        "0088-dsv41-0088-image-prompt-cache.patch",
        "0090-session-marks.patch",
        "0091-prefill-pieces-on-marks.patch",
        "0092-marcas-nos-pedacos.patch",
        "0093-dsv41-0093-codex-v142-review-fixes.patch",
    ]
    tf_patches, start_patch = mod.validate_patch_numbering(PATCH_DIR, upstream_v142_like)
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
    _git(mia_repo, "commit", "-q", "-m", "mia v1.4.2")
    _git(mia_repo, "tag", "v1.4.2")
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
            mia_ref="v1.4.2",
            tf_dir=tf_repo,
        )

    # Matching expected_mia_commit passes and independently verifies both serving-only (2) and serving+dump (3)
    res = mod.verify_patch_stack(
        catpt_patch_dir=catpt_dir,
        mia_dir=mia_repo,
        mia_ref="v1.4.2",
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
        mia_ref="v1.4.2",
        expected_mia_commit="",
        tf_dir=tf_repo,
    )
    assert res_override["expected_mia_commit"] is None
    assert res_override["serving_and_dump_applied"] == 3
