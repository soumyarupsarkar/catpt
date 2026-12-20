#!/usr/bin/env python3
"""Verify CATPT's Mia 1214 patch stack against the pinned upstream Mia revision.

Checks:
  1. All numeric TensorFold patches in ``patches/mia-1214/`` live in CATPT's reserved
     ``9000+`` numbering range and do not collide with or sort before Mia's upstream
     ``zig/patches-upstream/*.patch`` files.
  2. ``start-sh-lora-overlay.patch`` applies cleanly to Mia's ``start.sh``.
  3. Mia's ``zig/patches-upstream/*.patch`` plus CATPT's serving (``9000``) and dump
     (``9001``) patches apply cleanly in lexicographical order onto upstream TensorFold
     at the exact ``TF_REF`` declared in Mia's ``scripts/config.sh``.
  4. Optional ``--build``: runs the full Docker image build (``zig/Dockerfile``) with
     the merged patch stack on hosts with Docker.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

PINNED_MIA_REPO = "https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git"
PINNED_MIA_TAG = "v1.5.0"
PINNED_MIA_COMMIT = "dc2ebf9a7098d9b75e9ce380820dc77b073b4588"
PINNED_MIA_ONE_SPARK_REPO = "https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark.git"
PINNED_MIA_ONE_SPARK_REF = "b08c3201e943558f85cfce5b90d933b53051b542"
PINNED_MIA_ONE_SPARK_COMMIT = "b08c3201e943558f85cfce5b90d933b53051b542"
CATPT_PATCH_MIN_NUMBER = 9000
START_SH_PATCH_NAME = "start-sh-lora-overlay.patch"

RECIPES: dict[str, dict[str, str]] = {
    "2x-spark": {
        "patch_subdir": "mia-1214",
        "mia_repo": PINNED_MIA_REPO,
        "mia_ref": PINNED_MIA_TAG,
        "mia_commit": PINNED_MIA_COMMIT,
    },
    "one-spark": {
        "patch_subdir": "mia-1214-one-spark",
        "mia_repo": PINNED_MIA_ONE_SPARK_REPO,
        "mia_ref": PINNED_MIA_ONE_SPARK_REF,
        "mia_commit": PINNED_MIA_ONE_SPARK_COMMIT,
    },
}

_PATCH_NUM_RE = re.compile(r"^(\d{4})-.*\.patch$")


def _run(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def _patch_number(name: str) -> int | None:
    m = _PATCH_NUM_RE.match(name)
    return int(m.group(1)) if m else None


def validate_patch_numbering(
    catpt_patch_dir: Path,
    mia_upstream_patch_names: list[str],
) -> tuple[list[Path], Path]:
    """Validate CATPT patch naming/ordering against Mia's upstream patches."""
    all_catpt = sorted(p for p in catpt_patch_dir.glob("*.patch") if p.is_file())
    start_sh_patch = catpt_patch_dir / START_SH_PATCH_NAME
    if not start_sh_patch.is_file():
        raise ValueError(f"Missing required start.sh patch: {start_sh_patch}")

    tf_patches = [p for p in all_catpt if p.name != START_SH_PATCH_NAME]
    if not tf_patches:
        raise ValueError(f"No TensorFold patches found in {catpt_patch_dir}")

    mia_names = sorted(mia_upstream_patch_names)
    mia_nums = {n for name in mia_names if (n := _patch_number(name)) is not None}
    max_mia_num = max(mia_nums) if mia_nums else -1
    max_mia_name = mia_names[-1] if mia_names else ""

    seen_catpt_nums: set[int] = set()
    for p in tf_patches:
        num = _patch_number(p.name)
        if num is None:
            raise ValueError(
                f"CATPT TensorFold patch {p.name!r} must use a 4-digit numeric prefix "
                f"(>= {CATPT_PATCH_MIN_NUMBER})"
            )
        if num < CATPT_PATCH_MIN_NUMBER:
            raise ValueError(
                f"CATPT patch {p.name!r} uses prefix {num:04d}, below reserved range "
                f"{CATPT_PATCH_MIN_NUMBER:04d}+"
            )
        if num in seen_catpt_nums:
            raise ValueError(f"Duplicate CATPT patch number {num:04d} ({p.name})")
        seen_catpt_nums.add(num)
        if num in mia_nums or p.name in mia_names:
            raise ValueError(
                f"CATPT patch {p.name!r} collides with Mia upstream patch numbering"
            )
        if num <= max_mia_num or (max_mia_name and p.name <= max_mia_name):
            raise ValueError(
                f"CATPT patch {p.name!r} does not sort strictly after Mia upstream patches "
                f"(latest upstream: {max_mia_name!r})"
            )
    return tf_patches, start_sh_patch


def parse_mia_tf_config(config_sh_text: str) -> dict[str, str]:
    """Extract TF_REPO, TF_REF, BASE_IMAGE, ZIG_VERSION, ZIG_SHA256 from Mia's scripts/config.sh."""
    wanted = ("TF_REPO", "TF_REF", "BASE_IMAGE", "ZIG_VERSION", "ZIG_SHA256")
    out: dict[str, str] = {}
    for key in wanted:
        m = re.search(
            rf'^\s*{key}="\$\{{{key}:-([^}}]+)\}}"',
            config_sh_text,
            flags=re.MULTILINE,
        )
        if m:
            out[key] = m.group(1).strip()
    if "TF_REPO" not in out or "TF_REF" not in out:
        raise ValueError("Could not parse TF_REPO and TF_REF from Mia scripts/config.sh")
    return out


def _export_git_tree(repo_dir: Path, ref: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.Popen(
        ["git", "-C", str(repo_dir), "archive", ref],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    untar = subprocess.Popen(
        ["tar", "-xf", "-", "-C", str(dest)],
        stdin=archive.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert archive.stdout is not None
    archive.stdout.close()
    _, untar_err = untar.communicate()
    _, arch_err = archive.communicate()
    if archive.returncode != 0:
        raise RuntimeError(f"git archive {ref} failed: {arch_err.decode('utf-8', 'replace')}")
    if untar.returncode != 0:
        raise RuntimeError(f"tar extract failed: {untar_err.decode('utf-8', 'replace')}")


def _prepare_mia_snapshot(
    *,
    mia_dir: Path | None,
    mia_repo: str,
    mia_ref: str,
    dest: Path,
) -> tuple[Path, str]:
    """Export clean Mia recipe files at ``mia_ref`` without modifying any existing checkout."""
    if mia_dir is not None and (mia_dir / ".git").exists():
        resolved = _run(["git", "-C", str(mia_dir), "rev-parse", f"{mia_ref}^{{commit}}"]).stdout.strip()
        _export_git_tree(mia_dir, resolved, dest)
        return dest, resolved

    if mia_dir is not None and mia_dir.is_dir():
        shutil.copytree(mia_dir, dest, dirs_exist_ok=True)
        return dest, mia_ref

    _run(["git", "init", "-q", str(dest)])
    _run(["git", "-C", str(dest), "remote", "add", "origin", mia_repo])
    _run(["git", "-C", str(dest), "fetch", "-q", "--depth", "1", "origin", mia_ref])
    _run(["git", "-C", str(dest), "checkout", "-q", "--detach", "FETCH_HEAD"])
    resolved = _run(["git", "-C", str(dest), "rev-parse", "HEAD"]).stdout.strip()
    return dest, resolved


def _prepare_tf_checkout(
    *,
    tf_dir: Path | None,
    tf_repo: str,
    tf_ref: str,
    dest: Path,
) -> Path:
    if tf_dir is not None and (tf_dir / ".git").exists():
        _export_git_tree(tf_dir, tf_ref, dest)
        _run(["git", "init", "-q", str(dest)])
        return dest

    _run(["git", "init", "-q", str(dest)])
    _run(["git", "-C", str(dest), "remote", "add", "origin", tf_repo])
    _run(["git", "-C", str(dest), "fetch", "-q", "--depth", "1", "origin", tf_ref])
    _run(["git", "-C", str(dest), "checkout", "-q", "--detach", "FETCH_HEAD"])
    head = _run(["git", "-C", str(dest), "rev-parse", "HEAD"]).stdout.strip()
    if head != tf_ref:
        raise RuntimeError(f"Expected TensorFold HEAD {tf_ref}, got {head}")
    return dest


def _apply_patch_stack(tf_checkout: Path, patches: list[Path], stage_dir: Path) -> list[str]:
    """Copy and apply patches in lexicographical order onto ``tf_checkout``."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    for p in patches:
        shutil.copy2(p, stage_dir / p.name)
    ordered = sorted(stage_dir.glob("*.patch"))
    for p in ordered:
        _run(["git", "apply", "--check", str(p)], cwd=tf_checkout)
        _run(["git", "apply", str(p)], cwd=tf_checkout)
    return [p.name for p in ordered]


def _build_docker_stack(
    *,
    mia_snap: Path,
    tf_cfg: dict[str, str],
    patch_stage_dir: Path,
    ctx_dir: Path,
    tag: str,
) -> str:
    ctx_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mia_snap / "zig" / "Dockerfile", ctx_dir / "Dockerfile")
    shutil.copytree(patch_stage_dir, ctx_dir / "patches-upstream")
    cmd = [
        "docker", "build", "-t", tag, "-f", str(ctx_dir / "Dockerfile"),
        "--build-arg", f"TF_REPO={tf_cfg['TF_REPO']}",
        "--build-arg", f"TF_REF={tf_cfg['TF_REF']}",
    ]
    for opt_key in ("BASE_IMAGE", "ZIG_VERSION", "ZIG_SHA256"):
        if opt_key in tf_cfg:
            cmd += ["--build-arg", f"{opt_key}={tf_cfg[opt_key]}"]
    cmd.append(str(ctx_dir))
    _run(cmd)
    return tag


def verify_patch_stack(
    *,
    catpt_patch_dir: Path,
    mia_dir: Path | None = None,
    mia_repo: str = PINNED_MIA_REPO,
    mia_ref: str = PINNED_MIA_TAG,
    expected_mia_commit: str | None = None,
    tf_dir: Path | None = None,
    run_docker_build: bool = False,
) -> dict[str, object]:
    """Run full patch-numbering, start.sh, serving-only, and serving+dump TensorFold verification.

    When using the default pinned recipe (``mia_ref == PINNED_MIA_TAG`` and ``mia_repo == PINNED_MIA_REPO``),
    ``expected_mia_commit`` defaults to ``PINNED_MIA_COMMIT`` and is enforced. Pass ``expected_mia_commit=""``
    or override ``mia_ref`` to test newer upstream revisions.
    """
    effective_expected_commit = expected_mia_commit
    if effective_expected_commit is None:
        if mia_ref == PINNED_MIA_TAG and mia_repo == PINNED_MIA_REPO:
            effective_expected_commit = PINNED_MIA_COMMIT
        elif mia_ref == PINNED_MIA_ONE_SPARK_REF and mia_repo == PINNED_MIA_ONE_SPARK_REPO:
            effective_expected_commit = PINNED_MIA_ONE_SPARK_COMMIT

    with tempfile.TemporaryDirectory(prefix="catpt-verify-mia-") as tmp:
        tmp_path = Path(tmp)
        mia_snap, mia_commit = _prepare_mia_snapshot(
            mia_dir=mia_dir,
            mia_repo=mia_repo,
            mia_ref=mia_ref,
            dest=tmp_path / "mia",
        )
        if effective_expected_commit and mia_commit != effective_expected_commit:
            raise RuntimeError(
                f"Mia ref {mia_ref!r} resolved to commit {mia_commit}, expected pinned commit "
                f"{effective_expected_commit}. Pass --mia-ref / --expected-mia-commit '' to test another revision."
            )

        upstream_dir = mia_snap / "zig" / "patches-upstream"
        if not upstream_dir.is_dir():
            raise ValueError(f"Missing Mia zig/patches-upstream directory in {mia_snap}")
        mia_patches = sorted(p for p in upstream_dir.glob("*.patch") if p.is_file())
        catpt_tf_patches, start_sh_patch = validate_patch_numbering(
            catpt_patch_dir,
            [p.name for p in mia_patches],
        )

        # 1. Verify start.sh overlay patch cleanly applies
        _run(["git", "apply", "--check", str(start_sh_patch)], cwd=mia_snap)
        _run(["git", "apply", str(start_sh_patch)], cwd=mia_snap)

        # 2. Fetch/prepare clean base TensorFold checkout once, then verify BOTH stacks independently:
        #    (a) serving-only (first CATPT patch, e.g. 9000-dsv41-lora-serving.patch)
        #    (b) serving + dump (all CATPT patches, e.g. 9000 + 9001)
        tf_cfg = parse_mia_tf_config((mia_snap / "scripts" / "config.sh").read_text(encoding="utf-8"))
        tf_base = _prepare_tf_checkout(
            tf_dir=tf_dir,
            tf_repo=tf_cfg["TF_REPO"],
            tf_ref=tf_cfg["TF_REF"],
            dest=tmp_path / "tensorfold-base",
        )

        serving_patches = [catpt_tf_patches[0]]
        tf_serving = tmp_path / "tensorfold-serving"
        shutil.copytree(tf_base, tf_serving)
        serving_stage = tmp_path / "patches-serving"
        serving_applied = _apply_patch_stack(tf_serving, mia_patches + serving_patches, serving_stage)

        tf_full = tmp_path / "tensorfold-full"
        full_stage = tmp_path / "patches-full"
        if len(catpt_tf_patches) > 1:
            shutil.copytree(tf_base, tf_full)
            full_applied = _apply_patch_stack(tf_full, mia_patches + catpt_tf_patches, full_stage)
        else:
            full_applied = list(serving_applied)

        # 3. Optional Docker build check for both serving-only and serving+dump stacks
        built_tags: dict[str, str] = {}
        if run_docker_build:
            built_tags["serving_only"] = _build_docker_stack(
                mia_snap=mia_snap,
                tf_cfg=tf_cfg,
                patch_stage_dir=serving_stage,
                ctx_dir=tmp_path / "docker-ctx-serving",
                tag="catpt-verify-mia-dsv41:serving-only",
            )
            if len(catpt_tf_patches) > 1:
                built_tags["serving_and_dump"] = _build_docker_stack(
                    mia_snap=mia_snap,
                    tf_cfg=tf_cfg,
                    patch_stage_dir=full_stage,
                    ctx_dir=tmp_path / "docker-ctx-full",
                    tag="catpt-verify-mia-dsv41:serving-and-dump",
                )

        return {
            "mia_ref": mia_ref,
            "mia_commit": mia_commit,
            "expected_mia_commit": effective_expected_commit or None,
            "tf_repo": tf_cfg["TF_REPO"],
            "tf_ref": tf_cfg["TF_REF"],
            "mia_patch_count": len(mia_patches),
            "serving_patches": [p.name for p in serving_patches],
            "catpt_patches": [p.name for p in catpt_tf_patches],
            "serving_only_applied": len(serving_applied),
            "serving_and_dump_applied": len(full_applied),
            "total_applied": len(full_applied),
            "start_sh_patch_ok": True,
            "docker_build_tags": built_tags,
        }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Verify CATPT Mia 1214 patch stack cleanly applies.")
    ap.add_argument(
        "--recipe",
        choices=("2x-spark", "one-spark", "all"),
        default="2x-spark",
        help="Target Mia 1214 recipe (default: 2x-spark; pass 'all' to verify both 2x-spark and one-spark)",
    )
    ap.add_argument(
        "--patch-dir",
        type=Path,
        default=None,
        help="Path to CATPT patch directory (defaults to patches/mia-1214 or patches/mia-1214-one-spark)",
    )
    ap.add_argument(
        "--mia-dir",
        type=Path,
        default=None,
        help="Optional existing local Mia 1214 checkout (read-only via git archive; single-recipe mode only)",
    )
    ap.add_argument("--mia-repo", default=None)
    ap.add_argument("--mia-ref", default=None)
    ap.add_argument(
        "--expected-mia-commit",
        default=None,
        help="Expected Mia commit SHA (defaults to pinned commit for the selected recipe; pass '' to skip)",
    )
    ap.add_argument(
        "--tf-dir",
        type=Path,
        default=None,
        help="Optional existing local TensorFold git repo containing TF_REF",
    )
    ap.add_argument(
        "--build",
        action="store_true",
        help="Also run Docker builds of zig/Dockerfile for serving-only and serving+dump stacks",
    )
    args = ap.parse_args()

    selected = ("2x-spark", "one-spark") if args.recipe == "all" else (args.recipe,)
    if args.recipe == "all" and any(v is not None for v in (args.patch_dir, args.mia_dir, args.mia_repo, args.mia_ref)):
        ap.error("--patch-dir/--mia-dir/--mia-repo/--mia-ref cannot be combined with --recipe all")

    for name in selected:
        spec = RECIPES[name]
        patch_dir = (args.patch_dir or (repo_root / "patches" / spec["patch_subdir"])).resolve()
        res = verify_patch_stack(
            catpt_patch_dir=patch_dir,
            mia_dir=args.mia_dir.resolve() if args.mia_dir else None,
            mia_repo=args.mia_repo or spec["mia_repo"],
            mia_ref=args.mia_ref or spec["mia_ref"],
            expected_mia_commit=args.expected_mia_commit,
            tf_dir=args.tf_dir.resolve() if args.tf_dir else None,
            run_docker_build=args.build,
        )
        print(
            f"OK [{name}]: Mia {res['mia_ref'][:12]} ({str(res['mia_commit'])[:12]}) + "
            f"{res['mia_patch_count']} upstream + serving-only ({res['serving_only_applied']} patches) "
            f"& full ({res['serving_and_dump_applied']} patches: {', '.join(res['catpt_patches'])}) "
            f"+ start.sh overlay applied cleanly onto {res['tf_repo']}@{str(res['tf_ref'])[:12]}"
        )


if __name__ == "__main__":
    main()
