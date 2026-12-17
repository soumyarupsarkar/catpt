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
PINNED_MIA_TAG = "v1.4.2"
PINNED_MIA_COMMIT = "e3eaf5b8cb457a5b75f7026ab5e35ddb33951dc6"
CATPT_PATCH_MIN_NUMBER = 9000
START_SH_PATCH_NAME = "start-sh-lora-overlay.patch"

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


def verify_patch_stack(
    *,
    catpt_patch_dir: Path,
    mia_dir: Path | None = None,
    mia_repo: str = PINNED_MIA_REPO,
    mia_ref: str = PINNED_MIA_TAG,
    tf_dir: Path | None = None,
    run_docker_build: bool = False,
) -> dict[str, object]:
    """Run full patch-numbering, start.sh, and TensorFold git-apply verification."""
    with tempfile.TemporaryDirectory(prefix="catpt-verify-mia-") as tmp:
        tmp_path = Path(tmp)
        mia_snap, mia_commit = _prepare_mia_snapshot(
            mia_dir=mia_dir,
            mia_repo=mia_repo,
            mia_ref=mia_ref,
            dest=tmp_path / "mia",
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

        # 2. Verify all Mia upstream patches + CATPT patches apply cleanly in lexicographical order
        tf_cfg = parse_mia_tf_config((mia_snap / "scripts" / "config.sh").read_text(encoding="utf-8"))
        tf_checkout = _prepare_tf_checkout(
            tf_dir=tf_dir,
            tf_repo=tf_cfg["TF_REPO"],
            tf_ref=tf_cfg["TF_REF"],
            dest=tmp_path / "tensorfold",
        )

        merged_dir = tmp_path / "merged-patches"
        merged_dir.mkdir(parents=True, exist_ok=True)
        for p in mia_patches + catpt_tf_patches:
            shutil.copy2(p, merged_dir / p.name)
        ordered = sorted(merged_dir.glob("*.patch"))
        for p in ordered:
            _run(["git", "apply", "--check", str(p)], cwd=tf_checkout)
            _run(["git", "apply", str(p)], cwd=tf_checkout)

        # 3. Optional Docker build check
        built_tag: str | None = None
        if run_docker_build:
            ctx = tmp_path / "docker-ctx"
            ctx.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mia_snap / "zig" / "Dockerfile", ctx / "Dockerfile")
            shutil.copytree(merged_dir, ctx / "patches-upstream")
            built_tag = "catpt-verify-mia-dsv41:test"
            cmd = [
                "docker", "build", "-t", built_tag, "-f", str(ctx / "Dockerfile"),
                "--build-arg", f"TF_REPO={tf_cfg['TF_REPO']}",
                "--build-arg", f"TF_REF={tf_cfg['TF_REF']}",
            ]
            for opt_key in ("BASE_IMAGE", "ZIG_VERSION", "ZIG_SHA256"):
                if opt_key in tf_cfg:
                    cmd += ["--build-arg", f"{opt_key}={tf_cfg[opt_key]}"]
            cmd.append(str(ctx))
            _run(cmd)

        return {
            "mia_ref": mia_ref,
            "mia_commit": mia_commit,
            "tf_repo": tf_cfg["TF_REPO"],
            "tf_ref": tf_cfg["TF_REF"],
            "mia_patch_count": len(mia_patches),
            "catpt_patches": [p.name for p in catpt_tf_patches],
            "total_applied": len(ordered),
            "start_sh_patch_ok": True,
            "docker_build_tag": built_tag,
        }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Verify CATPT Mia 1214 patch stack cleanly applies.")
    ap.add_argument(
        "--patch-dir",
        type=Path,
        default=repo_root / "patches" / "mia-1214",
        help="Path to CATPT patches/mia-1214 directory",
    )
    ap.add_argument(
        "--mia-dir",
        type=Path,
        default=None,
        help="Optional existing local Mia 1214 checkout (read-only via git archive)",
    )
    ap.add_argument("--mia-repo", default=PINNED_MIA_REPO)
    ap.add_argument("--mia-ref", default=PINNED_MIA_TAG)
    ap.add_argument(
        "--tf-dir",
        type=Path,
        default=None,
        help="Optional existing local TensorFold git repo containing TF_REF",
    )
    ap.add_argument(
        "--build",
        action="store_true",
        help="Also run Docker build of zig/Dockerfile with merged patches",
    )
    args = ap.parse_args()

    res = verify_patch_stack(
        catpt_patch_dir=args.patch_dir.resolve(),
        mia_dir=args.mia_dir.resolve() if args.mia_dir else None,
        mia_repo=args.mia_repo,
        mia_ref=args.mia_ref,
        tf_dir=args.tf_dir.resolve() if args.tf_dir else None,
        run_docker_build=args.build,
    )
    print(
        f"OK: Mia {res['mia_ref']} ({str(res['mia_commit'])[:12]}) + "
        f"{res['mia_patch_count']} upstream + {len(res['catpt_patches'])} CATPT "
        f"({', '.join(res['catpt_patches'])}) + start.sh overlay applied cleanly onto "
        f"{res['tf_repo']}@{str(res['tf_ref'])[:12]}"
    )


if __name__ == "__main__":
    main()
