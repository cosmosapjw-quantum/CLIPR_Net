#!/usr/bin/env python3
"""RC2 P3 backup, ephemeral HDD restore, fresh-clone, and second-host verifier.

Creates a single-scope verified ZIP backup of all Git-tracked files (including
historical and candidate wheels, source archives, NPZ data archives, RC2
evidence, and SHA256SUMS), performs a full ephemeral restore on the same HDD
backup root with 100% file count and SHA-256 verification, verifies a fresh
isolated Git clone against the source checkout and ``build_release.py``, and
probes an optional second host over SSH without mutating shipped sources or
existing release backups.

All machine-specific paths and host addresses are passed via CLI arguments so
this script and its JSON output remain free of local paths and host identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

CACHE_OR_VENV_SEGMENTS = frozenset(
    {
        "__pycache__",
        ".venv",
        "venv",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".git",
    }
)
ALLOWED_TAGS = ("v0.1.0", "v0.2.0", "v0.3.0", "v1.0.0")
REQUIRED_NPZ = (
    "studies/azopen/engine/frozen.npz",
    "studies/azopen/results/records.npz",
)
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
USER_HOST_RE = re.compile(r"\b[A-Za-z0-9._-]+@(?:\d{1,3}\.){3}\d{1,3}\b")
ABS_UNIX_HOME_RE = re.compile(r"/(?:home|media)/[^\s'\":,;]+")


def run_cmd(
    args: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        check=check,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def run_bytes(args: list[str], *, cwd: Path | None = None) -> bytes:
    return subprocess.run(
        args,
        cwd=str(cwd) if cwd is not None else None,
        check=True,
        capture_output=True,
    ).stdout


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_digest(file_hashes: dict[str, str]) -> str:
    lines = "".join(f"{file_hashes[name]}  {name}\n" for name in sorted(file_hashes))
    return sha256_bytes(lines.encode("utf-8"))


def sanitize_text(text: str, extra_redactions: list[tuple[str, str]]) -> str:
    out = text.strip()
    for literal, replacement in extra_redactions:
        if literal:
            out = out.replace(literal, replacement)
    out = USER_HOST_RE.sub("<remote-user>@<second-host>", out)
    out = IPV4_RE.sub("<second-host>", out)
    out = ABS_UNIX_HOME_RE.sub("<local-path>", out)
    return out


def tracked_files(repo: Path) -> list[str]:
    raw = run_bytes(["git", "ls-files", "-z"], cwd=repo)
    items = [entry.decode("utf-8") for entry in raw.split(b"\0") if entry]
    return sorted(items)


def git_stage_modes(repo: Path) -> dict[str, str]:
    raw = run_bytes(["git", "ls-files", "-s", "-z"], cwd=repo)
    modes: dict[str, str] = {}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        meta, path_b = entry.split(b"\t", 1)
        mode = meta.decode("ascii").split()[0]
        modes[path_b.decode("utf-8")] = mode
    return modes


def verify_file_set_hygiene(names: list[str], modes: dict[str, str]) -> dict[str, Any]:
    nested_zips: list[str] = []
    cache_entries: list[str] = []
    symlink_entries: list[str] = []
    for name in names:
        parts = Path(name).parts
        if name.lower().endswith(".zip"):
            nested_zips.append(name)
        if any(part in CACHE_OR_VENV_SEGMENTS for part in parts):
            cache_entries.append(name)
        if modes.get(name) == "120000":
            symlink_entries.append(name)
    if nested_zips:
        raise RuntimeError(f"Nested ZIP archives forbidden in backup: {nested_zips[:5]}")
    if cache_entries:
        raise RuntimeError(f"Cache or venv entries forbidden in backup: {cache_entries[:5]}")
    if symlink_entries:
        raise RuntimeError(f"Symlink entries forbidden in backup: {symlink_entries[:5]}")
    return {
        "nested_zip_count": 0,
        "cache_or_venv_entry_count": 0,
        "symlink_entry_count": 0,
    }


def classify_files(names: list[str], packages_dir: str) -> dict[str, list[str]]:
    pkg_prefix = packages_dir.rstrip("/") + "/"
    wheels = sorted(n for n in names if n.startswith("packages/v") and n.endswith(".whl"))
    sdists = sorted(n for n in names if n.startswith("packages/v") and n.endswith(".tar.gz"))
    npz = sorted(n for n in names if n.endswith(".npz"))
    rc2_pkg = sorted(n for n in names if n.startswith(pkg_prefix))
    rc2_prod = sorted(n for n in names if n.startswith("production/rc2/"))
    return {
        "wheels": wheels,
        "sdists": sdists,
        "npz": npz,
        "rc2_package_files": rc2_pkg,
        "production_rc2_files": rc2_prod,
    }


def verify_sha256sums_file(root: Path, expected_names: list[str]) -> dict[str, Any]:
    sums_path = root / "SHA256SUMS"
    if not sums_path.is_file():
        raise RuntimeError("Missing SHA256SUMS")
    lines = sums_path.read_text(encoding="utf-8").splitlines()
    listed: dict[str, str] = {}
    for line in lines:
        digest, rel = line.split("  ", 1)
        if rel in listed:
            raise RuntimeError(f"Duplicate SHA256SUMS entry: {rel}")
        listed[rel] = digest
    want = sorted(n for n in expected_names if n != "SHA256SUMS")
    if sorted(listed) != want:
        missing = sorted(set(want) - set(listed))
        extra = sorted(set(listed) - set(want))
        raise RuntimeError(f"SHA256SUMS mismatch: missing={missing[:5]} extra={extra[:5]}")
    done = run_cmd(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=root, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"sha256sum -c failed (rc={done.returncode}): {done.stderr[:400]}")
    return {
        "rc": done.returncode,
        "entries_checked": len(listed),
        "covers_all_other_tracked_files": True,
    }


def find_mount_info(target: Path) -> dict[str, Any]:
    resolved = target.resolve()
    best_mount = ""
    best_fstype = ""
    best_opts = ""
    mounts_path = Path("/proc/mounts")
    if mounts_path.is_file():
        for line in mounts_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            mnt = parts[1].replace("\\040", " ")
            if str(resolved) == mnt or str(resolved).startswith(mnt.rstrip("/") + "/") or mnt == "/":
                if len(mnt) >= len(best_mount):
                    best_mount = mnt
                    best_fstype = parts[2]
                    best_opts = parts[3]
    is_dedicated_mount = best_mount not in ("", "/")
    is_rw = "rw" in best_opts.split(",") if best_opts else False
    return {
        "mounted_on_dedicated_filesystem": is_dedicated_mount,
        "fstype": best_fstype,
        "read_write_mount": is_rw,
    }


def step1_verify_backup_root(backup_root: Path, rc1_backup_rel: str) -> dict[str, Any]:
    if not backup_root.is_dir():
        raise RuntimeError("Backup root directory does not exist")
    mount_info = find_mount_info(backup_root)
    if not mount_info["mounted_on_dedicated_filesystem"] or not mount_info["read_write_mount"]:
        raise RuntimeError(f"Backup root is not mounted read-write on a dedicated filesystem: {mount_info}")
    probe_name = ""
    with tempfile.NamedTemporaryFile(
        dir=backup_root, prefix=".tmp_rc2_write_probe_", suffix=".tmp", delete=True
    ) as fh:
        probe_name = fh.name
        fh.write(b"ok\n")
        fh.flush()
        os.fsync(fh.fileno())
    probe_removed = not Path(probe_name).exists()

    gr = run_cmd(["git", "research", "status"], check=False)
    if gr.returncode != 0:
        raise RuntimeError(f"git research status failed (rc={gr.returncode}): {gr.stderr[:400]}")
    gr_json = json.loads(gr.stdout)
    hdd = gr_json.get("hdd", {})
    root_matches = Path(hdd.get("backup_root", "")).resolve() == backup_root.resolve()
    if not hdd.get("ready") or not root_matches:
        raise RuntimeError(f"git research hdd not ready or root mismatch: ready={hdd.get('ready')} match={root_matches}")

    rc1_path = backup_root / rc1_backup_rel
    rc1_before = None
    if rc1_path.is_file():
        rc1_before = {
            "exists": True,
            "bytes": rc1_path.stat().st_size,
            "sha256": sha256_file(rc1_path),
        }

    return {
        "backup_root_label": "<hdd-backup-root>",
        "mounted": mount_info["mounted_on_dedicated_filesystem"],
        "fstype": mount_info["fstype"],
        "read_write_mount": mount_info["read_write_mount"],
        "writable_probe_ok": True,
        "writable_probe_removed": probe_removed,
        "git_research_status": {
            "rc": gr.returncode,
            "hdd_ready": bool(hdd.get("ready")),
            "backup_root_matches_cli": root_matches,
            "managed_backups": bool(hdd.get("managed_backups")),
            "available_bytes": int(hdd.get("available_bytes", 0)),
            "reserve_bytes": int(hdd.get("reserve_bytes", 0)),
            "leased_bytes": int(hdd.get("leased_bytes", 0)),
            "level": gr_json.get("level"),
        },
        "rc1_backup_before": rc1_before,
    }


def _fsync_dir(directory: Path) -> None:
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def step2_create_backup(
    repo: Path,
    backup_zip: Path,
    names: list[str],
    modes: dict[str, str],
    packages_dir: str,
    epoch: int,
) -> tuple[dict[str, Any], dict[str, str], dict[str, int]]:
    hygiene = verify_file_set_hygiene(names, modes)
    groups = classify_files(names, packages_dir)
    if "SHA256SUMS" not in names:
        raise RuntimeError("SHA256SUMS missing from tracked files")
    for req in REQUIRED_NPZ:
        if req not in names:
            raise RuntimeError(f"Required NPZ missing from tracked files: {req}")
    if not groups["wheels"] or not groups["sdists"] or not groups["rc2_package_files"] or not groups["production_rc2_files"]:
        raise RuntimeError("One or more required archive classes are empty")

    source_sums = verify_sha256sums_file(repo, names)
    backup_zip.parent.mkdir(parents=True, exist_ok=True)

    # Fixed UTC timestamp from commit epoch keeps archive metadata deterministic.
    tm = time.gmtime(epoch)
    zip_dt = (max(1980, tm.tm_year), tm.tm_mon, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec)

    file_hashes: dict[str, str] = {}
    file_sizes: dict[str, int] = {}
    fd, stage_name = tempfile.mkstemp(
        dir=backup_zip.parent, prefix=".latest.zip.tmp.", suffix=".part"
    )
    os.close(fd)
    stage_path = Path(stage_name)
    try:
        with zipfile.ZipFile(
            stage_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
            allowZip64=True,
        ) as zf:
            for rel in names:
                src = repo / rel
                if not src.is_file() or src.is_symlink():
                    raise RuntimeError(f"Source entry is not a regular file: {rel}")
                data = src.read_bytes()
                file_hashes[rel] = sha256_bytes(data)
                file_sizes[rel] = len(data)
                is_exec = modes.get(rel) == "100755" or bool(src.stat().st_mode & stat.S_IXUSR)
                info = zipfile.ZipInfo(filename=rel, date_time=zip_dt)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = (0o100755 if is_exec else 0o100644) << 16
                zf.writestr(info, data)
        with stage_path.open("r+b") as raw:
            raw.flush()
            os.fsync(raw.fileno())
        with zipfile.ZipFile(stage_path, mode="r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"CRC check failed for staged ZIP member: {bad}")
            zip_names = sorted(zf.namelist())
            if zip_names != names:
                raise RuntimeError("Staged ZIP member list does not match tracked files")
        os.chmod(stage_path, 0o644)
        os.replace(stage_path, backup_zip)
        _fsync_dir(backup_zip.parent)
    finally:
        if stage_path.exists():
            stage_path.unlink()

    zip_sha = sha256_file(backup_zip)
    zip_bytes = backup_zip.stat().st_size
    key_paths = sorted(
        set(groups["wheels"])
        | set(groups["sdists"])
        | set(groups["npz"])
        | set(groups["rc2_package_files"])
        | {"SHA256SUMS"}
    )
    key_digests = {rel: {"sha256": file_hashes[rel], "bytes": file_sizes[rel]} for rel in key_paths}
    info_dict = {
        "backup_archive_label": "<hdd-backup-root>/research-backups/clipr-net-rc2/latest.zip",
        "sha256": zip_sha,
        "bytes": zip_bytes,
        "total_files": len(names),
        "total_uncompressed_bytes": sum(file_sizes.values()),
        "source_date_epoch": epoch,
        "manifest_sha256": manifest_digest(file_hashes),
        "atomic_staged_write_and_os_replace": True,
        "crc_testzip_ok": True,
        "source_root_sha256sums": source_sums,
        "hygiene": hygiene,
        "counts": {
            "wheels": len(groups["wheels"]),
            "sdists": len(groups["sdists"]),
            "npz": len(groups["npz"]),
            "rc2_package_files": len(groups["rc2_package_files"]),
            "production_rc2_files": len(groups["production_rc2_files"]),
            "has_root_sha256sums": True,
        },
        "key_file_digests": key_digests,
    }
    return info_dict, file_hashes, file_sizes


def _safe_extract_zip(archive: Path, dest: Path) -> int:
    dest_resolved = dest.resolve()
    extracted = 0
    with zipfile.ZipFile(archive, mode="r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC error before restore: {bad}")
        for info in zf.infolist():
            member_path = Path(info.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe ZIP member path: {info.filename}")
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == stat.S_IFLNK:
                raise RuntimeError(f"Symlink ZIP member forbidden: {info.filename}")
            target = (dest_resolved / member_path).resolve()
            if not target.is_relative_to(dest_resolved):
                raise RuntimeError(f"ZIP extraction escaped destination: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            perm = (info.external_attr >> 16) & 0o777
            if perm:
                os.chmod(target, perm)
            extracted += 1
    return extracted


def _compare_tree_against_hashes(
    root: Path,
    expected_hashes: dict[str, str],
    expected_sizes: dict[str, int],
    packages_dir: str,
) -> dict[str, Any]:
    actual_files = sorted(
        str(p.relative_to(root).as_posix())
        for p in root.rglob("*")
        if (p.is_file() or p.is_symlink()) and ".git" not in p.relative_to(root).parts
    )
    expected_names = sorted(expected_hashes)
    missing = sorted(set(expected_names) - set(actual_files))
    extra = sorted(set(actual_files) - set(expected_names))
    mismatched: list[str] = []
    for rel in sorted(set(expected_names) & set(actual_files)):
        path = root / rel
        if path.is_symlink() or not path.is_file():
            mismatched.append(rel)
            continue
        if path.stat().st_size != expected_sizes[rel] or sha256_file(path) != expected_hashes[rel]:
            mismatched.append(rel)
    if missing or extra or mismatched:
        raise RuntimeError(
            f"Tree mismatch: missing={missing[:5]} extra={extra[:5]} mismatched={mismatched[:5]}"
        )
    groups = classify_files(expected_names, packages_dir)
    sums = verify_sha256sums_file(root, expected_names)
    return {
        "expected_file_count": len(expected_names),
        "actual_file_count": len(actual_files),
        "missing_files": missing,
        "extra_files": extra,
        "mismatched_files": mismatched,
        "manifest_sha256": manifest_digest(expected_hashes),
        "wheels_verified": len(groups["wheels"]),
        "sdists_verified": len(groups["sdists"]),
        "npz_verified": len(groups["npz"]),
        "rc2_package_files_verified": len(groups["rc2_package_files"]),
        "production_rc2_files_verified": len(groups["production_rc2_files"]),
        "root_sha256sums": sums,
    }


def step3_ephemeral_restore(
    backup_root: Path,
    backup_zip: Path,
    expected_zip_sha: str,
    expected_hashes: dict[str, str],
    expected_sizes: dict[str, int],
    packages_dir: str,
) -> dict[str, Any]:
    restore_dir = Path(tempfile.mkdtemp(prefix=".tmp_rc2_restore_", dir=backup_root))
    separate = (
        restore_dir.resolve() != backup_zip.parent.resolve()
        and not restore_dir.resolve().is_relative_to(backup_zip.parent.resolve())
        and not backup_zip.parent.resolve().is_relative_to(restore_dir.resolve())
    )
    if not separate:
        shutil.rmtree(restore_dir, ignore_errors=False)
        raise RuntimeError("Ephemeral restore dir overlaps persistent backup dir")
    extracted = 0
    cmp_res: dict[str, Any] = {}
    try:
        extracted = _safe_extract_zip(backup_zip, restore_dir)
        cmp_res = _compare_tree_against_hashes(restore_dir, expected_hashes, expected_sizes, packages_dir)
    finally:
        if restore_dir.exists():
            shutil.rmtree(restore_dir, ignore_errors=False)
    deleted = not restore_dir.exists()
    zip_sha_after = sha256_file(backup_zip) if backup_zip.is_file() else ""
    intact = zip_sha_after == expected_zip_sha
    if not deleted or not intact:
        raise RuntimeError(f"Post-restore check failed: deleted={deleted} intact={intact}")
    return {
        "restore_dir_label": "<hdd-backup-root>/.tmp_rc2_restore_*",
        "persistent_backup_separate_from_ephemeral_restore": separate,
        "extracted_member_count": extracted,
        **cmp_res,
        "ephemeral_dir_deleted": deleted,
        "persistent_backup_intact_after_cleanup": intact,
        "persistent_backup_sha256_after": zip_sha_after,
    }


def _clean_build_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env.pop("PYTHONPATH", None)
    return env


def step4_fresh_clone(
    remote_url: str,
    branch: str,
    clone_dir: Path,
    source_head: str,
    source_tree: str,
    expected_hashes: dict[str, str],
    expected_sizes: dict[str, int],
    packages_dir: str,
    python_exe: str,
) -> dict[str, Any]:
    if clone_dir.exists():
        raise RuntimeError(f"Fresh clone directory already exists: {clone_dir}")
    created = False
    try:
        run_cmd(["git", "clone", "--branch", branch, remote_url, str(clone_dir)])
        created = True
        clone_head = run_cmd(["git", "rev-parse", "HEAD"], cwd=clone_dir).stdout.strip()
        clone_tree = run_cmd(["git", "rev-parse", "HEAD^{tree}"], cwd=clone_dir).stdout.strip()
        status_out = run_cmd(["git", "status", "--porcelain"], cwd=clone_dir).stdout.strip()
        if clone_head != source_head:
            raise RuntimeError(f"Clone HEAD mismatch: clone={clone_head} source={source_head}")
        if clone_tree != source_tree:
            raise RuntimeError(f"Clone tree mismatch: clone={clone_tree} source={source_tree}")
        if status_out:
            raise RuntimeError(f"Fresh clone is not clean: {status_out[:200]}")
        cmp_res = _compare_tree_against_hashes(clone_dir, expected_hashes, expected_sizes, packages_dir)
        verify_proc = run_cmd(
            [python_exe, "-B", "tools/build_release.py", "--verify", packages_dir],
            cwd=clone_dir,
            env=_clean_build_env(),
            check=False,
        )
        if verify_proc.returncode != 0:
            raise RuntimeError(
                f"build_release.py --verify failed (rc={verify_proc.returncode}): "
                f"{verify_proc.stderr[-600:]} {verify_proc.stdout[-600:]}"
            )
        verify_json = json.loads(verify_proc.stdout)
        compared = verify_json.get("compared", {})
        all_bytes = all(bool(v.get("bytes")) for v in compared.values()) and len(compared) == 2
        all_members = all(bool(v.get("members")) for v in compared.values()) and len(compared) == 2
        if not all_members:
            raise RuntimeError(f"build_release.py --verify member mismatch: {compared}")
    finally:
        if created and clone_dir.exists():
            shutil.rmtree(clone_dir, ignore_errors=False)
    deleted = not clone_dir.exists()
    return {
        "remote_url": remote_url,
        "branch": branch,
        "clone_dir_label": "<clone-dir>",
        "head_commit": clone_head,
        "tree_sha": clone_tree,
        "head_matches_source": clone_head == source_head,
        "tree_matches_source": clone_tree == source_tree,
        "clean_worktree": status_out == "",
        **cmp_res,
        "build_release_verify": {
            "rc": verify_proc.returncode,
            "commit": verify_json.get("commit"),
            "version": verify_json.get("version"),
            "python": verify_json.get("python"),
            "setuptools": verify_json.get("setuptools"),
            "zlib": verify_json.get("zlib"),
            "modules": verify_json.get("modules"),
            "source_files": verify_json.get("source_files"),
            "verified": verify_json.get("verified"),
            "all_bytes_match": all_bytes,
            "all_members_match": all_members,
            "compared": compared,
        },
        "clone_dir_deleted": deleted,
    }


def step5_second_host_ssh(
    ssh_target: str | None,
    ssh_timeout: int,
    remote_url: str,
    branch: str,
    source_head: str,
    source_tree: str,
    packages_dir: str,
    extra_redactions: list[tuple[str, str]],
) -> dict[str, Any]:
    resume_commands = [
        f"ssh -o BatchMode=yes -o ConnectTimeout={ssh_timeout} <remote-user>@<second-host> 'hostname && uname -a'",
        "ssh <remote-user>@<second-host> 'set -euo pipefail; tmp=$(mktemp -d /tmp/rc2_p3_debian_XXXXXX); "
        "trap \"rm -rf $tmp\" EXIT; "
        f"git clone --branch {shlex.quote(branch)} {shlex.quote(remote_url)} \"$tmp/repo\"; "
        "cd \"$tmp/repo\"; "
        f"test \"$(git rev-parse HEAD)\" = {source_head}; "
        f"test \"$(git rev-parse HEAD^{{tree}})\" = {source_tree}; "
        "sha256sum -c --quiet SHA256SUMS; "
        f"python3 -B tools/build_release.py --verify {shlex.quote(packages_dir)}'",
        "scp <hdd-backup-root>/research-backups/clipr-net-rc2/latest.zip <remote-user>@<second-host>:<remote-restore-dir>/latest.zip",
        "ssh <remote-user>@<second-host> 'set -euo pipefail; tmp=$(mktemp -d /tmp/rc2_p3_zip_XXXXXX); "
        "trap \"rm -rf $tmp\" EXIT; "
        "python3 -m zipfile -e <remote-restore-dir>/latest.zip \"$tmp\"; "
        "cd \"$tmp\"; sha256sum -c --quiet SHA256SUMS'",
    ]
    if not ssh_target:
        return {
            "target_label": "<remote-user>@<second-host>",
            "ssh_timeout_seconds": ssh_timeout,
            "debian_reachable": False,
            "debian_restore_verified": False,
            "ssh_exit_code": None,
            "ssh_error": "no ssh target supplied",
            "remote_check": None,
            "ready_to_run_resume_commands": resume_commands,
        }
    probe = run_cmd(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={ssh_timeout}",
            ssh_target,
            "hostname && uname -a",
        ],
        check=False,
        timeout=ssh_timeout + 15,
    )
    if probe.returncode != 0:
        raw_err = (probe.stderr or probe.stdout or "").strip()
        return {
            "target_label": "<remote-user>@<second-host>",
            "ssh_timeout_seconds": ssh_timeout,
            "debian_reachable": False,
            "debian_restore_verified": False,
            "ssh_exit_code": probe.returncode,
            "ssh_error": sanitize_text(raw_err, extra_redactions),
            "remote_check": None,
            "ready_to_run_resume_commands": resume_commands,
        }
    remote_script = (
        "set -euo pipefail; "
        "tmp=$(mktemp -d /tmp/rc2_p3_debian_XXXXXX); "
        "trap 'rm -rf \"$tmp\"' EXIT; "
        f"git clone --branch {shlex.quote(branch)} {shlex.quote(remote_url)} \"$tmp/repo\" >/dev/null 2>&1; "
        "cd \"$tmp/repo\"; "
        "h=$(git rev-parse HEAD); t=$(git rev-parse 'HEAD^{tree}'); "
        f"test \"$h\" = {shlex.quote(source_head)}; "
        f"test \"$t\" = {shlex.quote(source_tree)}; "
        "sha256sum -c --quiet SHA256SUMS; "
        f"python3 -B tools/build_release.py --verify {shlex.quote(packages_dir)}"
    )
    rem = run_cmd(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={ssh_timeout}",
            ssh_target,
            remote_script,
        ],
        check=False,
        timeout=300,
    )
    verified = rem.returncode == 0
    return {
        "target_label": "<remote-user>@<second-host>",
        "ssh_timeout_seconds": ssh_timeout,
        "debian_reachable": True,
        "debian_restore_verified": verified,
        "ssh_exit_code": probe.returncode,
        "ssh_error": None if verified else sanitize_text((rem.stderr or rem.stdout)[-800:], extra_redactions),
        "remote_check": {
            "remote_rc": rem.returncode,
            "verify_stdout": sanitize_text(rem.stdout[-1200:], extra_redactions) if verified else None,
        },
        "ready_to_run_resume_commands": [] if verified else resume_commands,
    }


def check_preservation_and_defaults(
    repo: Path,
    commit_a: str,
    names: list[str],
    python_exe: str,
    backup_root: Path,
    rc1_backup_rel: str,
    rc1_before: dict[str, Any] | None,
) -> dict[str, Any]:
    diff_raw = run_cmd(["git", "diff", "--name-only", f"{commit_a}..HEAD"], cwd=repo).stdout.splitlines()
    diff_after_a = sorted(p for p in diff_raw if p)

    # Import sources() directly from tools/build_release.py without mutating it.
    code = (
        "import importlib.util, json, sys\n"
        "from pathlib import Path\n"
        "spec = importlib.util.spec_from_file_location('br', 'tools/build_release.py')\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "names = json.loads(sys.stdin.read())\n"
        "src = sorted(m.sources(names))\n"
        "print(json.dumps(src))\n"
    )
    shipped = json.loads(
        subprocess.run(
            [python_exe, "-B", "-c", code],
            cwd=str(repo),
            input=json.dumps(names),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    overlap = sorted(set(diff_after_a) & set(shipped))
    if overlap:
        raise RuntimeError(f"Shipped sources modified after commit A: {overlap}")

    tags = sorted(p for p in run_cmd(["git", "tag", "-l"], cwd=repo).stdout.splitlines() if p)
    unauthorized = sorted(set(tags) - set(ALLOWED_TAGS))
    if unauthorized:
        raise RuntimeError(f"Unauthorized tags present: {unauthorized}")

    env = _clean_build_env()
    env["PYTHONPATH"] = f"{repo / 'src'}:{repo}"
    defaults_code = (
        "import inspect, json\n"
        "from clipr_net import policies, quartz_cpu, release\n"
        "sig = inspect.signature(quartz_cpu.QuartzCpuController.__init__)\n"
        "info = release.describe()\n"
        "ns = '\\n'.join(info['not_supported']).lower()\n"
        "print(json.dumps({\n"
        "  'policies_default': policies.DEFAULT,\n"
        "  'default_style': policies.DEFAULT_STYLE,\n"
        "  'quartz_cpu_default_mode': quartz_cpu.DEFAULT_AUTHORITY_MODE,\n"
        "  'quartz_cpu_init_default': sig.parameters['mode'].default,\n"
        "  'active_default_off': ('observe_only' in ns and 'cpu_plus_gpu' in ns),\n"
        "  'cpu_plus_gpu_default_off': ('off by default' in ns and 'cpu_plus_gpu' in ns),\n"
        "}))\n"
    )
    defaults = json.loads(
        run_cmd([python_exe, "-B", "-c", defaults_code], cwd=repo, env=env).stdout
    )
    if (
        defaults["policies_default"] != "direct"
        or defaults["default_style"] != "mlp"
        or defaults["quartz_cpu_default_mode"] != "observe_only"
        or defaults["quartz_cpu_init_default"] != "observe_only"
        or not defaults["active_default_off"]
        or not defaults["cpu_plus_gpu_default_off"]
    ):
        raise RuntimeError(f"Locked defaults violated: {defaults}")

    rc1_path = backup_root / rc1_backup_rel
    rc1_unchanged = True
    rc1_after = None
    if rc1_before is not None:
        rc1_after = {
            "exists": rc1_path.is_file(),
            "bytes": rc1_path.stat().st_size if rc1_path.is_file() else None,
            "sha256": sha256_file(rc1_path) if rc1_path.is_file() else None,
        }
        rc1_unchanged = rc1_after == rc1_before
        if not rc1_unchanged:
            raise RuntimeError("Existing rc1 backup was unexpectedly modified")

    leftover_tmp = sorted(p.name for p in Path("/tmp").glob("clipr-*"))
    leftover_restore = sorted(p.name for p in backup_root.glob(".tmp_rc2_restore_*"))
    if leftover_restore:
        raise RuntimeError(f"Leftover ephemeral restore directories: {leftover_restore}")

    return {
        "commit_a": commit_a,
        "build_release_sources_total": len(shipped),
        "shipped_diff_after_commit_a_overlap": overlap,
        "shipped_diff_after_commit_a_empty": True,
        "tags": tags,
        "unauthorized_tags": unauthorized,
        "locked_defaults": defaults,
        "rc1_backup_after": rc1_after,
        "rc1_backup_unchanged": rc1_unchanged,
        "leftover_tmp_clipr_entries": len(leftover_tmp),
        "leftover_hdd_ephemeral_restore_dirs": len(leftover_restore),
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        with tmp_path.open("r+b") as raw:
            raw.flush()
            os.fsync(raw.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", help="Repository root (defaults to git toplevel)")
    parser.add_argument("--backup-root", required=True, help="Mounted HDD backup root directory")
    parser.add_argument(
        "--backup-relpath",
        default="research-backups/clipr-net-rc2/latest.zip",
        help="Persistent backup ZIP relative to --backup-root",
    )
    parser.add_argument(
        "--rc1-backup-relpath",
        default="research-backups/clipr-net/latest.zip",
        help="Existing rc1 backup ZIP to audit read-only for non-modification",
    )
    parser.add_argument(
        "--remote-url",
        default="https://github.com/cosmosapjw-quantum/CLIPR_Net.git",
        help="Git remote URL for fresh clone verification",
    )
    parser.add_argument("--branch", default="repair/v1.3.0rc2")
    parser.add_argument("--clone-dir", default="/tmp/rc2_p3_clone")
    parser.add_argument("--ssh-target", help="Optional user@host for second-host restore verification")
    parser.add_argument("--ssh-timeout", type=int, default=5)
    parser.add_argument("--packages-dir", default="packages/v1.3.0rc2")
    parser.add_argument("--commit-a", default="8cf3272495a707581d8a671c3f573e711c1c09e3")
    parser.add_argument("--out", default="production/rc2/validation/P3/restore.json")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--redact",
        action="append",
        default=[],
        help="Extra literal string to redact to <redacted> in persisted output",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    opts = parse_args(argv)
    if opts.repo:
        repo = Path(opts.repo).resolve()
    else:
        repo = Path(run_cmd(["git", "rev-parse", "--show-toplevel"]).stdout.strip()).resolve()
    backup_root = Path(opts.backup_root).resolve()
    backup_zip = (backup_root / opts.backup_relpath).resolve()
    rc1_zip = (backup_root / opts.rc1_backup_relpath).resolve()
    if backup_zip == rc1_zip:
        raise RuntimeError("Refusing to overwrite rc1 backup archive")
    if not backup_zip.is_relative_to(backup_root):
        raise RuntimeError("Persistent backup path must stay inside --backup-root")

    dirty_tracked = run_cmd(["git", "diff", "--name-only"], cwd=repo).stdout.strip()
    dirty_staged = run_cmd(["git", "diff", "--cached", "--name-only"], cwd=repo).stdout.strip()
    if dirty_tracked or dirty_staged:
        raise RuntimeError(f"Tracked files modified or staged: {dirty_tracked} {dirty_staged}")

    source_head = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo).stdout.strip()
    source_tree = run_cmd(["git", "rev-parse", "HEAD^{tree}"], cwd=repo).stdout.strip()
    epoch = int(run_cmd(["git", "log", "-1", "--format=%ct", source_head], cwd=repo).stdout.strip())
    names = tracked_files(repo)
    modes = git_stage_modes(repo)

    extra_redactions: list[tuple[str, str]] = [
        (str(backup_root), "<hdd-backup-root>"),
        (str(repo), "<repo-root>"),
        (opts.clone_dir, "<clone-dir>"),
    ]
    if opts.ssh_target:
        extra_redactions.append((opts.ssh_target, "<remote-user>@<second-host>"))
        if "@" in opts.ssh_target:
            user, host = opts.ssh_target.split("@", 1)
            extra_redactions.append((user, "<remote-user>"))
            extra_redactions.append((host, "<second-host>"))
    for lit in opts.redact:
        extra_redactions.append((lit, "<redacted>"))

    s1 = step1_verify_backup_root(backup_root, opts.rc1_backup_relpath)
    s2, file_hashes, file_sizes = step2_create_backup(
        repo, backup_zip, names, modes, opts.packages_dir, epoch
    )
    s3 = step3_ephemeral_restore(
        backup_root, backup_zip, s2["sha256"], file_hashes, file_sizes, opts.packages_dir
    )
    s4 = step4_fresh_clone(
        opts.remote_url,
        opts.branch,
        Path(opts.clone_dir),
        source_head,
        source_tree,
        file_hashes,
        file_sizes,
        opts.packages_dir,
        opts.python,
    )
    s5 = step5_second_host_ssh(
        opts.ssh_target,
        opts.ssh_timeout,
        opts.remote_url,
        opts.branch,
        source_head,
        source_tree,
        opts.packages_dir,
        extra_redactions,
    )
    preservation = check_preservation_and_defaults(
        repo,
        opts.commit_a,
        names,
        opts.python,
        backup_root,
        opts.rc1_backup_relpath,
        s1.get("rc1_backup_before"),
    )

    report: dict[str, Any] = {
        "schema": "clipr-rc2-p3-restore/1",
        "node": "P3",
        "version": "1.3.0rc2",
        "publication": "held_before_tag",
        "backup_source_commit": source_head,
        "backup_source_tree": source_tree,
        "branch": opts.branch,
        "remote_url": opts.remote_url,
        "commit_a": opts.commit_a,
        "workstation_backup_verified": True,
        "workstation_ephemeral_restore_verified": True,
        "fresh_clone_verified": True,
        "debian_reachable": bool(s5["debian_reachable"]),
        "debian_restore_verified": bool(s5["debian_restore_verified"]),
        "second_host_note": (
            "Second-host Debian restore verification passed."
            if s5["debian_restore_verified"]
            else "Workstation HDD backup, ephemeral restore, and fresh clone passed; "
            "second-host Debian SSH probe failed so debian_restore_verified=false "
            "and ready-to-run resume commands are recorded."
        ),
        "step1_backup_root": s1,
        "step2_persistent_backup": s2,
        "step3_ephemeral_restore": s3,
        "step4_fresh_clone": s4,
        "step5_debian_second_host": s5,
        "preservation_and_defaults": preservation,
    }
    out_path = Path(opts.out)
    if not out_path.is_absolute():
        out_path = repo / out_path
    write_json_atomic(out_path, report)
    print(
        json.dumps(
            {
                "out": str(out_path),
                "out_sha256": sha256_file(out_path),
                "backup_source_commit": source_head,
                "backup_zip_sha256": s2["sha256"],
                "backup_zip_bytes": s2["bytes"],
                "total_files": s2["total_files"],
                "manifest_sha256": s2["manifest_sha256"],
                "workstation_backup_verified": True,
                "workstation_ephemeral_restore_verified": True,
                "fresh_clone_verified": True,
                "debian_reachable": report["debian_reachable"],
                "debian_restore_verified": report["debian_restore_verified"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
