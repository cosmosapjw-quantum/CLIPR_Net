#!/usr/bin/env python3
"""Build the wheel and the source distribution of one commit, reproducibly.

    python tools/build_release.py [COMMIT] [--out DIR] [--setuptools VERSION]
    python tools/build_release.py --verify DIR

The tree of COMMIT (default ``HEAD``) is exported with ``git archive`` and built
in a scratch directory, so nothing outside Git can enter an artifact. The time
of the commit is ``SOURCE_DATE_EPOCH``. For new builds wheel member modes are fixed to regular 0644.
Legacy builds retain their historical creation mask. The source distribution is written again with the same members and
bytes but with fixed times, owners, modes and gzip header. The build runs in the
interpreter that runs this script: its zlib does the compression, so it is part
of the result and is recorded. The same commit, setuptools and zlib give the
same two files. With another zlib the members are still equal byte for byte,
and this script checks them against the exported tree either way.

``BUILD.json`` beside the two files names the commit and the tools. ``--verify``
builds that commit again in a scratch directory and compares: ``bytes`` says
whether the files are identical, ``members`` whether every member has the same
name, bytes, time and mode. Exit status 1 when the members differ.

The result is printed as JSON. Nothing is written when a check fails.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
import zlib
from pathlib import Path

SETUPTOOLS = "84.2.1"  # the Generator line of the wheel carries it, so it is part of the bytes


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True).stdout


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(repo, commit, target):
    """The tracked tree of ``commit`` under ``target``."""
    archive = git("archive", "--format=tar", commit, cwd=repo)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")


def build(tree, scratch, setuptools, env):
    constraint = scratch / "constraints.txt"
    constraint.write_text(f"setuptools=={setuptools}\n")
    dist = scratch / "dist"
    if shutil.which("uv"):
        # Without --python, uv may choose another interpreter, and with it another zlib.
        command = ["uv", "build", "--sdist", "--wheel", "--python", sys.executable,
                   "--build-constraints", str(constraint), "--out-dir", str(dist), str(tree)]
    else:  # needs the package ``build``
        command = [sys.executable, "-m", "build", "--sdist", "--wheel", "--outdir", str(dist), str(tree)]
        env = {**env, "PIP_CONSTRAINT": str(constraint)}
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(done.stdout[-2000:] + done.stderr[-4000:])
    (wheel,), (sdist,) = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
    return wheel, sdist


def normalize_wheel(path):
    """The pure Python distribution contains no executable payload."""
    target = path.with_suffix(".normalized")
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(target, "w") as dest:
        for item in source.infolist():
            data = source.read(item)
            item.create_system = 3
            item.external_attr = (0o40755 if item.is_dir() else 0o100644) << 16
            dest.writestr(item, data)
    target.replace(path)


def normalize(sdist, epoch):
    """Write a source distribution again with fixed times, owners, modes and gzip header."""
    with tarfile.open(sdist) as tar:
        members = [(member, tar.extractfile(member).read() if member.isfile() else None) for member in tar]
    assert all(member.isfile() or member.isdir() for member, _ in members), "only files and directories"
    plain = io.BytesIO()
    with tarfile.open(fileobj=plain, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for member, data in sorted(members, key=lambda pair: pair[0].name):
            info = tarfile.TarInfo(member.name)
            info.type = member.type
            info.size = member.size
            info.mtime = epoch
            info.mode = 0o755 if member.isdir() else 0o644
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    with open(sdist, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=epoch, compresslevel=9) as packed:
            packed.write(plain.getvalue())


def sources(paths):
    """The paths, among those of a tree, that the source distribution has to hold."""
    single = {"LICENSE", "README.md", "CHANGELOG.md", "MANIFEST.in", "pyproject.toml"}
    rules = (("src/clipr_net/", ".py"), ("tests/", ".py"), ("docs/", ".md"), ("examples/", ".py"))
    return {p for p in paths if p in single or any(p.startswith(a) and p.endswith(b) for a, b in rules)}


def check(tree, paths, wheel, sdist, version):
    """Every shipped source file is the file of the tree, and nothing else is shipped.

    ``paths`` are the tracked files of the tree, relative to it."""
    tree, wanted = Path(tree), sources(paths)
    package = sorted(p[len("src/clipr_net/"):] for p in wanted if p.startswith("src/clipr_net/"))
    info = f"clipr_net-{version}.dist-info"
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert sorted(n.split("/", 1)[1] for n in names if n.startswith("clipr_net/")) == package, names
        for name in package:
            assert archive.read(f"clipr_net/{name}") == (tree / "src" / "clipr_net" / name).read_bytes(), name
        assert {n.split("/")[0] for n in names} == {"clipr_net", info}, names
        metadata = archive.read(f"{info}/METADATA").decode()
        assert f"\nVersion: {version}\n" in metadata and "\nRequires-Dist: numpy" in metadata
        entry = archive.read(f"{info}/entry_points.txt").decode().split()
        assert entry == ["[console_scripts]", "clipr", "=", "clipr_net.cli:main"], entry
        generator = archive.read(f"{info}/WHEEL").decode().split("Generator: ")[1].split("\n")[0]
    root = f"clipr_net-{version}/"
    generated = ("PKG-INFO", "setup.cfg", "src/clipr_net.egg-info/")
    shipped = set()
    with tarfile.open(sdist) as tar:
        for member in tar:
            assert member.name == root[:-1] or member.name.startswith(root), member.name
            relative = member.name[len(root):]
            if not member.isfile() or relative.startswith(generated):
                continue
            assert tar.extractfile(member).read() == (tree / relative).read_bytes(), relative
            shipped.add(relative)
    assert shipped == wanted, (sorted(shipped - wanted), sorted(wanted - shipped))
    return len(package), len(shipped), generator


def members(path):
    """Name, time, mode and SHA-256 of every member of a wheel or a source distribution."""
    if str(path).endswith(".whl"):
        with zipfile.ZipFile(path) as archive:
            return [(i.filename, i.date_time, i.external_attr, hashlib.sha256(archive.read(i)).hexdigest())
                    for i in archive.infolist()]
    with tarfile.open(path) as tar:
        return [(m.name, m.mtime, m.mode, m.type, m.uid, m.gid, m.uname, m.gname,
                 hashlib.sha256(tar.extractfile(m).read()).hexdigest() if m.isfile() else None) for m in tar]


def make(repo, commit, setuptools, scratch):
    """Build ``commit`` under ``scratch``. Returns the two paths and a description."""
    commit = git("rev-parse", f"{commit}^{{commit}}", cwd=repo).decode().strip()
    epoch = int(git("log", "-1", "--format=%ct", commit, cwd=repo))
    tree = scratch / "tree"
    tree.mkdir()
    export(repo, commit, tree)
    version = next(line.split('"')[1] for line in (tree / "pyproject.toml").read_text().splitlines()
                   if line.startswith("version = "))
    env = {**os.environ, "SOURCE_DATE_EPOCH": str(epoch), "PYTHONHASHSEED": "0", "TZ": "UTC", "LC_ALL": "C"}
    wheel, sdist = build(tree, scratch, setuptools, env)
    # Preserve the verify path for pre-change historical archives.
    if "def normalize_wheel(" in (tree / "tools/build_release.py").read_text():
        normalize_wheel(wheel)
    normalize(sdist, epoch)
    paths = [str(path.relative_to(tree)) for path in tree.rglob("*") if path.is_file()]
    modules, shipped, generator = check(tree, paths, wheel, sdist, version)
    assert generator == f"setuptools ({setuptools})", generator
    about = dict(commit=commit, source_date_epoch=epoch, version=version, setuptools=setuptools,
                 python=platform.python_version(), zlib=zlib.ZLIB_RUNTIME_VERSION, modules=modules,
                 source_files=shipped)
    if shutil.which("uv"):
        about["uv"] = subprocess.run(["uv", "--version"], capture_output=True, text=True).stdout.strip()
    return wheel, sdist, about


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("commit", nargs="?", default="HEAD")
    parser.add_argument("--out", help="directory for the two files, SHA256SUMS and BUILD.json; "
                                      "default packages/v<version>")
    parser.add_argument("--setuptools", default=SETUPTOOLS)
    parser.add_argument("--verify", metavar="DIR", help="build the commit named in DIR/BUILD.json again and compare")
    opts = parser.parse_args(argv)
    repo = Path(git("rev-parse", "--show-toplevel", cwd=Path(__file__).resolve().parent).decode().strip())
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        if opts.verify:
            kept = Path(opts.verify)
            record = json.loads((kept / "BUILD.json").read_text())
            if record["zlib"] != zlib.ZLIB_RUNTIME_VERSION:
                print(f"note: built with zlib {record['zlib']}, this interpreter has {zlib.ZLIB_RUNTIME_VERSION}; "
                      "expect equal members, not equal files", file=sys.stderr)
            wheel, sdist, about = make(repo, record["commit"], record["setuptools"], scratch)
            compared = {}
            for path in (wheel, sdist):
                assert sha256(kept / path.name) == record["files"][path.name]["sha256"], path.name
                compared[path.name] = dict(bytes=path.read_bytes() == (kept / path.name).read_bytes(),
                                           members=members(path) == members(kept / path.name))
            print(json.dumps(dict(about, verified=str(kept), compared=compared), indent=1))
            return 0 if all(entry["members"] for entry in compared.values()) else 1
        wheel, sdist, about = make(repo, opts.commit, opts.setuptools, scratch)
        out = Path(opts.out) if opts.out else repo / "packages" / f"v{about['version']}"
        out.mkdir(parents=True, exist_ok=True)
        files = {}
        for path in (wheel, sdist):
            shutil.copyfile(path, out / path.name)
            files[path.name] = dict(sha256=sha256(out / path.name), bytes=(out / path.name).stat().st_size)
        (out / "SHA256SUMS").write_text("".join(f"{files[name]['sha256']}  {name}\n" for name in sorted(files)))
        about["files"] = files
        (out / "BUILD.json").write_text(json.dumps(about, indent=1) + "\n")
    print(json.dumps(dict(about, out=str(out)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
