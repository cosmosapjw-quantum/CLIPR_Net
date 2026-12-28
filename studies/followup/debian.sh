#!/usr/bin/env bash
# Reproduce on Debian 13 x86_64 using only temporary tools and a pinned source.
# Print a JSON record to stdout. Reconstruct the exact backup from Git objects.
# The comparison digest below was also measured separately on the workstation.
# This is an ephemeral recovery test. It does not verify SSH or create a backup.
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE PYTHONPATH
scratch=$(mktemp -d /tmp/clipr-rc2-check.XXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"
export PATH="$PWD/bin:$PATH" TMPDIR="$PWD" UV_CACHE_DIR="$PWD/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/python" UV_PYTHON_BIN_DIR="$PWD/bin" UV_TOOL_BIN_DIR="$PWD/bin"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 GIT_TERMINAL_PROMPT=0
(
git init -q repo
cd repo
git fetch -q --no-tags --depth=50 https://github.com/cosmosapjw-quantum/CLIPR_Net.git d4a14c1b1947af5613708a7f0bcf86627a2fd847
git -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = d4a14c1b1947af5613708a7f0bcf86627a2fd847
test "$(git rev-parse HEAD^{tree})" = 826495f005ad81edf3a9a4d7f45e4ae1db718273
sha256sum -c --quiet SHA256SUMS
) >&2
(
mkdir -p bin
python3 - <<'PY'
import json, urllib.request as req, hashlib,zipfile,io,pathlib
j=json.load(req.urlopen("https://pypi.org/pypi/uv/0.13.14/json",timeout=30))
f,=[f for f in j['urls'] if f['filename'].endswith('x86_64.whl') and 'manylinux' in f['filename']]
wheel=req.urlopen(f['url'],timeout=60).read()
assert hashlib.sha256(wheel).hexdigest()==f['digests']['sha256']=='85c4e2d5f0523ada5960ac12795462083e0b5a28a32498637563704d7bff4632'
z=zipfile.ZipFile(io.BytesIO(wheel))
i,=[i for i in z.namelist() if i.endswith('/scripts/uv')]
p=pathlib.Path("bin/uv")
p.write_bytes(z.read(i));p.chmod(0o700)
print(f['filename'],f['digests']['sha256'])
PY
uv --version
uv python install --no-bin 3.12.13
P=$(uv python find --managed-python 3.12.13)
"$P" -c 'import sys,zlib;print(sys.version,zlib.ZLIB_RUNTIME_VERSION)'
P=$(uv python find --managed-python 3.12.13)
cd repo
for mode in 002 022 077; do
    (umask "$mode"; "$P" -B tools/build_release.py --verify packages/v1.3.0rc2 > "../$mode.json")
    grep -E '"bytes"|"members"' "../$mode.json"
done
) >&2
cd repo
P=$(uv python find --managed-python 3.12.13)
python3 -B tools/check_rc2_plan.py >../plan.json
python3 -B tools/check_rc2_pilots.py >../replay.json
"$P" -B - <<'PY'
import io, zipfile, hashlib, json, os, time, subprocess, tarfile, platform, sys, zlib
from pathlib import Path
def git(*args):
    return subprocess.check_output(['git', *args])
def sha(x):
    return hashlib.sha256(x).hexdigest()
def checked(root, reference):
    names=sorted(git('ls-tree','--name-only','-r','-z',reference).decode().rstrip('\0').split('\0'))
    files={n:sha((root/n).read_bytes()) for n in names}
    assert len(files)==len(names)
    line=sorted(f'{files[n]}  {n}' for n in names if n!='SHA256SUMS')
    assert sorted((root/'SHA256SUMS').read_text().splitlines())==line
    allfiles=[i for i in root.rglob('*') if i.is_file() and '.git' not in i.parts]
    assert len(allfiles)==len(files)
    return dict(commit=reference,tree=git('rev-parse',reference+'^{tree}').decode().strip(),
                tracked=len(files),covered=len(line),manifest_hash=files['SHA256SUMS'],
                all_file_list_sha256=sha(''.join(f'{files[n]}  {n}\n' for n in names).encode()),
                wheels=sum(n.endswith('.whl') for n in names),sdists=sum(n.endswith('.tar.gz') for n in names),
                npz=sum(n.endswith('.npz') for n in names))
info=dict(host_os=platform.freedesktop_os_release()['PRETTY_NAME'],machine=platform.machine(),
          python=platform.python_version(),zlib=zlib.ZLIB_RUNTIME_VERSION,
          uv_wheel_digest='85c4e2d5f0523ada5960ac12795462083e0b5a28a32498637563704d7bff4632')
assert info['python']=='3.12.13' and info['zlib']=='1.3.2'
head=git('rev-parse','HEAD').decode().strip()
info['snapshot']=checked(Path('.'),head)
assert not git('status','--porcelain')
info['dag_as_archived']=json.loads(Path('../plan.json').read_text())
replay=json.loads(Path('../replay.json').read_text())
assert replay==json.loads(Path('production/rc2/review.json').read_text())['independent_replay']
info['pilot_replay_matches']=True
info['pilot_replay_sha256']=sha(Path('../replay.json').read_bytes())
pkg=Path('packages/v1.3.0rc2')
record=json.loads((pkg/'BUILD.json').read_text())
assert record['commit']=='57c5cf95479345f3bedc09e1db4f53dd1164d90e'
assert record['version']=='1.3.0rc2'
for name,r in record['files'].items():
    assert sha((pkg/name).read_bytes())==r['sha256']
info['package']=record
info['masks']={}
for mask in ('002','022','077'):
    r=json.loads(Path('../'+mask+'.json').read_text())
    assert all(r[k]==v for k,v in record.items() if k!='files')
    assert set(r['compared'])==set(record['files'])
    assert all(v==dict(bytes=True,members=True) for v in r['compared'].values())
    info['masks'][mask]=r['compared']
restore=json.loads(Path('production/rc2/validation/P3/restore.json').read_text())
ref=restore['backup_source_commit']
assert ref=='09ab17764492b7a0ea4e7f2f806f32fe91f70c6d'
b=restore['step2_persistent_backup']
epoch=int(git('log','-1','--format=%ct',ref))
assert epoch==b['source_date_epoch']
with tarfile.open(fileobj=io.BytesIO(git('archive','--format=tar',ref))) as a:
    blobs={m.name:(m.mode & 0o100,a.extractfile(m).read()) for m in a if m.isfile()}
# Verify that Git archive extraction had no export substitutions or omissions.
objects=git('ls-tree','-r','-z',ref).rstrip(b'\0').split(b'\0')
expected={}
for entry in objects:
    desc,name=entry.split(b'\t',1)
    mode,kind,oid=desc.split()
    assert kind==b'blob' and mode in (b'100755',b'100644')
    expected[name.decode()]=(mode==b'100755',oid)
assert blobs.keys()==expected.keys()
payload=b''.join(expected[n][1]+b'\n' for n in sorted(expected))
batch=io.BytesIO(subprocess.check_output(['git','cat-file','--batch'],input=payload))
for name in sorted(expected):
    obj,kind,size=batch.readline().split()
    assert kind==b'blob' and obj==expected[name][1]
    assert bool(blobs[name][0])==expected[name][0]
    assert batch.read(int(size))==blobs[name][1] and batch.read(1)==b'\n'
assert batch.read()==b''
archive=Path('../reconstructed.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as w:
    for name,(ex,data) in sorted(blobs.items()):
        it=zipfile.ZipInfo(name,time.gmtime(epoch)[:6])
        it.create_system=3
        it.compress_type=zipfile.ZIP_DEFLATED
        it.external_attr=(0o100755 if ex else 0o100644)<<16
        w.writestr(it,data)
s=sha(archive.read_bytes())
assert s==b['sha256']=='2ef26f8159706dc0547804388684348d5ace304f1c80f0f2b1526b444ae28f2e',s
restored=Path('../restored')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(blobs)==b['total_files']
    z.extractall(restored)
for n,(_,raw) in blobs.items():
    assert (restored/n).read_bytes()==raw
info['restoration']=checked(restored,ref)
assert info['restoration']['tree']==restore['backup_source_tree']
assert info['restoration']['all_file_list_sha256']==b['manifest_sha256']
assert all((restored/pkg/n).read_bytes()==(pkg/n).read_bytes() for n in record['files'])
info['restoration'].update(archive_sha256=s,bytes=archive.stat().st_size,crc_ok=True,
    direct_git_blob_comparison_mismatches=0,
    workstation_zip_digest_reported_separately=s,workstation_digest_matches=True,
    mode='Temporary reconstruction from pinned backup-source Git data; digest equals the P3 ZIP record. The physical disk and transfer path were not tested here.',
    durable_copy_created=False,original_ssh_path_tested=False)
print(json.dumps(info,indent=2,sort_keys=True))
PY
