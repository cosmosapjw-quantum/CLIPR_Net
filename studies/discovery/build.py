"""Reproducible reference build. Run with setuptools 84.2.1, packaging 26.4 from the checkout."""
import os
import tempfile
import sys
import gzip
import tarfile
import shutil
import subprocess
import hashlib
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2] / 'extensions' / 'discovery'
epoch = 1798416000


def build(path, dest, kind):
    code = "from setuptools import build_meta;build_meta.build_%s(%r)" % (kind, str(dest))
    subprocess.run([sys.executable, '-c', code], cwd=path, check=True)


def main(dest):
    os.umask(0o022)
    os.environ['SOURCE_DATE_EPOCH']=str(epoch)
    os.environ['PYTHONHASHSEED']='0'
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError("use an empty destination")
    with tempfile.TemporaryDirectory() as sub:
        work=Path(sub)
        src=work/'source'
        shutil.copytree(root,src,ignore=shutil.ignore_patterns('build','dist','__pycache__','*.egg-info','.pytest_cache'))
        for p in src.rglob("*"):
            if p.is_file():
                p.chmod(0o644)
        build(src,work,'sdist')
        build(src,dest,'wheel')
        s=next(work.glob('*.tar.gz'))
        with tarfile.open(s,'r:gz') as original, (dest/s.name).open('wb') as f:
            with gzip.GzipFile(filename='', mode='wb', fileobj=f,mtime=epoch) as gz, tarfile.open(fileobj=gz,mode='w|') as out:
                for info in sorted(original.getmembers(),key=lambda x:x.name):
                    if not (info.isfile() or info.isdir()) or '..' in Path(info.name).parts or Path(info.name).is_absolute():
                        raise ValueError("invalid member")
                    payload=original.extractfile(info) if info.isfile() else None
                    info.mtime=epoch
                    info.pax_headers={}
                    info.uid=info.gid=0
                    info.uname=info.gname=''
                    info.mode=0o644 if info.isfile() else 0o755
                    out.addfile(info,payload)
        with tarfile.open(dest/s.name) as source:
            assert any(t.endswith('/LICENSE') for t in source.getnames())
            assert any(t.endswith('/tests/test_discovery.py') for t in source.getnames())
            source.extractall(work/'unpacked',filter='data')
        build(next((work/'unpacked').iterdir()),work,'wheel')
        w=next(dest.glob('*.whl'))
        with zipfile.ZipFile(w) as archive:
            names=archive.namelist()
            assert archive.testzip() is None and any(t.endswith('/LICENSE') for t in names)
            assert set(t for t in names if t.endswith('.py'))==set('clipr_discovery/'+p.name for p in (root/'src/clipr_discovery').glob('*.py'))
        assert w.read_bytes()==(work/w.name).read_bytes()
        for f in sorted(dest.iterdir()):
            print(hashlib.sha256(f.read_bytes()).hexdigest(),f.name)
        print('wheel-from-sdist byte match')


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
