#!/usr/bin/env bash
# Clean-install check of the release files for one Python and PyTorch combination.
#
#   bash tools/install_check.sh LABEL PYTHON TORCH NUMPY [OUT]
#   bash tools/install_check.sh a310 3.10 2.2.2 1.26.4
#   bash tools/install_check.sh d313 3.13 latest latest
#
# A new environment gets the wheel with NumPy and PyTorch and nothing else. The script then runs the
# commands, the examples and, with pytest added, the tests of the source distribution against the
# installed copy. Last it installs the source distribution itself into a second environment. Needs uv.
# Writes OUT/LABEL/log.txt (default OUT: .tmp/install, which Git ignores) and exits 0 only when every
# step ended with the expected status.
set -uo pipefail
label=$1 py=$2 torch=$3 numpy=$4
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/pyproject.toml")
pk=$root/packages/v$version
base=${5:-$root/.tmp/install}/$label
[ -e "$base" ] && { echo "exists: $base" >&2; exit 2; }
mkdir -p "$base/work" "$base/sdist"
export UV_NO_PROGRESS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
exec >"$base/log.txt" 2>&1
bad=0
step() {  # step NAME EXPECTED_STATUS OUTPUT_FILE COMMAND...; standard error goes to OUTPUT_FILE.err
  local name=$1 want=$2 out=$3 rc
  shift 3
  "$@" >"$out" 2>"$out.err"
  rc=$?
  echo "$name rc=$rc"
  [ "$rc" -eq "$want" ] || { bad=1; tail -5 "$out.err"; }
}
echo "START $(date -u +%FT%TZ) label=$label python=$py torch=$torch numpy=$numpy version=$version"
(cd "$pk" && sha256sum -c SHA256SUMS) || bad=1
tspec=torch; [ "$torch" != latest ] && tspec="torch==$torch"
nspec=numpy; [ "$numpy" != latest ] && nspec="numpy==$numpy"
cd "$base/work" || exit 2
uv venv -q --python "$py" "$base/venv"
step install 0 install.txt uv pip install -q --python "$base/venv/bin/python" "$pk/clipr_net-$version-py3-none-any.whl" "$tspec" "$nspec"
P=$base/venv/bin/python C=$base/venv/bin/clipr
"$P" - <<'PY' || bad=1
import importlib.metadata as m, importlib.util as u, json, platform
import clipr_net
absent = {name: u.find_spec(name) is None for name in ("scipy", "matplotlib", "pytest")}
print("VERSIONS", json.dumps(dict(python=platform.python_version(), clipr_net=m.version("clipr-net"),
                                  torch=m.version("torch"), numpy=m.version("numpy"), absent=absent)))
assert all(absent.values()) and "site-packages" in clipr_net.__file__, clipr_net.__file__
PY
step info 0 info.json "$C" info
step check 0 check.txt "$C" check
tail -1 check.txt
step stream 0 stream.json "$C" stream --blocks 2 --seed 9200 --tables
step research 0 guard.json "$C" stream --policy guard --blocks 2 --seed 9200 --research --tables
step refused 2 refused.txt "$C" stream --policy guard --blocks 1
[ -s refused.txt ] && { echo "a refused request wrote output"; bad=1; }
step legacy 0 legacy.json "$C" reuse --mode direct --steps 2 --seed 8701
"$P" - <<'PY' || bad=1
import json
s, g = json.load(open("stream.json")), json.load(open("guard.json"))
print("STREAM", json.dumps(dict(default=[s["policy"], s["style"], s["research"], s["hits"], s["decisions"][:16]],
                                research=[g["policy"], g["research"], g["hits"], g["decisions"][:16]],
                                fallbacks=[len(s["fallbacks"]), len(g["fallbacks"])])))
PY
tar -xzf "$pk/clipr_net-$version.tar.gz" -C "$base/sdist"
src=$base/sdist/clipr_net-$version
for example in "$src"/examples/*.py; do
  step "example $(basename "$example")" 0 "$(basename "$example").txt" "$P" "$example"
done
step pytest-install 0 pytest_install.txt uv pip install -q --python "$P" "pytest>=8,<10"
cd "$src" || exit 2
step pytest 0 "$base/work/pytest.txt" "$P" -m pytest -q -p no:cacheprovider
tail -1 "$base/work/pytest.txt"
cd "$base/work" || exit 2
# The source distribution itself, built and installed into a second environment.
uv venv -q --python "$py" "$base/venv-sdist"
step sdist-install 0 sdist_install.txt uv pip install -q --python "$base/venv-sdist/bin/python" "$pk/clipr_net-$version.tar.gz" "$tspec" "$nspec"
step sdist-check 0 sdist_check.txt "$base/venv-sdist/bin/clipr" check
tail -1 sdist_check.txt
echo "END $(date -u +%FT%TZ) $([ $bad -eq 0 ] && echo PASSED || echo FAILED)"
exit $bad
