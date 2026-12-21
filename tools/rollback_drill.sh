#!/usr/bin/env bash
# Rollback drill: the current release, back to the previous one with the documented command, and forward again.
#
#   bash tools/rollback_drill.sh [OUT]     # default OUT: .tmp/install (ignored by Git); needs uv
#   PINS="torch==2.11.0 numpy==2.4.4" bash tools/rollback_drill.sh     # with chosen dependency versions
#
# Checks: the step back leaves no module of the newer release; a legacy command gives the same tables, hits
# and diagnostics under both releases (measured times aside); the newer commands are gone after the step back
# and work again, with the same output, after the step forward. Writes OUT/rollback/log.txt.
set -uo pipefail
previous=0.3.0
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/pyproject.toml")
new=$root/packages/v$version/clipr_net-$version-py3-none-any.whl
old=$root/packages/v$previous/clipr_net-$previous-py3-none-any.whl
base=${1:-$root/.tmp/install}/rollback
[ -e "$base" ] && { echo "exists: $base" >&2; exit 2; }
mkdir -p "$base/work"
cd "$base/work" || exit 2
export UV_NO_PROGRESS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
exec >"$base/log.txt" 2>&1
bad=0
expect() { local name=$1 want=$2 got=$3; echo "$name: $got"; [ "$got" = "$want" ] || { echo "  expected: $want"; bad=1; }; }
echo "START $(date -u +%FT%TZ) $version -> $previous -> $version"
uv venv -q --seed --python 3.12 "$base/venv"
P=$base/venv/bin/python C=$base/venv/bin/clipr
# shellcheck disable=SC2086  # PINS is a list of requirements
uv pip install -q --python "$P" "$new" ${PINS:-} || bad=1
legacy() { "$C" reuse --mode reuse --kind mixed --steps 2 --seed 8501 >"$1" || bad=1; }
installed() { "$P" -c 'import clipr_net; print(clipr_net.__version__)'; }

expect "A version" "$version" "$(installed)"
legacy legacy_new.json
"$C" stream --blocks 2 --seed 9200 --tables >stream_before.json || bad=1

# The documented way back.
"$P" -m pip install -q --force-reinstall --no-deps "$old" || bad=1
expect "B version" "$previous" "$(installed)"
expect "B modules of $version left" "[]" "$("$P" -c "
import importlib.util as u
print([m for m in ('stream', 'board', 'ledger', 'contract', 'quartz', 'policies') if u.find_spec('clipr_net.' + m)])")"
legacy legacy_old.json
expect "B legacy command, times aside" "identical" "$("$P" - <<'PY'
import json
def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in ("seconds", "head_us")}
    return [strip(v) for v in o] if isinstance(o, list) else o
a, b = (strip(json.load(open(name))) for name in ("legacy_new.json", "legacy_old.json"))
print("identical" if a == b and len(a["rows"]) == 16 else "different")
PY
)"
"$C" stream --blocks 1 >/dev/null 2>stream_old.err
expect "B newer command status" "2" "$?"

# Forward again.
"$P" -m pip install -q --force-reinstall --no-deps "$new" || bad=1
expect "C version" "$version" "$(installed)"
"$C" check >check.txt 2>check.err
expect "C check status" "0" "$?"
tail -1 check.txt
"$C" stream --blocks 2 --seed 9200 --tables >stream_after.json || bad=1
expect "C stream output after the round trip" "identical" "$(cmp -s stream_before.json stream_after.json && echo identical || echo different)"
echo "END $(date -u +%FT%TZ) $([ $bad -eq 0 ] && echo PASSED || echo FAILED)"
exit $bad
