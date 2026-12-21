#!/usr/bin/env bash
# Rewrite SHA256SUMS: one line for every tracked file except the list itself.
# Stage new files first; the list follows the index. tests/test_release_artifacts.py checks the result.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git ls-files -z | grep -zvx 'SHA256SUMS' | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS.new
mv SHA256SUMS.new SHA256SUMS
wc -l <SHA256SUMS
