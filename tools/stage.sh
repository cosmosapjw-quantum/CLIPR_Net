#!/usr/bin/env bash
# Run in a clean clone. Use an explicit path list to avoid committing unrelated files.
set -euo pipefail
name=$1
shift
[[ $name =~ ^[a-zA-Z0-9._-]+$ && $# -gt 0 ]]
mkdir -p .saves
git add -- "$@"
git -c user.name="CLIPR reproducibility" -c user.email="research@localhost" commit -q -m "$name"
git bundle create ".saves/$name.bundle" --all >/dev/null
git bundle verify ".saves/$name.bundle" >.saves/check 2>&1
sha256sum ".saves/$name.bundle" >>.saves/ledger
git log -1 --oneline
