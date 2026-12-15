#!/usr/bin/env bash
# Run on flash: make a tarball of the repo (tracked files of HEAD only) for hosts that cannot reach GitHub.
#   bash deploy/h100/pack.sh [OUT.tgz]      then:  rsync -avP OUT.tgz user@h100:   and on the H100:
#   tar xzf claspr_src.tgz && bash claspr/deploy/h100/setup.sh
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
OUT="${1:-$HOME/claspr_src.tgz}"
git -C "$CLASPR_ROOT" archive --prefix=claspr/ -o "$OUT" HEAD
ls -l "$OUT"
sha256sum "$OUT"
echo "copy:  rsync -avP $OUT USER@H100_HOST:"
