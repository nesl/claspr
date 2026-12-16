#!/bin/bash
# Archive Orin-only datasets to flash with sha256 verification (read-only on the Orin except /tmp manifests).
#   archive_from_orin.sh NAME ORIN_BASEDIR REL_PATH...     -> /mnt/ssd/claspr/archive/orin/NAME/ + MANIFEST.sha256 (+ verify log)
set -eu
NAME=$1; BASE=$2; shift 2; . "$(dirname "$0")/../localenv.sh"; O=$ORIN_SSH; D=/mnt/ssd/claspr/archive/orin/$NAME
mkdir -p $D
# manifest computed on the Orin (source side), then copy, then verify on flash against it
ssh $O "cd $BASE && for p in $*; do find \$p -type f -print0; done | xargs -0 sha256sum > /tmp/MANIFEST_$NAME.sha256 && wc -l < /tmp/MANIFEST_$NAME.sha256"
scp -q $O:/tmp/MANIFEST_$NAME.sha256 $D/MANIFEST.sha256
ssh $O "rm -f /tmp/MANIFEST_$NAME.sha256"
for p in "$@"; do rsync -a --relative $O:"$BASE/./$p" $D/; done
( cd $D && sha256sum -c --quiet MANIFEST.sha256 > VERIFY.log 2>&1 && echo "VERIFIED $(wc -l < MANIFEST.sha256) files" | tee -a VERIFY.log || { echo "VERIFY FAILED"; tail -5 VERIFY.log; exit 1; } )
echo "$NAME bytes=$(du -sb $D --exclude=MANIFEST.sha256 --exclude=VERIFY.log | cut -f1) files=$(wc -l < $D/MANIFEST.sha256) manifest_sha256=$(sha256sum $D/MANIFEST.sha256 | cut -d' ' -f1)"
