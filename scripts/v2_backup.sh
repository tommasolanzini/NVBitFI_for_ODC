#!/bin/bash
# Backup of the v2 campaigns to ~/thesis/backups (logs/ is not in git). Run by
# run_v2_full.py at the end of every session, and by hand.
#   - the pilot (read only, reused by the full campaign): once, logs-pilot-v2-2026-11-25.tar.zst
#   - the full campaign root, with the frozen tool builds (<root>/bin) that the sessions
#     install and config/baseline.json: logs-full-v2-<time>.tar.zst; the last KEEP are kept
# The archive is written to a temporary name and renamed only after a check: bin/ and the
# baseline are in it, and the archived builds have the hashes of the baseline.
#
#   scripts/v2_backup.sh [full root]
set -euo pipefail
cd "$(dirname "$0")/.."
FULL=${1:-logs/full-v2-2026-11-27}
PILOT=logs/pilot-v2-2026-11-25
DEST=${V2_BACKUP_DIR:-$HOME/thesis/backups}
KEEP=2
mkdir -p "$DEST"
if [ ! -f "$DEST/logs-pilot-v2-2026-11-25.tar.zst" ]; then
	tar --zstd -cf "$DEST/logs-pilot-v2-2026-11-25.tar.zst.tmp" -C logs "$(basename $PILOT)"
	mv "$DEST/logs-pilot-v2-2026-11-25.tar.zst.tmp" "$DEST/logs-pilot-v2-2026-11-25.tar.zst"
	echo "pilot: $DEST/logs-pilot-v2-2026-11-25.tar.zst"
fi
name=$(basename "$FULL")
out="$DEST/logs-${name%-*-*-*}-$(date +%Y%m%d-%H%M%S).tar.zst"
trap 'rm -f -- "$out.tmp"' ERR # no partial archive left behind
tar --zstd -cf "$out.tmp" -C "$(dirname "$FULL")" "$name"
# check: frozen builds and baseline in the archive, same hashes as the baseline
if [ -f "$FULL/config/baseline.json" ]; then
	tmp=$(mktemp -d)
	tar --zstd -xf "$out.tmp" -C "$tmp" "$name/bin" "$name/config/baseline.json"
	python3 - "$tmp/$name" <<'PY'
import glob, hashlib, json, os, sys
root = sys.argv[1]
base = json.load(open(root + "/config/baseline.json"))["files"]
want = {os.path.basename(k): v for k, v in base.items() if "/bin/" in k}
got = {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in glob.glob(root + "/bin/*.so")}
bad = sorted(k for k in set(want) | set(got) if want.get(k) != got.get(k))
if not want or bad:
    sys.exit("backup check failed: %s differ from the baseline (or are missing)" % (bad or "no frozen build"))
print("backup check: %d frozen builds, hashes as the baseline" % len(got))
PY
	rm -rf "$tmp"
fi
mv "$out.tmp" "$out"
ls -1t "$DEST"/logs-${name%-*-*-*}-2*.tar.zst | tail -n +$((KEEP + 1)) | xargs -r rm --
echo "full: $out ($(du -h "$out" | cut -f1))"
