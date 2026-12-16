#!/bin/bash
# Run on the Pi after the laptop updates C:\WreneyeShare\wreneye_sync
set -e
SRC=/mnt/share/wreneye_sync
DST="$HOME/Wreneye"
if [ ! -d "$SRC/wreneye" ]; then
  echo "Missing $SRC/wreneye — is the share mounted?"
  exit 1
fi
mkdir -p "$DST"
if command -v rsync >/dev/null 2>&1; then
  rsync -a --delete "$SRC/wreneye/" "$DST/wreneye/"
else
  rm -rf "$DST/wreneye"
  cp -a "$SRC/wreneye" "$DST/wreneye"
fi
cp "$SRC/wreneye.toml" "$DST/wreneye.toml"
if [ -d "$SRC/scripts" ]; then
  mkdir -p "$DST/scripts"
  cp -a "$SRC/scripts/." "$DST/scripts/"
fi
echo "Synced to $DST — restart: bash scripts/pi_session.sh"
echo "  (LIVE+arm :8765, clips TCP :8767, share optional)"
