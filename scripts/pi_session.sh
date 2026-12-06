#!/bin/bash
# Run on the Pi after every reboot (once Ethernet + laptop share are up).
#
#   bash scripts/pi_session.sh
#   bash scripts/pi_session.sh --left 0 --right 2
#
set -euo pipefail

SHARE_UNC="//192.168.137.1/HawkeyeShare"
MOUNT="/mnt/share"
CRED="/etc/hawkeye-smb.cred"
HAWKEYE_DIR="${HAWKEYE_DIR:-$HOME/Hawkeye}"
LEFT="${LEFT:-0}"
RIGHT="${RIGHT:-2}"
PREVIEW_FPS="${PREVIEW_FPS:-15}"

# Optional: bash scripts/pi_session.sh --left 0 --right 2 --preview-fps 15
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --left) LEFT="$2"; shift 2 ;;
    --right) RIGHT="$2"; shift 2 ;;
    --preview-fps) PREVIEW_FPS="$2"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

if [[ ! -d "$HAWKEYE_DIR" ]]; then
  echo "Missing $HAWKEYE_DIR"
  exit 1
fi
cd "$HAWKEYE_DIR"

if [[ ! -f "$CRED" ]]; then
  echo "Missing $CRED — one-time setup:"
  echo "  printf '%s\\n' 'username=hawkeye' 'password=SharePass123!' 'domain=JAMES_LAPTOP' |"
  echo "    sudo tee $CRED && sudo chmod 600 $CRED"
  exit 1
fi

sudo mkdir -p "$MOUNT"
if ! mountpoint -q "$MOUNT"; then
  echo "Mounting Windows share → $MOUNT …"
  sudo mount -t cifs "$SHARE_UNC" "$MOUNT" \
    -o "credentials=$CRED,uid=$(id -u),gid=$(id -g),file_mode=0666,dir_mode=0777,vers=3.0,sec=ntlmssp"
else
  echo "Share already mounted at $MOUNT"
fi

ls "$MOUNT" >/dev/null
echo "Share OK: $(ls -1 "$MOUNT" | tr '\n' ' ')"

if [[ -f "$MOUNT/hawkeye_sync/apply_on_pi.sh" ]]; then
  echo "Syncing code from laptop share …"
  bash "$MOUNT/hawkeye_sync/apply_on_pi.sh" || true
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo
echo "LIVE = TCP :8765 (Ethernet)"
echo "Clips + DETECT_ON + preview_stream.json = $MOUNT/pi_events (share files)"
echo
exec python -m hawkeye.edge \
  --out "$MOUNT/pi_events" \
  --left "$LEFT" \
  --right "$RIGHT" \
  --preview-fps "$PREVIEW_FPS" \
  "${EXTRA[@]}"
