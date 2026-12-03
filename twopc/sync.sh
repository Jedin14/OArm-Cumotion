#!/usr/bin/env bash
# ON THE MAIN PC: keep this PC's workspace and beast's the same, always (twopc/GUIDE.md, part 3).
#
# Every SYNC_EVERY seconds: beast -> here, then here -> beast, with rsync -au:
#   - a file changed on one PC is copied to the other; when both changed it, the newer one wins
#   - nothing is ever deleted (a file deleted on one PC comes back from the other: delete it on both)
#   - skipped: twopc/rsync-exclude.txt (Python envs, builds, each PC's own settings, .git, outputs)
# Git is not touched: stable updates are committed and pushed from beast only.
#
#   twopc/sync.sh                # run in a terminal (Ctrl-C stops)
#   twopc/sync.sh --check        # list what one round would copy, copy nothing
#   twopc/sync.sh --once         # one round
#   twopc/sync.sh --install      # always: a user service that starts at login (no sudo)
#   twopc/sync.sh --status | --log | --uninstall
#
# Settings (optional, in twopc/brain.env): SYNC_HOST=mr@beast.local  SYNC_PATH=workspaces/isaac_ros-dev
# (the path on beast, from its home)  SYNC_EVERY=10
set -o pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WS="$(cd "${DIR}/.." && pwd)"
[[ -f "${DIR}/brain.env" ]] && { set -a; source "${DIR}/brain.env"; set +a; }
HOST="${SYNC_HOST:-mr@beast.local}"
RPATH="${SYNC_PATH:-workspaces/isaac_ros-dev}"
EVERY="${SYNC_EVERY:-10}"
EXCLUDE="${DIR}/rsync-exclude.txt"
UNIT=twopc-sync.service
UNIT_FILE="${HOME}/.config/systemd/user/${UNIT}"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=2
     -o ControlMaster=auto -o "ControlPath=${HOME}/.ssh/cm-twopc-%r@%h:%p" -o ControlPersist=10m)

say() { echo "$(date '+%H:%M:%S') $*"; }

if [[ -f "${DIR}/robot.env" ]]; then
    echo "twopc/robot.env is here: this is the USB PC (beast). Run twopc/sync.sh on the main PC." >&2
    exit 2
fi
[[ -f "${EXCLUDE}" ]] || { echo "missing ${EXCLUDE}" >&2; exit 2; }

ssh_ok() {
    if ! "${SSH[@]}" "${HOST}" "test -d '${RPATH}'" 2> /dev/null; then
        return 1
    fi
}

ssh_help() {
    cat >&2 << EOF
can't reach ${HOST}:${RPATH} by ssh without a password. Once, on this PC:
  ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519      # a key (Enter for no passphrase)
  ssh-copy-id ${HOST}                                    # beast's password, once
  ssh ${HOST} true                                       # must now work without asking
(beast.local not found: SYNC_HOST=mr@10.71.172.110 in twopc/brain.env)
EOF
}

# round [extra rsync options...]: beast -> here, then here -> beast
round() {
    local e="${SSH[*]}" rc=0
    rsync -au "$@" --exclude-from="${EXCLUDE}" -e "${e}" \
        --out-format='beast -> here  %n' "${HOST}:${RPATH}/" "${WS}/" || rc=$?
    rsync -au "$@" --exclude-from="${EXCLUDE}" -e "${e}" \
        --out-format='here -> beast  %n' "${WS}/" "${HOST}:${RPATH}/" || rc=$?
    return "${rc}"
}

case "${1:-}" in
    --check)
        ssh_ok || { ssh_help; exit 1; }
        round --dry-run | grep -v '/$'
        exit 0 ;;
    --once)
        ssh_ok || { ssh_help; exit 1; }
        round | grep -v '/$'
        exit 0 ;;
    --install)
        ssh_ok || { ssh_help; exit 1; }
        mkdir -p "$(dirname "${UNIT_FILE}")"
        cat > "${UNIT_FILE}" << EOF
[Unit]
Description=twopc: keep ${WS} and ${HOST}:${RPATH} the same (twopc/sync.sh)
After=network-online.target

[Service]
ExecStart=${DIR}/sync.sh
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
EOF
        systemctl --user daemon-reload
        systemctl --user enable --now "${UNIT}"
        systemctl --user --no-pager status "${UNIT}" | head -5
        echo "running: syncs every ${EVERY} s while you're logged in (twopc/sync.sh --log to watch)."
        echo "also when logged out: loginctl enable-linger ${USER}"
        exit 0 ;;
    --uninstall)
        systemctl --user disable --now "${UNIT}" 2> /dev/null
        rm -f "${UNIT_FILE}"
        systemctl --user daemon-reload
        echo "stopped and removed"
        exit 0 ;;
    --status)
        systemctl --user --no-pager status "${UNIT}" | head -12
        exit 0 ;;
    --log)
        exec journalctl --user -u "${UNIT}" -f -n 50 ;;
    "") ;;
    *)  sed -n '2,/^set /p' "$0" | sed -e '$d' -e 's/^# \?//'; exit 2 ;;
esac

say "syncing ${WS} <-> ${HOST}:${RPATH} every ${EVERY} s (Ctrl-C stops)"
down=0
while true; do
    if ssh_ok; then
        (( down )) && say "beast reachable again"
        down=0
        round | grep --line-buffered -v '/$' | while IFS= read -r line; do say "${line}"; done
    elif (( ! down )); then
        down=1
        say "beast not reachable (${HOST}): trying again every ${EVERY} s"
        [[ -t 2 ]] && ssh_help
    fi
    sleep "${EVERY}"
done
