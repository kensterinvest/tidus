#!/usr/bin/env bash
# Tidus pricing-sync + magazine wrapper.
#
# Called by tidus-sync.service (systemd oneshot, timer-fired Sun + Wed 02:00 UTC).
#
# Steps:
#   1. flock against concurrent runs and against web-service writes.
#   2. Back up config/subscribers.yaml. It is the live subscriber list (the web
#      service writes it on every sign-up) and it is gitignored: it holds email
#      addresses and this repo is public, so it must never be committed. The
#      first reset that crosses the commit which stopped tracking it deletes the
#      working-tree copy, so keep a backup across the reset regardless.
#   3. git fetch + reset --hard origin/main so we run the latest pipeline.
#   4. Restore the subscriber list if the reset removed it.
#   5. Run scripts/weekly_full_sync.py.
#   6. Commit + push tidus.db, reports/ and config/models.auto.yaml back to GitHub.

set -euo pipefail

# systemd-spawned environments don't source ~/.bashrc / ~/.profile, so make
# uv resolvable here regardless of how this script was invoked.
export PATH="/opt/tidus/.local/bin:/usr/local/bin:/usr/bin:/bin"

LOCK_FILE=/var/lock/tidus-sync.lock
TIDUS_DIR=/opt/tidus
SUB_FILE_REL=config/subscribers.yaml
SUB_STAGED=/tmp/tidus-subscribers-staged.yaml
LOG_DIR=/var/log/tidus

mkdir -p "$LOG_DIR"

exec 9>"$LOCK_FILE"
flock -n 9 || { echo "Another tidus-sync is running; exiting."; exit 0; }

cd "$TIDUS_DIR"

# Env vars (RESEND_API_KEY, ANTHROPIC_API_KEY, vendor keys, TIDUS_SMTP_FROM)
# come from /etc/tidus/env via systemd's EnvironmentFile= directive — not
# bash-sourced here, because values containing < or > (e.g. an SMTP_FROM
# address like "Tidus Reports <onboarding@resend.dev>") would be parsed as
# redirection by bash.

# 1. Back up the live subscriber list (see header).
if [ -f "$SUB_FILE_REL" ]; then
    cp -p "$SUB_FILE_REL" "$SUB_STAGED"
    HAVE_SUB_BACKUP=1
fi

# 2. Pull latest code
git fetch origin
git reset --hard origin/main

# 3. Restore the subscriber list only if the reset removed it, so a sign-up
# written while the reset ran is never overwritten by the older backup.
if [ -n "${HAVE_SUB_BACKUP:-}" ]; then
    if [ ! -f "$SUB_FILE_REL" ]; then
        cp -p "$SUB_STAGED" "$SUB_FILE_REL"
        echo "Restored $SUB_FILE_REL after git reset removed it."
    fi
    rm -f "$SUB_STAGED"
fi

# 4. Sync dependencies (in case pyproject.toml moved)
uv sync --frozen

# 5. Run the magazine pipeline
export TIDUS_CANARY_SAMPLE_SIZE=0
uv run python scripts/weekly_full_sync.py

# 6. Commit + push (never the subscriber list — see header)
git add tidus.db reports/ config/models.auto.yaml 2>/dev/null || true
if ! git diff --cached --quiet; then
    TODAY=$(date -u +%Y-%m-%d)
    git commit -m "chore(pricing-sync): DB + reports + auto catalog ${TODAY}"
else
    echo "No DB/report/auto-catalog changes to commit."
fi

# 7. Push. If main moved while we ran, rebase onto it and try again: anything
# left unpushed is discarded by the reset at the start of the next run.
for attempt in 1 2 3; do
    if [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ]; then
        exit 0
    fi
    if git push origin HEAD:main; then
        exit 0
    fi
    echo "Push attempt ${attempt} failed; rebasing onto origin/main."
    sleep $((attempt * 10))
    git fetch origin
    git rebase origin/main || { git rebase --abort; break; }
done
echo "ERROR: could not push this run's data." >&2
exit 1
