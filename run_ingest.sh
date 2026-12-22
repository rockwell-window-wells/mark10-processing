#!/bin/bash
# Cron entry point for ingest_mark10_data.py. Not called directly by cron --
# see the crontab line below, which wraps this in `flock` so two runs can
# never execute at once (if one run ever took longer than the cron interval,
# running a second one concurrently against the same SQLite file would be
# asking for trouble).
#
# Adjust REPO_DIR and VENV_DIR below to match your actual paths if they
# differ from the layout assumed here.
set -uo pipefail
# Deliberately no -e: a non-zero exit from ingest_mark10_data.py (shouldn't
# happen in normal operation -- per-file errors/collisions are handled
# internally and don't raise) would otherwise abort this script immediately,
# before the "finished" line below ever logs what happened.

REPO_DIR="/home/engineering/github/mark10-processing"
VENV_DIR="$REPO_DIR/venv"
LOG_FILE="/home/engineering/mark10_ingest.log"

cd "$REPO_DIR"
source "$VENV_DIR/bin/activate"

echo "=== $(date '+%Y-%m-%d %H:%M:%S') cron run starting ===" >> "$LOG_FILE"
python ingest_mark10_data.py >> "$LOG_FILE" 2>&1
exit_code=$?
echo "=== $(date '+%Y-%m-%d %H:%M:%S') cron run finished (exit $exit_code) ===" >> "$LOG_FILE"
exit "$exit_code"
