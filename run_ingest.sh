#!/bin/bash
# Cron entry point for ingest_mark10_data.py. Not called directly by cron --
# see the crontab line below, which wraps this in `flock` so two runs can
# never execute at once (if one run ever took longer than the cron interval,
# running a second one concurrently against the same SQLite file would be
# asking for trouble).
#
# REPO_DIR can't itself come from config.yaml -- this script needs to know
# where the repo (and therefore config.py) lives before it can read
# anything, so it's the one value still set here rather than in the config
# file (override with the MARK10_REPO_DIR environment variable if you ever
# need to, e.g. a second checkout somewhere else). VENV_DIR is assumed to be
# the repo's own venv/ subfolder by convention, not something worth making
# separately configurable. Everything else (LOG_FILE) comes from
# material_testing_config.yaml via config.py, once the venv -- with pyyaml
# installed -- is active.
set -uo pipefail
# Deliberately no -e: a non-zero exit from ingest_mark10_data.py (shouldn't
# happen in normal operation -- per-file errors/collisions are handled
# internally and don't raise) would otherwise abort this script immediately,
# before the "finished" line below ever logs what happened.

REPO_DIR="${MARK10_REPO_DIR:-/home/engineering/github/mark10-processing}"
VENV_DIR="$REPO_DIR/venv"

cd "$REPO_DIR"
source "$VENV_DIR/bin/activate"

LOG_FILE=$(python3 -c "from config import get_log_file; print(get_log_file())")

echo "=== $(date '+%Y-%m-%d %H:%M:%S') cron run starting ===" >> "$LOG_FILE"
python ingest_mark10_data.py >> "$LOG_FILE" 2>&1
exit_code=$?
echo "=== $(date '+%Y-%m-%d %H:%M:%S') cron run finished (exit $exit_code) ===" >> "$LOG_FILE"
exit "$exit_code"
