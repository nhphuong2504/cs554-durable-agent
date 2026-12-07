#!/usr/bin/env bash
# Start a 3-worker cluster, kill the worker running a workflow, verify exactly-once outcome.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m durable_agent demo "$@"
