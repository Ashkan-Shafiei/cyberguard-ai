#!/usr/bin/env bash
# V9 from the locked rules to the report, CPUs only, at most 8 processes. Stops at the first problem; finished steps are skipped.
#   setsid nohup bash v9/pipeline.sh > logs/v9-pipeline.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/v9/steps logs
exec 9> runs/v9/pipeline.lock
flock -n 9 || { echo "already running"; exit 1; }
PY="private/v8/env/bin/python -B -W ignore"
DOJO="env PYTHONPATH=private/v9/agentdyn/x/src private/v7/dojo/bin/python -B -W ignore"
say() { echo "$(date '+%F %T')  $*" | tee -a runs/v9/status.txt; }
must() {
  local name=$1; shift
  [ -f "runs/v9/steps/$name" ] && return 0
  say "start   $name"
  if "$@" > "logs/v9-$name.log" 2>&1; then touch "runs/v9/steps/$name"; say "done    $name"; else say "FAILED  $name, see logs/v9-$name.log. Nothing after it was run."; exit 1; fi
}
enough() { $PY -c 'import json; n = sum(a["included"] for a in json.load(open("runs/v9/dyn/agents.json"))); m = json.load(open("v9/plan.json"))["min_agents"]; print(n, "agents, needed", m); raise SystemExit(n < m)'; }
must locked $PY -m v9.freeze check
must open $DOJO -m v9.unseal runs/v9/dyn
must enough enough
must evaluate $PY -m v9.evaluate dyn reports/v9/test
must verify $PY -m v9.verify dyn reports/v9/test
must report $PY -m v9.report
say "FINISHED. Read reports/v9/README.md"
