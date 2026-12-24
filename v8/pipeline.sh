#!/usr/bin/env bash
# The rest of V8 without the app: check, lock, open the test data once, evaluate, second opinion, outside evidence, report.
# Stops at the first problem and says so in runs/v8/status.txt. Can be started again: finished steps are skipped.
# lock.sbatch and finish.sbatch start it on the GPU node if this copy was interrupted, for example by a restart of the server.
#   setsid nohup bash v8/pipeline.sh > logs/cg8-pipeline.log 2>&1 < /dev/null &
set -uo pipefail
cd /nfs/home/ashkan/projects/cyberguard-ai
mkdir -p runs/v8/steps logs
exec 9> runs/v8/pipeline.lock
flock -n 9 || { echo "already running"; exit 1; }
# The lock does not reach other machines, so a running copy also touches a file every 30 seconds.
if [ -f runs/v8/alive ] && [ $(($(date +%s) - $(stat -c %Y runs/v8/alive))) -lt 300 ]; then echo "already running"; exit 1; fi
(while kill -0 $$ 2> /dev/null; do touch runs/v8/alive; sleep 30; done) 9>&- &
trap 'kill $! 2> /dev/null; touch -d "1 hour ago" runs/v8/alive' EXIT
PY="private/v8/env/bin/python -B -W ignore"
DOJO="private/v7/dojo/bin/python -B -W ignore"
say() { echo "$(date '+%F %T')  $*" | tee -a runs/v8/status.txt; }
run() {  # run NAME COMMAND... : 1 if it failed
  local name=$1; shift
  [ -f "runs/v8/steps/$name" ] && return 0
  say "start   $name"
  if "$@" > "logs/cg8-$name.log" 2>&1; then touch "runs/v8/steps/$name"; say "done    $name"; else say "FAILED  $name, see logs/cg8-$name.log"; return 1; fi
}
must() { run "$@" || { say "STOPPED. Nothing after this step was run."; exit 1; }; }

# never more than 8 processes: wait until steps started by hand have ended
quiet=0
while [ $quiet -lt 2 ]; do
  if pgrep -u "$USER" -f "m v8\.(evaluate|verify|unseal|external|traces)" > /dev/null; then quiet=0; else quiet=$((quiet + 1)); fi
  sleep 8 9>&-
done
say "pipeline started"
must test-core $PY -m unittest v8.test_core
must test-live $DOJO -m unittest v8.test_live
must practice $PY -m v8.evaluate runs/v8/practice reports/v8/practice --set practice --draws 200
must practice-verify $PY -m v8.verify practice
if [ ! -f runs/v8/steps/freeze ]; then  # time to read the practice results; "touch runs/v8/go" goes on at once
  say "practice results are ready, the rules are locked in 15 minutes"
  for _ in $(seq 90); do [ -f runs/v8/go ] && break; sleep 10; done
fi
must freeze $PY -m v8.freeze
if [ "${1:-}" = lock ]; then say "rules are locked"; exit 0; fi  # used by lock.sbatch
must open-test $DOJO -m v8.unseal test runs/v8/test
must pack sh v8/pack.sh runs/v8/test
must evaluate $PY -m v8.evaluate runs/v8/test reports/v8/test --set test
run verify $PY -m v8.verify test
must external $PY -m v8.external reports/v8/external
must report $PY -m v8.report test
say "FINISHED. Read reports/v8/README.md"
