#!/bin/sh
# pack.sh FOLDER : store the small records of every agent (8 at a time)
cd "$(dirname "$0")/.." || exit 1
private/v8/env/bin/python -c "
import json, sys
for t in json.load(open(sys.argv[1] + '/agents.json')): print(t['agent'], t['version'])" "$1" |
  xargs -P 8 -L 1 sh -c 'private/v8/env/bin/python -B -W ignore -m v8.traces pack '"$1"'/$0.jsonl $1'
