#!/bin/bash
# run.sh NAME [workers] [port]: play runs/NAME.jsonl into runs/NAME.out.jsonl, stopping an earlier copy of the same run first
cd "$(dirname "$0")"; P=~/logs/run_$1.pid; [ -f $P ] && kill -- -"$(cat $P)" 2>/dev/null; sleep 1
setsid nohup ~/sim38/bin/python sim.py runs/$1.jsonl runs/$1.out.jsonl ${2:-4} ${3:-8000} > ~/logs/run_$1.log 2>&1 < /dev/null & echo $! > $P
