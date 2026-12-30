#!/bin/bash
# queue.sh NAME... : play several episode lists one after another, unattended; the second round only plays what a crash left out
cd "$(dirname "$0")"; for n in "$@" "$@"; do ~/sim38/bin/python sim.py runs/$n.jsonl runs/$n.out.jsonl ${W:-4} ${PORT:-8000} >> ~/logs/run_$n.log 2>&1; done; echo "all done $(date)" >> ~/logs/queue.log
