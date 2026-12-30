#!/bin/bash
# round2.sh NAME... : wait for ~/GO, then play the second round's lists on this machine
cd "$(dirname "$0")"; while [ ! -f ~/GO ]; do sleep 5; done; bash up.sh && bash queue.sh "$@"; touch ~/ROUND2_DONE
