#!/usr/bin/env bash
# The one line against openpi's own server, unchanged.   stock.sh [workers]      MEM = share of the GPU's memory
set -uo pipefail; cd "$(dirname "$0")"; mkdir -p runs ~/logs; export OPENPI=$HOME/openpi LIBERO=$HOME/openpi/third_party/libero; export PYTHONPATH=$LIBERO
( cd $OPENPI; PYTHONPATH= XLA_PYTHON_CLIENT_MEM_FRACTION=${MEM:-0.45} exec .venv/bin/python scripts/serve_policy.py --env LIBERO --port 8000 > ~/logs/stock_server.log 2>&1 ) & S=$!; trap 'kill $S' EXIT
until curl -s -m 2 http://127.0.0.1:8000/healthz > /dev/null; do kill -0 $S || { tail -5 ~/logs/stock_server.log; exit 1; }; sleep 2; done; echo "openpi's server is up"
for again in 1 2; do STOCK=1 ~/sim38/bin/python try_interruptible.py runs/stock.out.jsonl ${1:-4} 8000; done; echo "STOCK DONE"
