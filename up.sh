#!/bin/bash
# up.sh [port] [config] [checkpoint]: start the model server if it is not running, and wait until it answers. MEM = share of GPU memory.
export PATH=$HOME/.local/bin:$PATH XLA_PYTHON_CLIENT_MEM_FRACTION=${MEM:-0.45}
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax_compiled JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=2
P=${1:-8000}; LOG=~/logs/serve_$P.log; PID=~/logs/serve_$P.pid; HERE=$(cd "$(dirname "$0")" && pwd)
if ! kill -0 "$(cat $PID 2>/dev/null)" 2>/dev/null; then
  : > $LOG; cd ~/openpi; setsid nohup .venv/bin/python $HERE/serve.py "$P" "${@:2}" >> $LOG 2>&1 < /dev/null & echo $! > $PID
fi
for _ in $(seq 150); do grep -q "^serving" $LOG && { echo "server up on $P"; exit 0; }; kill -0 "$(cat $PID)" 2>/dev/null || { tail -20 $LOG; exit 1; }; sleep 2; done; echo "too slow"; exit 1
