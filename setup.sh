#!/usr/bin/env bash
# On a rented machine (Ubuntu 22.04, NVIDIA driver present), once. Usage: setup.sh sim|train
set -euo pipefail
ROLE=${1:-sim}; cd ~; mkdir -p logs work
export PATH="$HOME/.local/bin:$PATH" GIT_LFS_SKIP_SMUDGE=1 DEBIAN_FRONTEND=noninteractive
while sudo fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; do sleep 3; done
sudo apt-get -qq update && sudo apt-get -qq install -y clang cmake libosmesa6-dev libgl1-mesa-glx libegl1 libglew-dev libglfw3-dev \
  libgles2-mesa-dev libglib2.0-0 libsm6 libxrender1 libxext6 ffmpeg espeak-ng linux-libc-dev tmux >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
[ -d openpi ] || git clone -q https://github.com/Physical-Intelligence/openpi.git
cd openpi && git checkout -q 215abfb217dbac7d5f1273282331b9b1866c0479 && git submodule update -q --init third_party/libero
( uv sync -q && uv pip install -q -e . ) > ~/logs/setup_openpi.log 2>&1 & A=$!
( uv venv -q --python 3.8 ~/sim38 && uv pip sync -q --python ~/sim38/bin/python examples/libero/requirements.txt third_party/libero/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
  uv pip install -q --python ~/sim38/bin/python -e packages/openpi-client -e third_party/libero ) > ~/logs/setup_libero.log 2>&1 & B=$!
( uv venv -q --python 3.11 ~/speech && uv pip install -q --python ~/speech/bin/python torch==2.8.0 torchaudio==2.8.0 transformers accelerate soundfile scipy kokoro \
    sentencepiece safetensors matplotlib scikit-learn jiwer "misaki[en]" pip ) > ~/logs/setup_speech.log 2>&1 & C=$!
L=~/openpi/third_party/libero; mkdir -p ~/.libero && cat > ~/.libero/config.yaml <<Y
benchmark_root: $L/libero/libero
bddl_files: $L/libero/libero/bddl_files
init_states: $L/libero/libero/init_files
datasets: $L/libero/datasets
assets: $L/libero/libero/assets
Y
sudo mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' | sudo tee /usr/share/glvnd/egl_vendor.d/10_nvidia.json >/dev/null
fail=0; for j in "$A openpi" "$B libero" "$C speech"; do set -- $j; if wait $1; then echo "$2 ok"; else echo "$2 FAILED"; tail -5 ~/logs/setup_$2.log; fail=1; fi; done
[ $fail = 0 ] || exit 1
cks="pi05_libero"; [ "$ROLE" = train ] && cks="pi05_base pi05_libero"
for c in $cks; do uv run -q python -c "import openpi.shared.download as d; print(d.maybe_download('gs://openpi-assets/checkpoints/$c'))" 2>&1 | tail -1; done
uv run -q python -c "import openpi.shared.download as d; d.maybe_download('gs://big_vision/paligemma_tokenizer.model', gs={'token':'anon'})"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; uv run -q python -c "import jax; print(jax.devices())"
touch ~/SETUP_DONE; echo ready
