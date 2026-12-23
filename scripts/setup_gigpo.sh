#!/usr/bin/env bash
# 创建独立的 GiGPO GPU 环境（Linux + Python 3.12 + NVIDIA 驱动 + nvcc）。
# 不训练、不下载模型。默认环境目录: ~/autodl-tmp/envs/operator-gigpo
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$here/.." && pwd)"
mode="${1:---plan}"
env_dir="${OPERATOR_GIGPO_ENV:-$HOME/autodl-tmp/envs/operator-gigpo}"
base_python="${OPERATOR_PYTHON:-python3.12}"
requirements="$project/requirements-gpu.txt"
upstream="$project/reference/verl-agent"
case "$mode" in --plan|--install|--check) ;; *) echo 'Use --plan, --install or --check' >&2; exit 2;; esac
if [[ "$mode" == --plan ]]; then
  printf 'Environment: %s\nPython: %s\nDependencies: %s\nTraining source: %s\n' "$env_dir" "$base_python" "$requirements" "$upstream"
  echo 'Stages: fresh venv; CUDA 12.8 PyTorch; pinned deps; FlashAttention; local verl; import checks.'
  echo 'Use --install to create the environment; --check validates an existing environment.'
  exit 0
fi
if [[ "$mode" == --check ]]; then
  if "$env_dir/bin/python" -m pip --version >/dev/null 2>&1; then
    "$env_dir/bin/python" -m pip check
  else
    "$base_python" -m pip --python "$env_dir/bin/python" check
  fi
  exec "$env_dir/bin/python" "$here/check_gigpo.py"
fi
[[ "$(uname -s)" == Linux ]] || { echo 'Use Linux.' >&2; exit 1; }
"$base_python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use Python 3.12"'
[[ ! -e "$env_dir" ]] || { echo 'Environment already exists. Use --check, or choose a new OPERATOR_GIGPO_ENV.' >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'An NVIDIA driver is required.' >&2; exit 1; }
command -v nvcc >/dev/null || { echo 'Expose CUDA toolkit nvcc on PATH for a possible FlashAttention source build.' >&2; exit 1; }
"$base_python" -m venv "$env_dir"
py="$env_dir/bin/python"
# Upgrade pip first: old pip 24.0 has resolver conflicts with the pinned stack.
"$py" -m pip install --upgrade pip
export PATH="$env_dir/bin:$PATH"
"$py" -m pip install -c "$requirements" 'setuptools==79.0.1' 'wheel>=0.45,<0.46' packaging==25.0 ninja==1.13.2
extra_index="${PIP_EXTRA_INDEX_URL:-https://pypi.org/simple}"
"$py" -m pip install -c "$requirements" torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url "$extra_index"
"$py" -m pip install -r "$requirements"
export MAX_JOBS="${MAX_JOBS:-4}"
"$py" -m pip install --no-build-isolation --no-deps flash-attn==2.7.4.post1
# Upstream requirements describe a different profile; use the fixed dependencies above.
"$py" -m pip install --no-build-isolation --no-deps -e "$upstream"
"$py" -m pip check
"$py" "$here/check_gigpo.py"
printf 'Ready to check resources and preview a run with: %s\n' "$py"
