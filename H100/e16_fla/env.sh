export FLA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VIRTUAL_ENV="$FLA_ROOT/.venv"
export PATH="$VIRTUAL_ENV/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
unset PYTHONPATH PYTHONHOME PIP_CONSTRAINT PIP_BREAK_SYSTEM_PACKAGES
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIP_REQUIRE_VIRTUALENV=true PIP_DISABLE_PIP_VERSION_CHECK=1
export XDG_CACHE_HOME="$FLA_ROOT/cache" PIP_CACHE_DIR="$FLA_ROOT/cache/pip"
export TRITON_HOME="$FLA_ROOT/cache/triton-home" TRITON_CACHE_DIR="$FLA_ROOT/cache/triton"
export CUDA_CACHE_PATH="$FLA_ROOT/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$FLA_ROOT/cache/inductor"
export TORCH_HOME="$FLA_ROOT/cache/torch" HF_HOME="$FLA_ROOT/cache/hf" TMPDIR="$FLA_ROOT/tmp"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-}" OMP_NUM_THREADS=4
export HOME="$FLA_ROOT/cache/home"
export FLA_CACHE_DIR="$FLA_ROOT/cache/fla" FLA_DISABLE_BACKEND_DISPATCH=1
