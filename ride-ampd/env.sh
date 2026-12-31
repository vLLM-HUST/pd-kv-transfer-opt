umask 077
export ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT:$ROOT/deps:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=216
export VLLM_HOST_IP=127.0.0.1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT="$ROOT/cache" TRITON_CACHE_DIR="$ROOT/triton" ASCEND_PROCESS_LOG_PATH="$ROOT/ascend"
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# The vendor setup script expands unbound variables, including ZSH_VERSION.
case "$-" in *u*) exp1_restore_nounset=1; set +u ;; *) exp1_restore_nounset=0 ;; esac
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
if [ "$exp1_restore_nounset" = 1 ]; then set -u; fi
unset exp1_restore_nounset
test -f "$ATB_HOME_PATH/lib/libatb.so" || exit 1
export ASCEND_ENABLE_USE_FABRIC_MEM=0
export RIDE_DIR="$ROOT/ride-source"
