set -e
umask 077
export ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
R="${RUNTIME:-/var/tmp/exp2-state-turnover-20261208/runtime}"
test -x "$R/venv-abi-diagnostic/bin/python" || { echo "Set RUNTIME to the Ascend environment (restore any original venv symlink)." >&2; return 1; }
U=$R/cann/vendor/usr/local
V=$R/venv-abi-diagnostic
C=$U/Ascend/cann
S=$V/lib/python3.12/site-packages
export PATH=$V/bin:$C/bin:$PATH
export LD_LIBRARY_PATH=$U/python3.12.13/lib:$C/lib64:$C/aarch64-linux/lib64:$R/rdma-sysroot/lib/aarch64-linux-gnu:$R/rdma-sysroot/usr/lib/aarch64-linux-gnu:$S/torch/lib:$S/torch_npu/lib:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver
export PYTHONDONTWRITEBYTECODE=1
export ASCEND_HOME_PATH=$C ASCEND_OPP_PATH=$C/opp
export PYTHONPATH=$C/python/site-packages:$C/opp/built-in/op_impl/ai_core/tbe
export PYTHONWARNINGS=ignore ASCEND_ENABLE_USE_FABRIC_MEM=0
export VLLM_HOST_IP=127.0.0.1 OMP_NUM_THREADS=4 HCCL_INTRA_ROCE_ENABLE=1
export VLLM_CACHE_ROOT=$ROOT/cache TRITON_CACHE_DIR=$ROOT/triton
export ASCEND_PROCESS_LOG_PATH=$ROOT/ascend
export PYTHONPATH=$ROOT:$ROOT/deps:$ROOT/upstream:$PYTHONPATH
export LD_LIBRARY_PATH=$S/vllm_ascend:$S/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib:$LD_LIBRARY_PATH
export ASCEND_CUSTOM_OPP_PATH=$S/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONHASHSEED=216
ATB=$(find "$U/Ascend/nnal" -path '*/cxx_abi_1/lib/libatb.so' | head -1)
test -n "$ATB"
export ATB_HOME_PATH=$(dirname "$(dirname "$ATB")")
export LD_LIBRARY_PATH=$(dirname "$ATB"):$ATB_HOME_PATH/examples:$LD_LIBRARY_PATH
export ATB_OPSRUNNER_SETUP_CACHE_ENABLE=1
export CC=$R/runtime-toolchain/exp2-cc CXX=$R/runtime-toolchain/exp2-cxx
export PATH=$R/build-tools/sysroot/usr/bin:$PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$R/build-tools/sysroot/usr/lib/aarch64-linux-gnu
export VLLM_USE_AOT_COMPILE=0 VLLM_USE_STANDALONE_COMPILE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
