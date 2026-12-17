# Sourced by jobs/experiments/{run,wait_for_files}.sh: the cluster environment of every experiment-driver job.
PROJECT_ROOT=${PROJECT_ROOT:-/home/tu/tu_tu/tu_zxoqp65/work/rl-tokenizers}
WORK_ROOT=${WORK_ROOT:-/pfs/work9/workspace/scratch/tu_zxoqp65-rl-tokenizers}
export B=${B:-$WORK_ROOT}
if [ ! -d "$B" ]; then echo "ERROR: B=$B is not a directory (set B or WORK_ROOT to the scratch workspace)" >&2; exit 1; fi
if command -v module >/dev/null 2>&1; then
    module load devel/cuda/12.8
    module load devel/python/3.13.3-llvm-19.1
fi
unset LD_LIBRARY_PATH  # the cuda module's older cuDNN shadows PyTorch's bundled one
if [ -z "$HF_TOKEN" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi
export TORCH_EXTENSIONS_DIR=$PROJECT_ROOT/.cache/torch_extensions
export HF_HOME=$WORK_ROOT/.cache/huggingface
export FINEWEB_EDU_LOCAL_DIR=${FINEWEB_EDU_LOCAL_DIR:-$WORK_ROOT/data/fineweb_edu_local}  # the Hub stream of FineWeb-Edu stalls (as in jobs/prep/extract_fanta_vocab.sh)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$TORCH_EXTENSIONS_DIR" "$HF_HOME"
source "$PROJECT_ROOT/.venv/bin/activate"
cd "$PROJECT_ROOT" || exit 1
