# Shared settings and helpers for the NYU HPC Cloud Bursting jobs. Sourced by every script in hpc/; not run directly.
#
# Where things run: open https://ood.burst.hpc.nyu.edu/ (NYU VPN off campus), start a Jupyter session on a
# CPU partition, and submit from the cells of hpc/MovementRAG.ipynb (they run sbatch in ~/MovementRAG).
# Course rule: coursework runs on Cloud Bursting, not on Torch. Files travel as zips (hpc/sync.sh).
#
# Software: NYU's Singularity + conda recipe. A Conda env (Python, vLLM, chromadb, gradio, …) lives inside
# an ext3 overlay file and runs on top of a plain CUDA/Ubuntu OS image from /share/apps/images.
# setup.sbatch writes the overlay read-write once; every job then mounts it read-only (:ro), which lets
# several jobs and the Jupyter kernel use it at the same time.
#
# Layout on the cloud cluster
#   ~/MovementRAG                      code, notes, chroma_db, eval results
#   $WORK (see below)                  movementrag.ext3 overlay (~15 GB used) + Hugging Face model cache (~36 GB)
#   ~/MovementRAG/.env                 your secrets: LLM_API_KEY, APP_USERNAME, APP_PASSWORD

set -euo pipefail

COURSE_ACCOUNT=csci_ga_3033_91-2026fa             # the course's Slurm account (also in each #SBATCH header)

# Slurm copies a batch script to a spool folder before running it, so find the repo from the folder
# you ran `sbatch` in. Always submit from the repo root:  cd ~/MovementRAG && sbatch hpc/eval.sbatch
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
[[ -f _rag/rag.py ]] || { echo "Run this from the MovementRAG folder (cd ~/MovementRAG first)." >&2; exit 1; }

# Secrets and overrides: the same .env file rag.py reads (git-ignored, never copied by sync.sh). Exported
# here so vLLM (serve_vllm.sh) gets LLM_API_KEY too, and so the settings below can be overridden there.
# Variables already set for the job win over the file.
if [[ -f .env ]]; then
  while IFS='=' read -r key val; do
    key="${key#export }"; key="${key// /}"
    [[ -z "$key" || "$key" == \#* || -n "${!key:-}" ]] && continue
    val="${val%\"}"; val="${val#\"}"; val="${val%\'}"; val="${val#\'}"
    export "$key=$val"
  done < <(grep -E '^[[:space:]]*(export[[:space:]]+)?[A-Za-z_][A-Za-z0-9_]*=' .env)
else
  echo "Note: no .env in $REPO (create it: see docs/HPC.md, step 2)." >&2
fi

# Big files go to /scratch/$USER if the cloud cluster has one, otherwise to your home folder.
# Override with MOVEMENTRAG_WORK=/some/path in .env (check space first: df -h ~ /scratch/$USER).
if [[ -z "${MOVEMENTRAG_WORK:-}" && -d "/scratch/$USER" && -w "/scratch/$USER" ]]; then
  WORK="/scratch/$USER/movementrag"
else
  WORK="${MOVEMENTRAG_WORK:-$HOME/movementrag-work}"
fi

OVERLAY="$WORK/movementrag.ext3"                      # the Conda env lives inside this file, at /ext3
OVERLAY_DIR="${OVERLAY_DIR:-/share/apps/overlay-fs-ext3}"   # NYU's empty overlay templates
IMAGE_DIR="${IMAGE_DIR:-/share/apps/images}"                # NYU's Singularity OS images
# The OS image setup.sbatch picked is remembered here, so later jobs use the same one.
OS_IMAGE="${OS_IMAGE:-$(cat "$WORK/os_image" 2>/dev/null || true)}"
VLLM_VERSION="${VLLM_VERSION:-0.11.0}"                # needs >= 0.9 for Qwen3; pip brings its own CUDA libraries

# Models. The GPUs are A100 40 GB: Qwen3-8B (bf16, ~16 GB) fits one, and the 32B judge needs the
# 4-bit AWQ checkpoint (~20 GB). The FP8 one (~33 GB) would leave almost no room for the KV cache.
GEN_MODEL="${GEN_MODEL:-Qwen/Qwen3-8B}"
JUDGE_MODEL_NAME="${JUDGE_MODEL_NAME:-Qwen/Qwen3-32B-AWQ}"

export HF_HOME="$WORK/hf_cache"                       # model weights stay outside the overlay
export VLLM_CACHE_ROOT="$WORK/vllm_cache"
export SINGULARITY_CACHEDIR="$WORK/singularity_cache" APPTAINER_CACHEDIR="$WORK/singularity_cache"
export TOKENIZERS_PARALLELISM=false

# The cloud cluster documents `singularity`; accept `apptainer` too (same commands).
SINGULARITY="$(command -v singularity || command -v apptainer || true)"
[[ -n "$SINGULARITY" ]] || { echo "Neither singularity nor apptainer found on $(hostname)." >&2; exit 1; }

# Run a command inside the Conda env: OS image + overlay (read-only) + GPUs (--nv) + $WORK visible.
#   in_env python _rag/evaluate.py …
in_env() {
  "$SINGULARITY" exec --nv --overlay "$OVERLAY:ro" --bind "$WORK" "$OS_IMAGE" \
    /bin/bash -c 'source /ext3/env.sh; exec "$@"' bash "$@"
}

# Same, but with the overlay writable. Only setup.sbatch uses this, and only while no other job has it open.
in_env_rw() {
  "$SINGULARITY" exec --overlay "$OVERLAY:rw" --bind "$WORK" "$OS_IMAGE" \
    /bin/bash -c '[[ -f /ext3/env.sh ]] && source /ext3/env.sh; exec "$@"' bash "$@"
}

# Start one vLLM server in the background on the given GPU index.
#   start_vllm <gpu> <model> <port> [extra env, e.g. GPU_UTIL=0.85]
start_vllm() {
  local gpu=$1 model=$2 port=$3; shift 3
  mkdir -p hpc/logs
  local log="hpc/logs/vllm-${SLURM_JOB_ID:-local}-$port.log"
  echo "Starting vLLM: $model on GPU $gpu, port $port  (log: $log)"
  in_env env CUDA_VISIBLE_DEVICES="$gpu" MODEL="$model" PORT="$port" "$@" \
      bash _rag/serve_vllm.sh > "$log" 2>&1 &
  printf -v "VLLM_PID_$port" "%s" "$!"                # remembered for wait_for_vllm
}

# Block until a vLLM server answers, or fail after ~15 minutes. Cloud nodes with a nearly idle GPU for
# 20 minutes are shut down, so a start that slow means something is wrong (e.g. weights not cached).
wait_for_vllm() {
  local port=$1 auth=() pidvar="VLLM_PID_$1"
  [[ -n "${LLM_API_KEY:-}" ]] && auth=(-H "Authorization: Bearer $LLM_API_KEY")
  for _ in $(seq 90); do
    if curl -sf ${auth[@]+"${auth[@]}"} "http://localhost:$port/v1/models" > /dev/null; then
      echo "vLLM on port $port is ready."; return 0
    fi
    if [[ -n "${!pidvar:-}" ]] && ! kill -0 "${!pidvar}" 2>/dev/null; then
      echo "The vLLM server on port $port exited. Last lines of its log:" >&2
      tail -n 25 "hpc/logs/vllm-${SLURM_JOB_ID:-local}-$port.log" >&2 || true
      return 1
    fi
    sleep 10
  done
  echo "vLLM on port $port did not start within 15 minutes. Did setup.sbatch download the models?" >&2; return 1
}

# Stop background servers when the job ends, however it ends.
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

# setup.sbatch deletes this marker when it starts and writes it (with the package versions) only when it
# has finished, so a job never runs on a half-installed env (e.g. an eval submitted while setup is running).
SETUP_OK="$WORK/setup_ok"

check_setup() {
  [[ -f "$OVERLAY" && -n "$OS_IMAGE" && -f "$OS_IMAGE" ]] || {
    echo "Setup missing (overlay $OVERLAY or OS image '${OS_IMAGE}'). Run the setup cell (hpc/setup.sbatch)." >&2; exit 1; }
  [[ -f "$SETUP_OK" ]] || {
    echo "Setup has not finished (no $SETUP_OK). Wait for 'Setup done' in the setup log, or run setup again." >&2; exit 1; }
}

# Before a GPU job starts vLLM: print the versions and stop early if the env is the known-broken mix.
check_env() {
  in_env python - <<'PY'
import sys, vllm, torch, transformers, chromadb, gradio
print(f"vllm {vllm.__version__} | torch {torch.__version__} | transformers {transformers.__version__} "
      f"| chromadb {chromadb.__version__} | gradio {gradio.__version__} | cuda ok: {torch.cuda.is_available()}")
if int(transformers.__version__.split(".")[0]) >= 5:
    sys.exit("transformers >= 5 is installed, which vLLM 0.11 can't use. Run the fresh-start + setup cells again.")
if not torch.cuda.is_available():
    sys.exit("No GPU visible inside the container.")
PY
}
