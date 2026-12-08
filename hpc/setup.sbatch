#!/bin/bash
# ONE-TIME SETUP on NYU HPC Cloud Bursting (NYU's Singularity + conda recipe):
#   1. copy an empty ext3 overlay from /share/apps/overlay-fs-ext3 and pick a CUDA/Ubuntu image from /share/apps/images
#   2. install Miniforge + a Python 3.12 Conda env inside the overlay, with vLLM, chromadb, gradio and ipykernel
#   3. download the models (outside the overlay), check retrieval, and register the "MovementRAG" Jupyter kernel
# Safe to repeat: finished steps are skipped. Re-run after changing requirements.txt (no other job may be running,
# because this one opens the overlay read-write).
#
# From the notebook hpc/MovementRAG.ipynb, or:   cd ~/MovementRAG && sbatch hpc/setup.sbatch
# If compute nodes can't download, run it in the Jupyter session itself:   bash hpc/setup.sbatch
#
# CPU only, so it costs no GPU hours. Takes ~30–60 min, mostly downloads (~6 GB of pip packages,
# ~16 GB Qwen3-8B, ~20 GB Qwen3-32B-AWQ).
#SBATCH --job-name=setup
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x-%j.out

source hpc/common.sh
mkdir -p "$WORK" "$HF_HOME" "$VLLM_CACHE_ROOT" "$SINGULARITY_CACHEDIR"
echo "Big files go to $WORK"; df -h "$WORK" | tail -1

# The overlay is opened read-write below, which fails (or corrupts it) while an eval/chat job has it mounted.
# Only running jobs count: a queued eval either waits for this setup (afterok) or stops at check_setup.
if command -v squeue > /dev/null; then
  others=$(squeue --me -h -o "%i %j %T" | awk -v me="${SLURM_JOB_ID:-none}" \
             '$1 != me && ($2 == "eval" || $2 == "chat") && ($3 == "RUNNING" || $3 == "CONFIGURING" || $3 == "COMPLETING")')
  [[ -z "$others" ]] || { echo "Cancel these jobs first (they use the env setup is about to change):" >&2; echo "$others" >&2; exit 1; }
fi
rm -f "$SETUP_OK"                                     # jobs refuse to start until this run finishes

echo "== 1/4 overlay file and OS image"
if [[ ! -f "$OVERLAY" ]]; then
  TEMPLATE="${OVERLAY_TEMPLATE:-}"
  [[ -z "$TEMPLATE" ]] && TEMPLATE=$(ls "$OVERLAY_DIR"/overlay-50G-10M.ext3.gz 2>/dev/null \
                                  || ls "$OVERLAY_DIR"/overlay-50G*.ext3.gz 2>/dev/null | head -1 || true)
  [[ -n "$TEMPLATE" && -f "$TEMPLATE" ]] || {
    echo "No 50 GB overlay template in $OVERLAY_DIR. Pick one and set OVERLAY_TEMPLATE=… in .env:" >&2
    ls -1 "$OVERLAY_DIR" >&2; exit 1; }
  echo "   overlay: $TEMPLATE → $OVERLAY"
  cp "$TEMPLATE" "$OVERLAY.gz" && gunzip "$OVERLAY.gz"
fi
if [[ -z "$OS_IMAGE" ]]; then
  # Newest CUDA 12 / Ubuntu 22.04 image. NYU's have gcc + nvcc, which Triton / torch.compile (vLLM) need at run time.
  OS_IMAGE=$(ls "$IMAGE_DIR"/*cuda12*ubuntu22*.sif 2>/dev/null | sort -V | tail -1 || true)
  [[ -n "$OS_IMAGE" ]] || OS_IMAGE=$(ls "$IMAGE_DIR"/*ubuntu22*.sif 2>/dev/null | sort -V | tail -1 || true)
  [[ -n "$OS_IMAGE" ]] || {
    echo "No CUDA 12 / Ubuntu 22.04 image in $IMAGE_DIR. Pick one and set OS_IMAGE=… in .env:" >&2
    ls -1 "$IMAGE_DIR" >&2; exit 1; }
fi
echo "$OS_IMAGE" > "$WORK/os_image"
echo "   OS image: $OS_IMAGE"

echo "== 2/4 Conda env inside the overlay (/ext3/env, Python 3.12)"
if ! in_env_rw test -x /ext3/miniforge3/bin/conda; then
  curl -fsSL -o "$WORK/Miniforge3.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  in_env_rw bash "$WORK/Miniforge3.sh" -b -p /ext3/miniforge3
  rm -f "$WORK/Miniforge3.sh"
fi
if ! in_env_rw test -x /ext3/env/bin/python; then
  in_env_rw /ext3/miniforge3/bin/conda create -y -p /ext3/env python=3.12 pip
fi
# /ext3/env.sh is what every job (and the Jupyter kernel) sources to activate the env.
cat > "$WORK/env.sh" <<'EOF'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate /ext3/env
EOF
in_env_rw cp "$WORK/env.sh" /ext3/env.sh && rm -f "$WORK/env.sh"

echo "== 3/4 Python packages (vLLM $VLLM_VERSION + requirements.txt)"
# One pip call, so pip resolves vLLM's and the app's dependencies together. vLLM's wheels bring their
# own CUDA libraries; the GPU driver comes from the node through --nv.
in_env_rw python -m pip install --quiet --no-cache-dir --upgrade pip
# hpc/constraints.txt pins the versions that work together (transformers < 5 for vLLM 0.11, chromadb = the
# Mac's 1.5.9 so the uploaded chroma_db opens). See the comments in that file.
in_env_rw python -m pip install --quiet --no-cache-dir -c hpc/constraints.txt \
  "vllm==$VLLM_VERSION" -r requirements.txt ipykernel
# Left over from an older env built with transformers 5; vLLM 0.11 doesn't use it, and it conflicts with hub < 1.0.
in_env_rw python -m pip uninstall -y --quiet kernels 2>/dev/null || true
in_env_rw python -m pip check || echo "   (pip check warnings above; the import test below is what counts)"
VERSIONS=$(in_env python -c "import vllm, torch, transformers, chromadb, gradio; print('vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| chromadb', chromadb.__version__, '| gradio', gradio.__version__)")
echo "   $VERSIONS"
in_env python -c "import transformers, sys; sys.exit('transformers ' + transformers.__version__ + ' is too new for vLLM $VLLM_VERSION') if int(transformers.__version__.split('.')[0]) >= 5 else None"

echo "== 4/4 model weights into $HF_HOME"
# Qwen3 is ungated: no Hugging Face token needed.
for m in "$GEN_MODEL" "$JUDGE_MODEL_NAME" BAAI/bge-small-en-v1.5; do
  echo "   $m"
  in_env python -c "from huggingface_hub import snapshot_download as d; d('$m')"
done

echo "== quick check: retrieval works on the cluster (no LLM needed)"
in_env python _rag/load_chroma.py --query "what is the ginga in capoeira?" -n 3

echo "$VERSIONS" > "$SETUP_OK"                        # eval/chat jobs check for this file
bash hpc/install_kernel.sh

echo "Setup done. Next: the 'Evaluate' cells in hpc/MovementRAG.ipynb  (or  sbatch hpc/eval.sbatch --limit 10)"
