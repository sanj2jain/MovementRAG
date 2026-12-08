#!/bin/bash
# Register the "MovementRAG" Jupyter kernel: notebooks then run inside the Conda env (overlay + OS image),
# following NYU's "singularity+conda environment in Jupyter" recipe. setup.sbatch runs this for you;
# re-run it (from a notebook cell:  !cd ~/MovementRAG && bash hpc/install_kernel.sh ) if you move $WORK.
#
# Pick the kernel under New ▸ MovementRAG, or Kernel ▸ Change kernel in an open notebook. Use it for
# retrieval experiments (import rag, chromadb, …). Job control (sbatch, squeue) needs the default
# "Python 3" kernel: sbatch isn't available inside the Singularity image.
source hpc/common.sh
check_setup

KDIR="$HOME/.local/share/jupyter/kernels/movementrag"
mkdir -p "$KDIR"
# NYU's template only adds the logos; the wrapper and kernel.json are written below.
cp /share/apps/mypy/src/kernel_template/logo-*.png "$KDIR/" 2>/dev/null || true

# The wrapper: the template's `singularity exec $nv --overlay …:ro OS.sif /bin/bash -c "source /ext3/env.sh; …"`
# with this project's overlay and image filled in. --nv only when the Jupyter node has a GPU.
cat > "$KDIR/python" <<EOF
#!/bin/bash
nv=""
nvidia-smi -L > /dev/null 2>&1 && nv="--nv"
export HF_HOME="$HF_HOME" VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT" TOKENIZERS_PARALLELISM=false
exec "$SINGULARITY" exec \$nv --overlay "$OVERLAY:ro" --bind "$WORK" "$OS_IMAGE" \\
  /bin/bash -c 'source /ext3/env.sh; exec python "\$@"' python "\$@"
EOF
chmod +x "$KDIR/python"

cat > "$KDIR/kernel.json" <<EOF
{
 "argv": ["$KDIR/python", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
 "display_name": "MovementRAG",
 "language": "python"
}
EOF
echo "Jupyter kernel 'MovementRAG' installed in $KDIR (reload the Jupyter page to see it)."
