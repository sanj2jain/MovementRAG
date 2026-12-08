# Running MovementRAG on NYU HPC Cloud Bursting

This guide covers the GPU parts of the project: vLLM, the full evaluation with a 32B judge, and the chat app on a GPU. Your Mac keeps doing the editing, the note writing and the database building. The jobs live in [`hpc/`](../hpc/), and you drive them from one Jupyter notebook, [`hpc/MovementRAG.ipynb`](../hpc/MovementRAG.ipynb).

**Course rules (Fall 2026).** Coursework runs on **HPC Cloud Bursting**, not on Torch, because course jobs compete with researchers for Torch GPUs. You reach Cloud Bursting only through Open OnDemand at https://ood.burst.hpc.nyu.edu/ (NYU VPN off campus; try a private window if the portal misbehaves). Every job uses the course account `csci_ga_3033_91-2026fa`. That account has **300 GPU hours** for the semester. **A cloud node whose GPU sits nearly idle for 20 minutes is shut down.**

| Partition | Resources | Used by |
|---|---|---|
| `interactive` | interactive jobs | your Jupyter session |
| `n2c48m24` | CPU only | your Jupyter session, `setup.sbatch` |
| `c12m85-a100-1` | 1 × A100 40 GB | `chat.sbatch`, one-GPU eval |
| `c24m170-a100-2` | 2 × A100 40 GB | `eval.sbatch` |

| File | Where it runs | What it does |
|---|---|---|
| `hpc/sync.sh` | Mac | `pack` makes `MovementRAG-upload.zip` to upload. `unpack` puts a downloaded results zip back in place. |
| `hpc/MovementRAG.ipynb` | Jupyter (Python 3 kernel) | Every step as a cell: unpack, `.env`, setup, eval, chat, results zip, job control |
| `hpc/setup.sbatch` | cloud, CPU, once | Builds the overlay + Conda env (vLLM, chromadb, gradio), downloads the models, registers the Jupyter kernel |
| `hpc/eval.sbatch` | cloud, 2 × A100 | vLLM generator (Qwen3-8B) + vLLM judge (Qwen3-32B-AWQ), then `evaluate.py --workers 8` |
| `hpc/chat.sbatch` | cloud, 1 × A100 | vLLM + the Gradio app, opened through Open OnDemand |
| `hpc/install_kernel.sh` | cloud | The "MovementRAG" Jupyter kernel (setup runs it) |
| `hpc/common.sh` | (sourced) | Account, paths, the `in_env` wrapper, the setup/env checks, and the code that starts and waits for vLLM |
| `hpc/constraints.txt` | (read by setup) | Exact versions that work together: transformers 4.57.6, huggingface-hub 0.36.2, chromadb 1.5.9, gradio 6.17.3 |

```
Mac: edit notes, build chroma_db ─ sync.sh pack ─► upload zip in Jupyter ─► notebook cells ─ sbatch ─► A100 node: vLLM + evaluate.py / app.py
 ▲                                                                                                        │
 └─ sync.sh unpack ◄─ download movementrag-results.zip ◄─ "Results" cell ◄────────────────────────────────┘
```

## How the software is set up

The setup follows NYU's **Singularity + conda** recipe. Versions come from `hpc/constraints.txt`: vLLM 0.11.0 needs transformers 4.x, which needs huggingface-hub < 1.0, which in turn caps gradio at 6.17.3 (newer gradio needs hub ≥ 1.16). chromadb is pinned to the Mac's 1.5.9 so the uploaded database opens as is. `setup.sbatch` copies an empty 50 GB ext3 overlay from `/share/apps/overlay-fs-ext3` and picks a CUDA 12 / Ubuntu 22.04 image from `/share/apps/images`. Then it installs Miniforge and a Python 3.12 Conda env at `/ext3/env` inside the overlay, and writes `/ext3/env.sh` to activate it. vLLM's pip wheels bring their own CUDA libraries, and `--nv` supplies the GPU driver.

Jobs mount the overlay **read-only**, so an eval, a chat job and the Jupyter kernel can all use it at once. Only setup opens it read-write, so don't re-run setup while other jobs are running.

| Path on the cloud cluster | Contents |
|---|---|
| `~/MovementRAG` | Code, notes, `chroma_db`, questions, eval results, logs |
| `$WORK` = `/scratch/$USER/movementrag` if that exists, else `~/movementrag-work` | `movementrag.ext3` (the Conda env), `hf_cache/` (~36 GB of model weights), `os_image` (which image setup picked) |
| `~/MovementRAG/.env` | `LLM_API_KEY`, `APP_USERNAME`, `APP_PASSWORD`, plus optional overrides (`MOVEMENTRAG_WORK`, `OVERLAY_TEMPLATE`, `OS_IMAGE`). See [`.env.example`](../.env.example). |

Why the credentials matter: other users on the cluster can reach a port on your GPU node. `LLM_API_KEY` locks vLLM, because vLLM requires it and `rag.py` sends it. `APP_USERNAME`/`APP_PASSWORD` lock the Gradio login. No Hugging Face token is needed because Qwen3 is ungated.

## 1. Pack on the Mac

```bash
cd ~/Documents/MovementRAG
./hpc/sync.sh pack            # → MovementRAG-upload.zip (~26 MB): code, notes, chroma_db, questions
```

The zip never includes `.env`, `.venv`, Obsidian/Claude settings, or your local eval results, feedback and logs.

## 2. Open Jupyter and upload

1. Go to https://ood.burst.hpc.nyu.edu/ and start a **Jupyter** session. Pick account `csci_ga_3033_91-2026fa` and partition `interactive` or `n2c48m24`. The session only submits jobs, so don't spend GPU hours on it.
2. In the Jupyter file browser, in your home folder, upload `MovementRAG-upload.zip`. The first time, also upload `hpc/MovementRAG.ipynb`.
3. Open `MovementRAG.ipynb` with the **Python 3** kernel. Run **0. Helpers**, **1. Unpack the upload** and **2. Create `.env`**.

## 3. One-time setup

**Run the cells one at a time, never Run All.** Earlier failures came from an eval job starting while setup was still installing packages. Now the eval and chat cells make their job wait for a running setup job (`after_setup()`), and every GPU job stops at once unless setup wrote `$WORK/setup_ok` when it finished.

To rebuild from scratch, run **3a. Fresh start** first. It cancels your setup/eval/chat jobs and deletes the overlay, the vLLM compile cache and the kernel, but keeps the ~36 GB of downloaded model weights.

Then run the cells in **3b. One-time setup**. This is CPU only and takes 30 to 60 minutes, mostly downloads: ~6 GB of pip packages, 16 GB for Qwen3-8B and 20 GB for Qwen3-32B-AWQ. Re-run the watch cell until the log ends with *Setup done*, then run the `setup_ok` cell: it must print `transformers 4.57.6` and `gradio 6.17.3`. If downloads fail on the compute node, run the commented `bash hpc/setup.sbatch` cell to do the setup inside the Jupyter session itself. Re-run setup after changing `requirements.txt`; finished steps are skipped.

## 4. Run the evaluation

Run the cells in **4. Evaluate**. Start with the 10-question smoke test, then do the full run. Arguments after the script name go to `_rag/evaluate.py`:

```
hpc/eval.sbatch --limit 10                       # smoke test
hpc/eval.sbatch                                  # full scorecard + 20 rows to hand-label
hpc/eval.sbatch --no-judge                       # retrieval + citation layers only
hpc/eval.sbatch --types factual,unanswerable     # a subset of question types
--time=00:30:00 hpc/eval.sbatch --limit 10       # shorter time limit = starts sooner
--export=ALL,GEN_MODEL=Qwen/Qwen3-14B hpc/eval.sbatch    # compare another generator (add it to setup's downloads first)
```

A full run bills 2 GPUs for as long as it runs, so the 2-hour limit means at most 4 GPU hours. The one-GPU variant (8B judges itself) costs half that but gives a weaker judge. vLLM's first start compiles the model, which takes a few minutes; `VLLM_CACHE_ROOT` makes later starts faster.

## 5. Use the chat app

Run the cells in **5. Chat app**. Once vLLM is ready, the log shows an address like `https://ood.burst.hpc.nyu.edu/rnode/<node>/7860/`. Open it while you're logged in to OOD, and log in with `APP_USERNAME`/`APP_PASSWORD` (cell 2 shows them).

If that page doesn't load, stop the job and use the `--share` cell. It gives a temporary public `gradio.live` link that still asks for the login. 👍/👎 feedback is saved in `~/MovementRAG/_rag/feedback/`.

**Stop the job when you're done.** It runs for at most 1 hour, and an idle GPU gets the node shut down after 20 minutes anyway. This is for testing, not hosting. A public site (`chat.culturetube.org`) needs a machine that stays on.

## 6. Results back to the Mac

Run the **6. Results** cell. Download `~/movementrag-results.zip` from the Jupyter file browser (right-click ▸ Download). Then on the Mac:

```bash
./hpc/sync.sh unpack ~/Downloads/movementrag-results.zip     # → _rag/eval/<run>/report.md, _rag/feedback/, hpc/logs/
```

## Everyday loop

```
edit notes on Mac → build_chunks.py + load_chroma.py (Mac) → sync.sh pack → upload + "Unpack" cell
   → "Evaluate" cells → "Results" cell + download → sync.sh unpack → read report.md → repeat
```

If you only change `rag_config.toml` (prompt, `k`, `max_distance`), you still need to pack, upload and unpack before the next eval.

## The MovementRAG kernel

Setup registers a Jupyter kernel named **MovementRAG**. It follows NYU's recipe: a `python` wrapper in `~/.local/share/jupyter/kernels/movementrag/` runs `singularity exec --overlay movementrag.ext3:ro <image> … source /ext3/env.sh`. Use it in other notebooks for retrieval experiments.

`sbatch` doesn't exist inside the image, so job control stays in the **Python 3** kernel.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Invalid account or account/partition combination` | Only `csci_ga_3033_91-2026fa` with the four partitions above works. The `#SBATCH` lines set both. |
| No log file appears | The job is still queued (`queue()`), or it was submitted outside `~/MovementRAG`. The notebook's `sh()` always runs there. |
| `Setup missing` | Setup never finished, or `$WORK` was wiped. Run the setup cells again. |
| Setup: `No 50 GB overlay template` / `No CUDA 12 … image` | The cell before setup lists what NYU provides. Set `OVERLAY_TEMPLATE=` / `OS_IMAGE=` in `.env`. |
| Setup: pip can't resolve vLLM together with chromadb/gradio | Pin the clashing package in `requirements.txt`, or change `VLLM_VERSION` in `.env`, then re-run setup. |
| `Setup has not finished (no …/setup_ok)` | Setup is still running or failed. Read its log; run setup again if it failed. |
| `transformers >= 5 is installed` | The env is from before the version pins. Run **3a. Fresh start**, then setup. |
| `The vLLM server on port … exited` / `A vLLM server exited` | The eval log now shows the last lines of the server's log; the full one is `vlog(eval_job, 8000)` (or `8001` for the judge). For out-of-memory errors, add `GPU_UTIL=0.85` or `MAX_LEN=8192` to the `start_vllm` line. |
| Job sits in `CF`, then goes back to `PD` with time `0:00` | A cloud node failed to boot. Slurm retries by itself; nothing in your code ran. If the 2-GPU partition keeps failing, use the 1-GPU cells. |
| Job vanished after ~20 min | The node was shut down for low GPU use, usually an idle chat session or a stuck vLLM start. |
| 401 errors in the eval | `LLM_API_KEY` changed between jobs. Both servers and the client read `~/MovementRAG/.env`. |
| Overlay "in use" / read-only errors in setup | Another job or the MovementRAG kernel has it open. Stop them (`scancel`, shut down the kernel) and re-run setup. |
| ChromaDB errors on the cluster | The Mac-built DB didn't open. Rebuild it from a cell: `sh("bash -c 'source hpc/common.sh && in_env python _rag/load_chroma.py --reset --only notes'")`. Videos also need `videos.json` uploaded. |
