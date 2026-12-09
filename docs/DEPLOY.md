# Putting the chatbot online (Hugging Face Spaces)

> **Status (2026-12-08):** Hugging Face now requires a PRO subscription to host Gradio Spaces, even on CPU basic (only static Spaces are free), and no Inference Provider serves Qwen3-8B (`Qwen/Qwen3-30B-A3B` is the closest), which also needs pre-paid credits or PRO. Until then the chat runs from the Mac with `./deploy/share.sh` (Ollama + a temporary gradio.live link; see the README). The steps below still apply once there's a PRO account.

The website runs on a free Hugging Face Space (CPU). The Space does retrieval itself: ChromaDB and the bge-small embedding model are small enough for a CPU. The language model runs elsewhere, behind an OpenAI-compatible API that the Space calls, so the site doesn't need a GPU and doesn't depend on the HPC queue.

```
visitor ─► huggingface.co/spaces/<you>/<space>  (Gradio app + ChromaDB, free CPU)
                         │  LLM_BASE_URL, LLM_MODEL, LLM_API_KEY (Space secrets)
                         ▼
              hosted Qwen3-8B (OpenAI-compatible API)
```

## 1. Pick the model API

Any OpenAI-compatible endpoint that serves **Qwen3-8B** works. Providers change what they host, so check the model is listed before you start.

| Provider | `LLM_BASE_URL` | `LLM_MODEL` | Key |
|---|---|---|---|
| Hugging Face Inference Providers | `https://router.huggingface.co/v1` | `Qwen/Qwen3-8B` (check the model page's "Inference Providers" box) | A Hugging Face access token with the "Make calls to Inference Providers" permission |
| OpenRouter | `https://openrouter.ai/api/v1` | `qwen/qwen3-8b` | An OpenRouter API key |

Set a monthly spending limit with the provider. A public site can be used by anyone who finds it.

Hosted providers may run a different precision than vLLM's bf16, so answers can differ slightly from the evaluated system. Say so on the demo slide.

## 2. One-time setup

You do these steps yourself, because they involve your accounts and keys:

1. Create an account at https://huggingface.co.
2. Create an access token: *Settings → Access Tokens → New token*. Give it **write** access (for uploading), plus "Make calls to Inference Providers" if you use Hugging Face as the model API. Never paste the token into chat or commit it.
3. Install the command-line tool and log in. It asks for the token:
   ```bash
   .venv/bin/pip install -U huggingface_hub
   .venv/bin/hf auth login
   ```
4. Create the Space at https://huggingface.co/new-space: SDK **Gradio**, template **Blank**, hardware **CPU basic (free)**. Choose the visibility (see section 5).
5. In the Space: *Settings → Variables and secrets*:
   - Variables: `LLM_BASE_URL`, `LLM_MODEL`
   - Secrets: `LLM_API_KEY`, and optionally `APP_USERNAME` and `APP_PASSWORD` to require a login

## 3. Upload (and every update after)

```bash
./deploy/build_space.sh
.venv/bin/hf upload <your-username>/<space-name> build/space . --repo-type space
```

`build_space.sh` stages only what the site needs in `build/space/` (~49 MB): the app, the prebuilt ChromaDB (~45 MB), a pinned `requirements.txt`, and for the dashboard tabs `chunks.jsonl`, the approved test questions and the saved runs in `_rag/eval/`. It leaves out `notes/`, feedback and `.env`. `./deploy/build_space.sh --chat-only` leaves out the dashboard and its data too (~44 MB). The Space then builds for about 5–10 minutes (the *Logs* tab shows progress) and starts.

After changing notes or settings: run `build_chunks.py` and `load_chroma.py` if the notes changed, then the same two commands again.

## 4. Check it works

Open `https://huggingface.co/spaces/<your-username>/<space-name>` and ask the example questions. If an answer says "the language model isn't responding", the Space's *Logs* tab shows the real error, usually a wrong `LLM_MODEL` name or key.

Free Spaces go to sleep after a period without visitors, and the first visit then takes about a minute to wake it. **Open the site a few minutes before a demo.**

## 5. Public or private?

- **Public Space:** anyone can use the chat, and anyone can also browse the Space's files, including `chroma_db`, which contains the text of every note chunk. A login (`APP_USERNAME`/`APP_PASSWORD`) protects the chat and your API credits, but not the files.
- **The dashboard tabs** show the 100 test questions with their reference answers and every evaluation result. In a public Space anyone can read them, and they may end up in training data for future models, which matters if the test set becomes a benchmark. Use a private Space, or build with `--chat-only`.
- **Private Space:** only you (and people you add to your Hugging Face organisation) can open it. That's fine for a class demo shown from your own laptop, but classmates can't try it themselves.

The notes were rewritten in a neutral voice with personal information removed, but decide whether you're comfortable with them being downloadable before making the Space public.

## What changed in the code for this

- On a Space (or a share link, or another `--host`) the dashboard tabs are read-only: no index rebuilds or evaluation jobs, and the groundedness check only with `JUDGE_BASE_URL`/`JUDGE_MODEL` set as Space variables (plus `LLM_API_KEY`, which the judge shares).
- `app.py` listens on `0.0.0.0` when it runs on Spaces (the Space sets `SPACE_ID`), and loads the embedding model at startup, so the first visitor doesn't wait for it.
- On the public site, a model failure shows a short apology, and the technical error goes to the Space's logs.
- `rag.py` retries a request without vLLM's `chat_template_kwargs` if a hosted API rejects it with a 400. The `/no_think` prompt switch still turns Qwen3's thinking off.
