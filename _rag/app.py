#!/usr/bin/env python3
"""STEP 4: the website (Gradio): the chat, then the project dashboard's tabs (dashboard.py) after it.
A thin layer: all the real work happens in rag.py.

  python3 _rag/app.py                      # http://127.0.0.1:7860
  python3 _rag/app.py --host 0.0.0.0       # reachable on your network / a GPU server
  python3 _rag/app.py --share              # temporary public gradio.live link
  python3 _rag/app.py --chat-only          # without the dashboard tabs (also when dashboard.py is absent)

Online (--share, another --host, or a Hugging Face Space) the dashboard tabs are read-only: the
index can't be rebuilt and no evaluation can be started from the page.

Needs: the ChromaDB collections (load_chroma.py) and a running OpenAI-compatible model server
([llm] in rag_config.toml: Ollama on the Mac, vLLM on a GPU machine).
Optional login: set APP_USERNAME and APP_PASSWORD in the environment.

How Gradio works here: gr.ChatInterface draws a chat window and calls `respond()` for every
message. `respond` is a generator. Each `yield` replaces the assistant's message on screen,
which is how the answer streams in, then gets the sources and videos appended at the end.
"""
import argparse
import os

import gradio as gr

from rag import CFG, RAG, TOPICS, collection, prepare, render_extras, stream_answer

ALL = "All topics"
EXAMPLES = [                                   # clickable starter questions under the chat box
    "Who renamed punking to waacking, and why does the name matter?",
    "What are the four types of abhinaya?",
    "How does Horton technique differ from Graham technique?",
    "What is the ginga in capoeira?",
    "How can Kathak elements be used in street styles?",
]


def server_error(e: Exception) -> str:
    """Shown in the chat instead of a crash when the model server isn't running or misconfigured."""
    c = CFG["llm"]
    if os.environ.get("SPACE_ID") or os.environ.get("MOVEMENTRAG_PUBLIC"):   # public site (Space or --share link)
        print(f"model error: {type(e).__name__}: {e}", flush=True)       # visible in the logs / terminal
        return ("Sorry, the language model isn't responding right now, so I can't answer. "
                "Please try again in a minute.")
    return (f"I couldn't reach the language model at `{c['base_url']}` (model `{c['model']}`).\n\n"
            "Start it first: `ollama serve` and `ollama pull qwen3:8b` on the Mac, or `_rag/serve_vllm.sh` "
            f"on a GPU machine, then check `[llm]` in `_rag/rag_config.toml`.\n\n`{type(e).__name__}: {e}`")


def respond(message, history, topic, show_videos):
    """Called by Gradio for each user message.

    message      the new question (str)
    history      earlier messages, [{"role": "user"|"assistant", "content": …}, …]
    topic,
    show_videos  values of the two controls in the "Options" panel (additional_inputs, same order)
    """
    topic = None if topic in (None, ALL) else topic
    turn = prepare(message, history, topic=topic, videos=show_videos)   # rewrite + retrieve + videos
    text = ""
    try:
        for text in stream_answer(turn, history):                      # the answer, growing token by token
            yield text
    except Exception as e:                       # model server down, timeout, bad model name …
        yield server_error(e)
        return
    yield text + render_extras(turn)             # final version: answer + sources + videos


CSS = RAG / "app.css"                          # the assistant-style look (centred column, pill composer)
PLACEHOLDER = """<h2>What would you like to know about dance?</h2>
<p>Styles, history, technique, theory and the body. Answers cite the notes they come from.</p>"""


def theme() -> gr.themes.Base:
    """Neutral greys and a clean sans-serif; app.css does the layout, this sets Gradio's own colours."""
    return gr.themes.Base(
        primary_hue="neutral", neutral_hue="neutral", radius_size="lg",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#ffffff", body_background_fill_dark="#212121",
        block_border_width="0px", block_shadow="none", block_background_fill="transparent",
        block_background_fill_dark="transparent",
        input_background_fill="#f4f4f4", input_background_fill_dark="#303030",
        button_primary_background_fill="#0d0d0d", button_primary_background_fill_dark="#ececec",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#0d0d0d",
    )


def chat() -> gr.ChatInterface:
    """The chat window on its own."""
    c = CFG["llm"]
    return gr.ChatInterface(
        respond,
        chatbot=gr.Chatbot(elem_id="mr-chat", placeholder=PLACEHOLDER, layout="bubble",
                           buttons=["copy"], show_label=False, scale=1),
        textbox=gr.Textbox(elem_id="mr-input", placeholder="Ask anything about dance…",
                           submit_btn=True, stop_btn=True, show_label=False, lines=1, max_lines=8),
        additional_inputs=[                     # passed to respond() after (message, history)
            gr.Dropdown([ALL] + TOPICS, value=ALL, label="Limit to topic"),
            gr.Checkbox(value=True, label="Recommend CultureTube videos"),
        ],
        additional_inputs_accordion=gr.Accordion("Options", open=False),
        # None for the extra inputs → shown as clickable cards inside the empty chat; the Options
        # panel's current values are used when one is clicked
        examples=[[e, None, None] for e in EXAMPLES],
        title=CFG["app"]["title"],
        description=f"Cited answers from the dance notes<br>Model: {c['model']}",
        save_history=True,                      # past chats kept in the browser (sidebar)
        fill_height=True,
        flagging_mode="manual",                 # 👍/👎 on answers → _rag/feedback/ (future DPO pairs)
        flagging_options=["Like", "Dislike"],
        flagging_dir=str(RAG / "feedback"),
    )


def build(dashboard: bool = True) -> gr.Blocks:
    """Assemble the page: the chat as the first tab, the dashboard's four tabs after it. Separate from
    main() so tests can build it without starting a server."""
    if not dashboard or not (RAG / "dashboard.py").exists():   # a --chat-only Space build leaves it out
        return chat()
    import dashboard as D                       # here, not at the top: dashboard.py imports theme() from app
    talk = chat()                               # built outside the page below, so its Options panel and
    with gr.Blocks(title=CFG["app"]["title"], fill_height=True) as demo:   # inputs stay inside the chat
        with gr.Tabs(elem_id="mr-tabs"):
            with gr.Tab("Chat", elem_id="mr-chat-tab"):
                talk.render()
            D.tabs(demo)
    return demo


def default_host() -> str:
    """127.0.0.1 on the Mac; on Hugging Face Spaces (SPACE_ID is set there) the server must listen on
    all interfaces. GRADIO_SERVER_NAME, if set, wins either way."""
    if os.environ.get("GRADIO_SERVER_NAME"):
        return os.environ["GRADIO_SERVER_NAME"]
    return "0.0.0.0" if os.environ.get("SPACE_ID") else CFG["app"]["host"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=default_host())
    ap.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", CFG["app"]["port"])))
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    ap.add_argument("--chat-only", action="store_true", help="leave out the dashboard tabs")
    a = ap.parse_args()
    if a.share or a.host not in ("127.0.0.1", "localhost"):
        # others can open this site: hide server internals, dashboard read-only
        os.environ["MOVEMENTRAG_PUBLIC"] = "1"
    user, pw = os.environ.get("APP_USERNAME"), os.environ.get("APP_PASSWORD")
    # Open ChromaDB and load the embedding model now, so the first visitor doesn't wait ~20 s for it.
    collection(CFG["build"]["collection"])
    # .queue() lets several people chat at once (up to 8 answers generated in parallel)
    build(dashboard=not a.chat_only).queue(default_concurrency_limit=8).launch(
        server_name=a.host, server_port=a.port, share=a.share,
        auth=(user, pw) if user and pw else None,
        theme=theme(), css_paths=[CSS, RAG / "dashboard.css"])


if __name__ == "__main__":
    main()
