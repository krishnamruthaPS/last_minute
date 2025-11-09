"""Gradio GUI for uploading notes, ingesting to Chroma, and chatting locally.

Usage:
  python web_app.py

This will launch a local Gradio app you can open in your browser.
"""

import os
import tempfile
from typing import List

import gradio as gr
from langchain_ollama.llms import OllamaLLM

import vector


DEFAULT_DB = "./chroma_langchain_db"


def save_uploaded_files(files) -> List[str]:
    # gradio provides a list of tuples (name, temp_path)
    saved = []
    for f in files:
        # f is a dict with 'name' and 'mime_type' and 'tempfile'
        src = f["name"] if isinstance(f, dict) and "name" in f else None
        # Gradio file entries may be filenames or TemporaryFile-like; handle common cases
        if isinstance(f, dict) and "tempfile" in f:
            tmp = f["tempfile"]
            dest = os.path.join(tempfile.gettempdir(), os.path.basename(tmp.name))
            with open(tmp.name, "rb") as r, open(dest, "wb") as w:
                w.write(r.read())
            saved.append(dest)
        else:
            # fallback: assume f is a path
            try:
                saved.append(str(f))
            except Exception:
                continue
    return saved


def ingest(files, db_dir=DEFAULT_DB, collection="notes"):
    if not files:
        return "No files uploaded."
    paths = save_uploaded_files(files)
    # `vector.ingest_paths` currently uses Pinecone and does not accept a
    # `persist_directory` argument. Call it with the supported args only.
    added = vector.ingest_paths(paths=paths, collection_name=collection)
    return f"Ingested {added} chunks into collection '{collection}'"


def _call_llm(model_or_name, prompt_text: str) -> str:
    """Call an LLM wrapper or the Ollama CLI.

    model_or_name may be:
      - an LLM wrapper object (langchain_ollama OllamaLLM)
      - a string model name (e.g., "llama3.2") to call via `ollama generate`
    """
    # If caller passed a string model name, call Ollama CLI directly
    if isinstance(model_or_name, str):
        try:
            import subprocess

            # Send prompt on stdin which works across Ollama CLI versions
            # Some Ollama versions behave differently when stdin is provided
            # via subprocess; use a temporary file and pass it as stdin which
            # mirrors piping: `echo prompt | ollama run model`.
            import tempfile as _tempfile
            tf = _tempfile.NamedTemporaryFile(delete=False)
            try:
                tf.write(prompt_text.encode("utf-8"))
                tf.flush()
                tf.close()
                with open(tf.name, "rb") as stdin_f:
                    proc = subprocess.run(["ollama", "run", model_or_name], stdin=stdin_f, capture_output=True, text=False, timeout=180)
                if proc.returncode == 0:
                    try:
                        return proc.stdout.decode("utf-8").strip()
                    except Exception:
                        return proc.stdout.decode(errors="replace").strip()
                try:
                    err = proc.stderr.decode("utf-8")
                except Exception:
                    err = proc.stderr.decode(errors="replace")
                raise RuntimeError(f"Ollama CLI failed: {err.strip()}")
            finally:
                try:
                    import os as _os

                    _os.unlink(tf.name)
                except Exception:
                    pass
        except FileNotFoundError:
            raise RuntimeError("Ollama CLI not found. Install Ollama or provide a callable LLM.")

    model = model_or_name
    # try callable
    try:
        return model(prompt_text)
    except Exception:
        pass
    # try invoke
    try:
        return model.invoke(prompt_text)
    except Exception:
        pass
    # try generate
    try:
        out = model.generate([prompt_text])
        # try to extract text
        if hasattr(out, "generations"):
            gens = out.generations[0]
            if isinstance(gens, list):
                return gens[0].text
            if hasattr(gens, "text"):
                return gens.text
        if isinstance(out, list) and hasattr(out[0], "text"):
            return out[0].text
        return str(out)
    except Exception:
        pass

    # As a last resort, try calling the Ollama CLI using model attribute or model_name
    try:
        import subprocess

        model_name = None
        try:
            model_name = getattr(model, "model", None) or getattr(model, "model_name", None)
        except Exception:
            model_name = None

        if model_name:
            # Use a temporary file and pass as stdin (mirrors echo | ollama run)
            import tempfile as _tempfile
            tf = _tempfile.NamedTemporaryFile(delete=False)
            try:
                tf.write(prompt_text.encode("utf-8"))
                tf.flush()
                tf.close()
                with open(tf.name, "rb") as stdin_f:
                    proc = subprocess.run(["ollama", "run", str(model_name)], stdin=stdin_f, capture_output=True, text=False, timeout=180)
                if proc.returncode == 0:
                    try:
                        return proc.stdout.decode("utf-8").strip()
                    except Exception:
                        return proc.stdout.decode(errors="replace").strip()
                try:
                    err = proc.stderr.decode("utf-8")
                except Exception:
                    err = proc.stderr.decode(errors="replace")
                raise RuntimeError(f"Ollama CLI failed: {err.strip()}")
            finally:
                try:
                    import os as _os

                    _os.unlink(tf.name)
                except Exception:
                    pass
    except FileNotFoundError:
        raise RuntimeError("Ollama CLI not found. Install Ollama or provide a callable LLM.")
    except Exception:
        pass

    raise RuntimeError("Unable to call LLM - unsupported interface")


def chat(question, db_dir=DEFAULT_DB, collection="notes", k=5, model_name="llama3.2"):
    if not question:
        return "",
    # `vector.get_retriever` uses Pinecone and does not accept a
    # `persist_directory` argument. Pass supported args only.
    retriever = vector.get_retriever(collection_name=collection, k=k)
    try:
        docs = retriever.get_relevant_documents(question)
    except Exception:
        try:
            docs = retriever.invoke(question)
        except Exception:
            docs = []

    if not docs:
        return "No relevant documents found. Try adding more notes."

    context = "\n---\n".join([getattr(d, "page_content", str(d)) for d in docs])
    template = (
        "You are a helpful assistant. Use the following context to answer the question.\n\n"
        "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer concisely and cite sources when available."
    )
    prompt_text = template.format(context=context, question=question)
    # Call the LLM via model name (CLI) where possible for more reliable local execution
    resp = _call_llm(model_name, prompt_text)
    return resp


def build_ui():
    with gr.Blocks() as demo:
        gr.Markdown("# Local Notes Assistant (RAG)\nUpload notes, ingest them locally, then ask questions.")

        with gr.Row():
            file_in = gr.File(file_count="multiple", label="Upload files (.txt, .md, .csv)")
            ingest_btn = gr.Button("Ingest files")
        ingest_out = gr.Textbox(label="Ingest status")

        with gr.Row():
            q_in = gr.Textbox(label="Question", placeholder="Ask something about your notes...")
            ask_btn = gr.Button("Ask")
        answer_out = gr.Textbox(label="Answer", lines=10)

        ingest_btn.click(fn=ingest, inputs=[file_in], outputs=[ingest_out])
        ask_btn.click(fn=chat, inputs=[q_in], outputs=[answer_out])

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch()
