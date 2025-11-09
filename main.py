from langchain_ollama.llms import OllamaLLM
from vector import get_retriever


def _call_llm(model_or_name, prompt_text: str) -> str:
    # If caller passed a string model name, call Ollama CLI directly
    if isinstance(model_or_name, str):
        try:
            import subprocess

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
    try:
        return model(prompt_text)
    except Exception:
        pass
    try:
        return model.invoke(prompt_text)
    except Exception:
        pass
    try:
        out = model.generate([prompt_text])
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

    # Fallback: try ollama CLI using model attribute
    try:
        import subprocess

        model_name = None
        try:
            model_name = getattr(model, "model", None) or getattr(model, "model_name", None)
        except Exception:
            model_name = None

        if model_name:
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


model = OllamaLLM(model="llama3.2")
retriever = get_retriever()

template = """
You are an expert in answering questions about a pizza restaurant

Context: {context}

Question: {question}
"""

while True:
    print("\n\n-------------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question.strip().lower() == "q":
        break

    docs = retriever.get_relevant_documents(question)
    context = "\n---\n".join([getattr(d, "page_content", str(d)) for d in docs])
    prompt_text = template.format(context=context, question=question)
    result = _call_llm(model, prompt_text)
    print(result)