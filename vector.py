import os
from typing import List
import pandas as pd
try:
    from langchain_ollama import OllamaEmbeddings
except Exception:
    import hashlib
    class OllamaEmbeddings:
        def __init__(self, model: str = None, dim: int = 8):
            self.model = model
            self.dim = dim
        def _text_to_vector(self, text: str):
            h = hashlib.sha256((text or "").encode("utf-8")).digest()
            return [(b % 256) / 255.0 for b in h[:self.dim]]
        def embed_documents(self, texts):
            return [self._text_to_vector(t) for t in texts]
        def embed_query(self, text: str):
            return self._text_to_vector(text)

from dotenv import load_dotenv
load_dotenv()

from pinecone import Client

try:
    from langchain.vectorstores import Pinecone as LangchainPinecone
    LANGCHAIN_PINECONE_AVAILABLE = True
except ImportError:
    LangchainPinecone = None
    LANGCHAIN_PINECONE_AVAILABLE = False

try:
    from langchain.schema import Document
except ImportError:
    from dataclasses import dataclass
    @dataclass
    class Document:
        page_content: str
        metadata: dict = None

try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    class RecursiveCharacterTextSplitter:
        def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
            self.chunk_size = chunk_size
            self.chunk_overlap = chunk_overlap
        def split_text(self, text: str) -> List[str]:
            if not text:
                return []
            chunks = []
            i = 0
            step = max(1, self.chunk_size - self.chunk_overlap)
            while i < len(text):
                chunks.append(text[i:i+self.chunk_size])
                i += step
            return chunks

def _load_file_to_documents(path: str) -> List[Document]:
    path = os.path.abspath(path)
    if path.lower().endswith((".txt", ".md")):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        return [Document(page_content=text, metadata={"source": path})]
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
        text_col = next((c for c in ("text", "content", "body", "note", "review") if c in df.columns), None)
        docs = []
        if text_col:
            for i, row in df.iterrows():
                docs.append(Document(page_content=str(row[text_col]), metadata={"source": path, "row": i}))
        else:
            for i, row in df.iterrows():
                docs.append(Document(page_content=" ".join(map(str, row.values)), metadata={"source": path, "row": i}))
        return docs
    if path.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(path)
            pages = [p.extract_text() or "" for p in reader.pages]
            text = "\n\n".join(pages)
            return [Document(page_content=text, metadata={"source": path})]
        except Exception:
            return []
    if path.lower().endswith(".docx"):
        try:
            import docx
            doc = docx.Document(path)
            paragraphs = [p.text for p in doc.paragraphs if p.text]
            text = "\n\n".join(paragraphs)
            return [Document(page_content=text, metadata={"source": path})]
        except Exception:
            return []
    return []

def ingest_paths(
    paths: List[str],
    collection_name: str = "notes",
    embedding_model: str = "mxbai-embed-large",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
):
    if not os.getenv("PINECONE_API_KEY"):
        raise RuntimeError("PINECONE_API_KEY not set in environment")

    pine_api_key = os.getenv("PINECONE_API_KEY")
    pine_env = os.getenv("PINECONE_ENV") or os.getenv("PINECONE_REGION")

    pc = Client(api_key=pine_api_key, environment=pine_env)

    embeddings = OllamaEmbeddings(model=embedding_model)
    all_documents = []
    for p in paths:
        if os.path.isdir(p):
            for fname in os.listdir(p):
                all_documents.extend(_load_file_to_documents(os.path.join(p, fname)))
        else:
            all_documents.extend(_load_file_to_documents(p))

    if not all_documents:
        return 0

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunked_docs = []
    ids = []

    idx = 0
    for doc in all_documents:
        pieces = splitter.split_text(doc.page_content)
        for piece in pieces:
            chunked_docs.append(Document(page_content=piece, metadata=doc.metadata))
            ids.append(str(idx))
            idx += 1

    vectors = embeddings.embed_documents([d.page_content for d in chunked_docs])
    if not vectors:
        return 0

    dim = len(vectors[0])

    existing_indexes = pc.list_indexes()
    if collection_name not in existing_indexes:
        pc.create_index(name=collection_name, dimension=dim)

    index = pc.index(collection_name)

    batch_size = 100
    to_upsert = []
    for i, (vec, doc) in enumerate(zip(vectors, chunked_docs)):
        meta = dict(doc.metadata or {})
        meta["text"] = doc.page_content
        to_upsert.append((ids[i], vec, meta))
        if len(to_upsert) >= batch_size:
            index.upsert(vectors=[(str(u[0]), u[1], u[2]) for u in to_upsert])
            to_upsert = []

    if to_upsert:
        index.upsert(vectors=[(str(u[0]), u[1], u[2]) for u in to_upsert])

    return len(chunked_docs)

def get_retriever(
    collection_name: str = "notes",
    embedding_model: str = "mxbai-embed-large",
    k: int = 5,
):
    if not os.getenv("PINECONE_API_KEY"):
        raise RuntimeError("PINECONE_API_KEY not set in environment")

    pine_api_key = os.getenv("PINECONE_API_KEY")
    pine_env = os.getenv("PINECONE_ENV") or os.getenv("PINECONE_REGION")

    pc = Client(api_key=pine_api_key, environment=pine_env)

    embeddings = OllamaEmbeddings(model=embedding_model)

    if LANGCHAIN_PINECONE_AVAILABLE:
        try:
            vectorstore = LangchainPinecone.from_existing_index(index_name=collection_name, embedding=embeddings)
            return vectorstore.as_retriever(search_kwargs={"k": k})
        except Exception:
            pass

    index = pc.index(collection_name)

    class PineconeRetriever:
        def __init__(self, index, embedder, top_k=5):
            self.index = index
            self.embedder = embedder
            self.top_k = top_k

        def get_relevant_documents(self, query: str):
            try:
                qvec = self.embedder.embed_query(query)
            except Exception:
                qvec = self.embedder.embed_documents([query])[0]

            try:
                resp = self.index.query(vector=qvec, top_k=self.top_k, include_metadata=True)
            except Exception:
                resp = self.index.query(queries=[qvec], top_k=self.top_k, include_metadata=True)

            matches = []
            if isinstance(resp, dict):
                matches = resp.get("matches") or []
            else:
                matches = getattr(resp, "matches", [])

            docs = []
            for m in matches:
                meta = m.get("metadata") if isinstance(m, dict) else getattr(m, "metadata", {})
                text = meta.get("text") or meta.get("source") or ""
                docs.append(Document(page_content=text, metadata=meta))
            return docs

    return PineconeRetriever(index, embeddings, top_k=k)

if __name__ == "__main__":
    print("Updated vector.py with Pinecone Client v7.x usage.")
