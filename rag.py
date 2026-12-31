import os
import chromadb
from providers import embed, generate

TOP_K = int(os.getenv("TOP_K", "8"))
NO_ANSWER = "I don't know based on the documents."
_col = None

def _collection():
    global _col
    if _col is None:
        _col = chromadb.PersistentClient(path="chroma_db").get_collection("docs")
    return _col

def retrieve(question, k=None):
    res = _collection().query(query_embeddings=embed([question]), n_results=k or TOP_K)
    return [{"text": d, "source": m["source"], "page": m["page"]}
            for d, m in zip(res["documents"][0], res["metadatas"][0])]

def build_prompt(question, chunks):
    context = "\n\n".join(
        f"[{i+1}] ({c['source']}, p.{c['page']})\n{c['text']}" for i, c in enumerate(chunks))
    return (
        "Answer the question using ONLY the passages below. Cite passages like [1]. "
        f"If the answer is not in the passages, say '{NO_ANSWER}' "
        "Do not repeat the passage headers.\n\n"
        f"Passages:\n{context}\n\nQuestion: {question}\nAnswer:")

def answer(question, k=None):
    chunks = retrieve(question, k)
    return generate(build_prompt(question, chunks)), chunks
