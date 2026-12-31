import sys
import chromadb
from providers import embed, generate

def main(question):
    col = chromadb.PersistentClient(path="chroma_db").get_collection("docs")
    res = col.query(query_embeddings=embed([question]), n_results=8)
    docs, metas = res["documents"][0], res["metadatas"][0]
    context = "\n\n".join(
        f"[{i+1}] ({m['source']}, p.{m['page']})\n{d}"
        for i, (d, m) in enumerate(zip(docs, metas)))
    prompt = (
        "Answer the question using ONLY the passages below. "
        "Cite passages like [1]. If the answer is not in the passages, say "
        "'I don't know based on the documents.'\n\n"
        f"Passages:\n{context}\n\nQuestion: {question}\nAnswer:")
    print(generate(prompt))
    print("\nSources:")
    for i, m in enumerate(metas):
        print(f"[{i+1}] {m['source']}, page {m['page']}")

if __name__ == "__main__":
    main(" ".join(sys.argv[1:]))
