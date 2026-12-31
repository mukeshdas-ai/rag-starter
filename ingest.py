import pathlib
import chromadb
from pypdf import PdfReader
from providers import embed

CHUNK_WORDS, OVERLAP = 250, 40

def chunk(text):
    words = text.split()
    for i in range(0, len(words), CHUNK_WORDS - OVERLAP):
        piece = " ".join(words[i:i + CHUNK_WORDS])
        if piece:
            yield piece

def main(folder="docs"):
    col = chromadb.PersistentClient(path="chroma_db").get_or_create_collection(
        "docs", metadata={"hnsw:space": "cosine"})
    for pdf in sorted(pathlib.Path(folder).glob("*.pdf")):
        ids, docs, metas = [], [], []
        for p, page in enumerate(PdfReader(str(pdf)).pages, start=1):
            for n, c in enumerate(chunk(page.extract_text() or "")):
                ids.append(f"{pdf.name}-p{p}-c{n}")
                docs.append(c)
                metas.append({"source": pdf.name, "page": p})
        for i in range(0, len(docs), 32):
            col.upsert(ids=ids[i:i+32], documents=docs[i:i+32],
                       metadatas=metas[i:i+32], embeddings=embed(docs[i:i+32]))
        print(f"{pdf.name}: {len(docs)} chunks")

if __name__ == "__main__":
    main()
