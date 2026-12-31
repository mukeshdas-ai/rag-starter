import sys
from rag import answer

def main(question):
    text, chunks = answer(question)
    print(text)
    print("\nSources:")
    for i, c in enumerate(chunks, 1):
        print(f"[{i}] {c['source']}, page {c['page']}")

if __name__ == "__main__":
    main(" ".join(sys.argv[1:]))
