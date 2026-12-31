import unicodedata
import json, pathlib, re, sys, time
import providers
from rag import TOP_K, answer, retrieve

REFUSALS = ["don't know", "do not know", "not in the passages", "cannot answer", "can't answer"]

def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = re.sub("[\u2010-\u2015\u2212-]", " ", s)
    return " ".join(s.lower().replace("\u2019", "'").split())

def keyword_ok(item, text):
    t = norm(text)
    found = [norm(k) in t for k in item["keywords"]]
    return all(found) if item["match"] == "all" else any(found)

def refused(text):
    t = norm(text)
    return any(r in t for r in REFUSALS)

def rate(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return f"{sum(vals)}/{len(vals)}" if vals else "n/a"

def main():
    retrieval_only = "--retrieval-only" in sys.argv
    items = json.load(open("eval_set.json"))
    rows = []
    for it in items:
        start = time.time()
        if retrieval_only:
            chunks, ans = retrieve(it["question"]), None
        else:
            ans, chunks = answer(it["question"])
        oos = it["type"] == "out_of_scope"
        row = {
            "id": it["id"], "type": it["type"], "question": it["question"],
            "pages": [c["page"] for c in chunks],
            "retrieval_hit": None if oos else keyword_ok(it, " ".join(c["text"] for c in chunks)),
            "answer_ok": None if ans is None else (refused(ans) if oos else keyword_ok(it, ans)),
            "answer": ans, "seconds": round(time.time() - start, 1),
        }
        rows.append(row)
        print(f"{row['id']:>2} retr={str(row['retrieval_hit']):5} ans={str(row['answer_ok']):5} "
              f"{row['seconds']:>5}s  {row['question'][:55]}")
    answerable = [r for r in rows if r["type"] == "answerable"]
    out_scope = [r for r in rows if r["type"] == "out_of_scope"]
    print(f"\nprovider={providers.PROVIDER} model={providers.model_name()} top_k={TOP_K}")
    print("retrieval hit rate (answerable):", rate(answerable, "retrieval_hit"))
    if not retrieval_only:
        print("answer correct (answerable):    ", rate(answerable, "answer_ok"))
        print("correct refusals (out of scope):", rate(out_scope, "answer_ok"))
    label = f"{providers.PROVIDER}_{providers.model_name()}_k{TOP_K}" + ("_retrieval" if retrieval_only else "")
    label = re.sub(r"[^A-Za-z0-9._-]", "-", label)
    pathlib.Path("eval_results").mkdir(exist_ok=True)
    pathlib.Path(f"eval_results/{label}.json").write_text(json.dumps(rows, indent=2))

if __name__ == "__main__":
    main()
