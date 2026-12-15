"""Compare the Gemini backend with the offline backend on the arXiv set. YOU run this (needs your own key).

    python eval/gemini_check.py DIR --estimate          # no network: how many API calls / tokens would this need?
    export GOOGLE_API_KEY=...                           # PowerShell: $env:GOOGLE_API_KEY="..."
    python eval/gemini_check.py DIR --n 20              # DEV split only; 2-4 calls per paper
    python eval/gemini_check.py DIR --n 20 --final      # test split (score once)

Token numbers are chars/4 estimates; check current Gemini pricing yourself.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import score_real as S
from mars.chunk import chunk_text
from mars.extract import MarsError, extract_text
from mars.pipeline import BATCH_CHARS, generate_metadata


def calls_for(text):
    n = len(text)
    chunks = chunk_text(text)
    return 1 if n <= BATCH_CHARS else (-(-n // BATCH_CHARS) + 2)   # batches + questions + final


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--final", action="store_true"); ap.add_argument("--estimate", action="store_true")
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.dir, "manifest.json")))
    items = [m for m in man if S.split_of(m["id"]) == ("test" if a.final else "dev")][: a.n]
    if a.estimate:
        calls, toks = [], []
        for m in items:
            try:
                t = extract_text(os.path.join(a.dir, m["file"]), ocr=False).text
            except MarsError:
                continue
            c = calls_for(t); calls.append(c)
            toks.append(len(t) // 4 * (1 if len(t) <= BATCH_CHARS else 2) + 600 * c)   # read once as chunks + once as evidence/summaries, rough
        print(json.dumps({"papers": len(items), "calls_per_paper_mean": sum(calls) / len(calls), "calls_total": sum(calls),
                          "approx_input_tokens_per_paper_mean": sum(toks) // len(toks), "approx_input_tokens_total": sum(toks)}, indent=1))
        return
    if not os.environ.get("GOOGLE_API_KEY"):
        sys.exit("GOOGLE_API_KEY is not set (export it yourself; this script never prints or stores it).")
    rows_g, rows_o = [], []
    for m in items:
        p = os.path.join(a.dir, m["file"])
        for backend, rows in (("gemini", rows_g), ("offline", rows_o)):
            try:
                r = generate_metadata(p, backend=backend)
            except MarsError as e:
                print("skip", m["id"], backend, e, file=sys.stderr); continue
            tk = {S.name_key(x) for x in m["authors"]}; pk = {S.name_key(x) for x in r["authors"]}
            rows.append(dict(t_exact=S.norm(r["title"]) == S.norm(m["title"]), t_f1=S.f1(r["title"] or "", m["title"]),
                             a_tp=len(tk & pk), a_pred=len(pk), a_true=len(tk)))
    def summ(rows):
        tp, pr, tr = (sum(r[k] for r in rows) for k in ("a_tp", "a_pred", "a_true"))
        P = tp / pr if pr else 0; R = tp / tr if tr else 0
        return {"n": len(rows), "title_exact": S.boot([r["t_exact"] for r in rows]), "title_token_F1": S.boot([r["t_f1"] for r in rows]),
                "authors_P_R_F1": [round(P, 3), round(R, 3), round(2 * P * R / (P + R), 3) if P + R else 0.0]}
    print(json.dumps({"split": "test" if a.final else "dev", "gemini": summ(rows_g), "offline": summ(rows_o)}, indent=1))


if __name__ == "__main__":
    main()
