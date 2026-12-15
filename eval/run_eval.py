"""Evaluate the offline backend on synthetic documents. Choose settings on dev, score test ONCE.

    python eval/run_eval.py [--n 120] [--out eval/results.json]
"""
import argparse, json, os, random, re, sys, tempfile
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import synth
from mars import offline
from mars.extract import extract_text
from mars.pipeline import generate_metadata

FORMATS = [".txt", ".docx", ".pdf"]
norm = lambda s: re.sub(r"\s+", " ", (s or "").lower()).strip(" .")


def build(split, n, seed, tmp):
    rng = random.Random(seed); items = []
    for i in range(n):
        d = synth.make_doc(rng, split); ext = FORMATS[i % 3]
        p = os.path.join(tmp, f"{split}_{i}{ext}"); synth.write(d, p); items.append((d, p, ext))
    return items


def kw_recall(pred, truth):
    """Fraction of planted phrases whose words ALL appear among the words of the predicted keywords
    (word-level so a unigram baseline is not penalised for being unable to emit phrases)."""
    pw = {w for k in pred for w in k.split()}
    return float(np.mean([all(w in pw for w in t.split()) for t in truth]))


def first_line_title(ex):
    l = [x.strip() for x in ex.text.splitlines() if x.strip()]
    return l[0] if l else ""


def baseline_keywords(text, n=8):
    from collections import Counter
    toks = [t.lower() for t in offline.TOKEN.findall(text)]
    return [w for w, _ in Counter(t for t in toks if t not in offline.STOPWORDS and len(t) > 2).most_common(n)]


def score(items, min_bigram, bw=1.5):
    rows = []
    for d, p, ext in items:
        ex = extract_text(p)
        title, _ = offline.guess_title(ex); authors, _ = offline.guess_authors(ex, title)
        kws = offline.keywords(ex.text, min_bigram=min_bigram, bigram_weight=bw)
        bkw = baseline_keywords(ex.text)
        truth_wc = len(synth.true_text(d).split())
        rows.append(dict(
            ext=ext,
            title=norm(title) == norm(d["title"]), title_base=norm(first_line_title(ex)) == norm(d["title"]),
            a_tp=len(set(authors) & set(d["authors"])), a_pred=len(authors), a_true=len(d["authors"]),
            kw=kw_recall(kws, d["keywords"]),
            kw_base=kw_recall(bkw, d["keywords"]),
            wc_err=(len(ex.text.split()) - truth_wc) / truth_wc))
    return rows


def boot(vals, fn=np.mean, B=2000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(vals, float)
    bs = [fn(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]
    return float(fn(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def prf(rows):
    tp, pr, tr = (sum(r[k] for r in rows) for k in ("a_tp", "a_pred", "a_true"))
    P = tp / pr if pr else 0.0; R = tp / tr if tr else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=120); ap.add_argument("--out")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        dev = build("dev", a.n, 1, tmp); test = build("test", a.n, 2, tmp)
        grid = [(mb, bw) for mb in (2, 3, 4) for bw in (1.5, 3.0, 5.0, 8.0)]
        dev_scores = {f"min_bigram={mb},weight={bw}": float(np.mean([r["kw"] for r in score(dev, mb, bw)])) for mb, bw in grid}
        best_key = max(dev_scores, key=lambda k: (dev_scores[k], k))
        best = tuple(float(x.split("=")[1]) for x in best_key.split(","))
        print("dev keyword recall by setting:", {k: round(v, 3) for k, v in dev_scores.items()}, "-> chosen", best_key)
        rows = score(test, int(best[0]), best[1])   # test scored exactly once
        res = {"n_test": len(rows), "chosen": best_key, "dev_scores": dev_scores}
        res["title_exact"] = boot([r["title"] for r in rows]); res["title_first_line_baseline"] = boot([r["title_base"] for r in rows])
        P, R, F = prf(rows); res["authors_P_R_F1"] = [P, R, F]
        res["authors_F1_ci"] = boot(list(range(len(rows))), fn=lambda ix: prf([rows[int(i)] for i in ix])[2])
        res["authors_empty_baseline_F1"] = 0.0
        res["keyword_recall"] = boot([r["kw"] for r in rows]); res["keyword_recall_unigram_baseline"] = boot([r["kw_base"] for r in rows])
        res["word_count_rel_error_by_format"] = {}
        for ext in FORMATS:
            e = [abs(r["wc_err"]) for r in rows if r["ext"] == ext]
            res["word_count_rel_error_by_format"][ext] = {"mean_abs": float(np.mean(e)), "max_abs": float(np.max(e)), "n": len(e)}
    print(json.dumps(res, indent=2))
    if a.out: json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
