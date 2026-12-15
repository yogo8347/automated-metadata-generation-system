"""Score the offline backend on REAL arXiv papers (ground truth = arXiv's own title/author records).

    python eval/score_real.py DIR            # dev split only (use this while changing heuristics)
    python eval/score_real.py DIR --final    # test split, ONCE (refuses to run twice unless --force)
    python eval/score_real.py DIR --ocr 6    # OCR quality on N rasterised papers (needs Tesseract)

DIR holds manifest.json (id, title, authors, abstract, file) and the PDFs.
Split: sha1(id) parity. Settings are only ever chosen/looked at on dev.
"""
import argparse, difflib, hashlib, io, json, os, re, sys, unicodedata
import numpy as np
from mars import offline
from mars.extract import MarsError, extract_text


def split_of(pid): return "dev" if int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 2 == 0 else "test"
def norm(s): return re.sub(r"[^a-z0-9 ]", "", unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()).strip()
def toks(s): return norm(s).split()
def name_key(n):
    t = toks(n); return (t[-1], t[0][0]) if len(t) >= 2 else (t[0] if t else "", "")


def f1(a, b):
    a, b = toks(a), toks(b)
    from collections import Counter
    c = sum((Counter(a) & Counter(b)).values())
    return 0.0 if not c else 2 * c / (len(a) + len(b))


def boot(vals, B=2000, seed=0):
    v = np.asarray(vals, float); rng = np.random.default_rng(seed)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def evaluate(items, root, use_properties):
    rows = []
    for m in items:
        try:
            ex = extract_text(os.path.join(root, m["file"]), ocr=False, use_properties=use_properties)
        except MarsError:   # damaged file: counts as a failure (no prediction), not skipped
            from mars.extract import Extraction
            ex = Extraction(text="", file_type="pdf")
        title, tsrc = offline.guess_title(ex); authors, asrc = offline.guess_authors(ex, title)
        lines = [l.strip() for l in ex.text.splitlines() if l.strip()]
        base_title = lines[0] if lines else ""
        tk = {name_key(a) for a in m["authors"]}; pk = {name_key(a) for a in authors}
        rows.append(dict(
            id=m["id"], title_pred=title, title_true=m["title"], tsrc=tsrc,
            t_exact=norm(title) == norm(m["title"]), t_fuzzy=difflib.SequenceMatcher(None, norm(title), norm(m["title"])).ratio() >= 0.9,
            t_f1=f1(title or "", m["title"]),
            b_exact=norm(base_title) == norm(m["title"]), b_f1=f1(base_title, m["title"]),
            a_tp=len(tk & pk), a_pred=len(pk), a_true=len(tk), a_pred_names=authors[:3], a_true_names=m["authors"][:3]))
    return rows


def summarize(rows):
    tp, pr, tr = (sum(r[k] for r in rows) for k in ("a_tp", "a_pred", "a_true"))
    P = tp / pr if pr else 0.0; R = tp / tr if tr else 0.0
    return {"n": len(rows),
            "title_exact": boot([r["t_exact"] for r in rows]), "title_fuzzy>=0.9": boot([r["t_fuzzy"] for r in rows]),
            "title_token_F1": boot([r["t_f1"] for r in rows]),
            "baseline_first_line_exact": boot([r["b_exact"] for r in rows]), "baseline_first_line_token_F1": boot([r["b_f1"] for r in rows]),
            "authors_P_R_F1": [round(P, 3), round(R, 3), round(2 * P * R / (P + R), 3) if P + R else 0.0],
            "authors_empty_baseline_F1": 0.0}


def ocr_eval(items, root, n):
    import pymupdf, pytesseract
    from PIL import Image
    from collections import Counter
    from mars.extract import _tesseract_available
    assert _tesseract_available(), "Tesseract not found"
    rec, prec, sim = [], [], []
    for m in items[:n]:
        d = pymupdf.open(os.path.join(root, m["file"]))
        if len(d) == 0:
            continue
        pg = d[1] if len(d) > 1 else d[0]
        ref = pg.get_text()
        img = Image.open(io.BytesIO(pg.get_pixmap(dpi=200).tobytes("png")))
        hyp = pytesseract.image_to_string(img)
        a, b = Counter(toks(ref)), Counter(toks(hyp)); c = sum((a & b).values())
        rec.append(c / max(sum(a.values()), 1)); prec.append(c / max(sum(b.values()), 1))
        sim.append(difflib.SequenceMatcher(None, norm(ref)[:3000], norm(hyp)[:3000]).ratio())
    return {"pages": len(rec), "word_recall": boot(rec), "word_precision": boot(prec), "char_similarity": boot(sim)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--ocr", type=int, default=0); ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.dir, "manifest.json")))
    split = "test" if a.final else "dev"
    items = [m for m in man if split_of(m["id"]) == split]
    lock = os.path.join(a.dir, "TEST_SCORED.json")
    if a.final and os.path.exists(lock) and not a.force:
        sys.exit("test split already scored once (see TEST_SCORED.json); refusing to score again")
    if a.ocr:
        print(json.dumps(ocr_eval([m for m in man if split_of(m["id"]) == "test"], a.dir, a.ocr) if a.final else ocr_eval(items, a.dir, a.ocr), indent=1)); return
    out = {"split": split, "n_papers_total": len(man)}
    for label, up in (("with_pdf_properties", True), ("layout_and_text_only", False)):
        rows = evaluate(items, a.dir, up); out[label] = summarize(rows)
        if a.show and not a.final:
            print("---", label)
            for r in rows[: a.show]:
                print(f"{r['id']} [{r['tsrc']}] pred={r['title_pred']!r}\n    true={r['title_true']!r} | authors pred={r['a_pred_names']} true={r['a_true_names']}")
    print(json.dumps(out, indent=1))
    if a.final: json.dump(out, open(lock, "w"), indent=1)


if __name__ == "__main__":
    main()
