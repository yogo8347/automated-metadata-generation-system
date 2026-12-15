"""Download the PDFs listed in eval/arxiv_manifest.json (arXiv-hosted, open access) into DIR, politely.

    python eval/fetch_arxiv.py DIR        # ~60 PDFs, ~180 MB, resumable; arXiv rate-limits (HTTP 429) so it backs off
"""
import json, os, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(__file__)


def get(url, tries=8):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "doc-metadata-eval/0.1"})
            return urllib.request.urlopen(req, timeout=900).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(60 * (i + 1))


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    man = json.load(open(os.path.join(HERE, "arxiv_manifest.json"), encoding="utf-8"))
    for m in man:
        m["file"] = m["id"].replace("/", "_") + ".pdf"
        p = os.path.join(out, m["file"])
        if not os.path.exists(p):
            data = get(f"https://export.arxiv.org/pdf/{m['id']}")
            if not data.startswith(b"%PDF") or b"%%EOF" not in data[-1024:]:
                print("incomplete/not a pdf, skipped:", m["id"]); continue
            open(p, "wb").write(data); print("got", m["file"]); time.sleep(8)
    json.dump([m for m in man if os.path.exists(os.path.join(out, m["file"]))], open(os.path.join(out, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
