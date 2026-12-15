import json, random
import docx, pymupdf, pytest
import synth
from mars import offline
from mars.chunk import chunk_text
from mars.cli import main
from mars.extract import MarsError, extract_text
from mars.pipeline import generate_metadata, parse_llm_json, clean_llm_fields, _batches
from mars.retrieve import BM25, retrieve

DOC = synth.make_doc(random.Random(5), "test")


def mk(tmp_path, ext, d=DOC):
    p = tmp_path / f"doc{ext}"; synth.write(d, str(p)); return str(p)


@pytest.mark.parametrize("ext", [".txt", ".docx", ".pdf"])
def test_formats_extract_and_wordcount(tmp_path, ext):
    r = generate_metadata(mk(tmp_path, ext))
    truth = len(synth.true_text(DOC).split())
    assert r["file_type"] == ext[1:]
    assert abs(r["word_count"] - truth) / truth < 0.02   # pdf page-number footers add a few words
    assert r["title"] == DOC["title"]
    assert set(r["authors"]) == set(DOC["authors"])


def test_errors_are_friendly(tmp_path):
    with pytest.raises(MarsError, match="not found"): extract_text(str(tmp_path / "x.pdf"))
    (tmp_path / "a.xyz").write_text("hi"); (tmp_path / "e.txt").write_text("")
    with pytest.raises(MarsError, match="Unsupported"): extract_text(str(tmp_path / "a.xyz"))
    with pytest.raises(MarsError, match="empty"): extract_text(str(tmp_path / "e.txt"))
    (tmp_path / "bad.docx").write_bytes(b"not a zip"); (tmp_path / "bad.pdf").write_bytes(b"not a pdf at all")
    with pytest.raises(MarsError): extract_text(str(tmp_path / "bad.docx"))
    with pytest.raises(MarsError): extract_text(str(tmp_path / "bad.pdf"))
    (tmp_path / "old.doc").write_bytes(b"x")
    with pytest.raises(MarsError, match="docx"): extract_text(str(tmp_path / "old.doc"))


def test_cp1252_txt_warns(tmp_path):
    p = tmp_path / "a.txt"; p.write_bytes("caf\xe9 au lait is a drink people enjoy in the morning".encode("cp1252"))
    assert any("Windows-1252" in w for w in extract_text(str(p)).warnings)


def test_scanned_pdf_warns_without_ocr(tmp_path):
    pdf = pymupdf.open(); pg = pdf.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False); pix.clear_with(200)
    pg.insert_image(pymupdf.Rect(50, 50, 300, 300), pixmap=pix); pdf.save(tmp_path / "s.pdf")
    r = generate_metadata(str(tmp_path / "s.pdf"), ocr=False)
    assert any("scanned" in w for w in r["warnings"]) and any("little text" in w for w in r["warnings"])


def test_junk_pdf_properties_ignored(tmp_path):
    pdf = pymupdf.open(); pg = pdf.new_page()
    pg.insert_text((50, 80), "Real Title Of The Paper", fontsize=20)
    pg.insert_text((50, 120), "Body text goes here and keeps going for several more words ok.", fontsize=10)
    pdf.set_metadata({"title": "(anonymous)", "author": "(anonymous)"}); pdf.save(tmp_path / "a.pdf")
    r = generate_metadata(str(tmp_path / "a.pdf"))
    assert r["title"] == "Real Title Of The Paper" and r["authors"] == []


def test_title_line_is_not_an_author():
    # regression: title-cased first line used to be reported as the author
    from mars.extract import Extraction
    ex = Extraction(text="Automated Metadata Generation\nObjective: build a system that works well.", file_type="txt")
    assert offline.guess_authors(ex, None)[0] == []
    ex2 = Extraction(text="Some Title Here\nBy Ada Lovelace and Alan Turing\nBody text.", file_type="txt")
    assert offline.guess_authors(ex2, "Some Title Here")[0] == ["Ada Lovelace", "Alan Turing"]


def test_chunking_invariants():
    text = "\n\n".join(" ".join(f"w{i}x{j}" for j in range(60)) for i in range(40))
    ch = chunk_text(text, 1250, 250)
    assert all(len(c) <= 1250 for c in ch) and len(ch) > 1
    assert {w for w in text.split()} <= {w for c in ch for w in c.split()}    # nothing lost
    assert chunk_text("   ") == []
    assert chunk_text("x" * 5000, 1000, 100) and all(len(c) <= 1000 for c in chunk_text("x" * 5000, 1000, 100))
    with pytest.raises(ValueError): chunk_text("a", 100, 100)


def test_bm25_finds_needle_and_first_chunk_kept():
    chunks = ["alpha beta gamma"] * 5 + ["the zebra crossing rules"] + ["delta"] * 4
    assert BM25(chunks).top("zebra crossing", 1) == [5]
    assert retrieve(chunks, ["zebra"], k=1) == [0, 5]
    assert retrieve(chunks, ["zebra"], k=1, always_first=False) == [5]


class FakeLLM:
    name = "fake"
    def __init__(self, final): self.final, self.prompts = final, []
    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.final if "metadata librarian" in prompt else "What is the title?\nWho are the authors?\nWhat is the topic?"


def long_txt(tmp_path):
    p = tmp_path / "long.txt"; p.write_text(synth.true_text(synth.make_doc(random.Random(3), "dev")) * 3); return str(p)


def test_llm_path_uses_real_summaries_and_overrides_wordcount(tmp_path):
    p = long_txt(tmp_path)
    llm = FakeLLM('```json\n{"title":"LLM Title","authors":["A B"],"keywords":["k1"],"summary":"s","word_count":999999,"junk":1}\n```')
    r = generate_metadata(p, llm=llm)
    assert r["title"] == "LLM Title" and r["authors"] == ["A B"] and r["generator"]["model"] == "fake"
    assert r["word_count"] != 999999 and "junk" not in r                    # LLM cannot set word_count
    q_prompt = [x for x in llm.prompts if "search questions" in x][0]
    assert "{combined_summaries}" not in q_prompt and "Summarise" not in q_prompt   # summaries inlined
    assert len(q_prompt) > 300


def test_llm_bad_json_falls_back_to_offline(tmp_path):
    r = generate_metadata(long_txt(tmp_path), llm=FakeLLM("sorry I cannot"))
    assert r["title"] and any("valid JSON" in w for w in r["warnings"])


def test_llm_failure_is_an_error_not_silent(tmp_path):
    class Boom(FakeLLM):
        def generate(self, prompt): raise MarsError("quota")
    with pytest.raises(MarsError): generate_metadata(long_txt(tmp_path), llm=Boom(""))


def test_parsers():
    assert parse_llm_json('x {"a": 1} y') == {"a": 1}
    with pytest.raises(ValueError): parse_llm_json("nothing")
    c, probs = clean_llm_fields({"title": 5, "authors": "bob", "keywords": ["a", " "]})
    assert c["keywords"] == ["a"] and len(probs) == 2
    assert len(_batches(["x" * 100] * 10, 250)) == 5


def test_gemini_requires_env_key(monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MarsError, match="GOOGLE_API_KEY"): generate_metadata(mk(tmp_path, ".txt"), backend="gemini")


def test_cli(tmp_path, capsys):
    p = mk(tmp_path, ".txt")
    assert main(["extract", p]) == 0
    assert json.loads(capsys.readouterr().out)["title"] == DOC["title"]
    assert main(["extract", p, str(tmp_path / "missing.pdf"), "--out-dir", str(tmp_path / "o")]) == 1
    assert (tmp_path / "o" / "doc.metadata.json").exists()


# ---- real-world layout behaviours found by scoring on arXiv papers ----
def _pdf(tmp_path, items, name="t.pdf", meta=None):
    """items: (x, y, text, fontsize, rotate)"""
    pdf = pymupdf.open(); pg = pdf.new_page()
    for x, y, t, sz, rot in items:
        pg.insert_text((x, y), t, fontsize=sz, rotate=rot)
    if meta: pdf.set_metadata(meta)
    pdf.save(tmp_path / name); return str(tmp_path / name)


def test_wrapped_title_same_size_as_authors_and_margin_stamp(tmp_path):
    p = _pdf(tmp_path, [
        (50, 100, "Practical Conformer: Optimizing Size and Speed", 12, 0),
        (50, 113, "of Conformer for On-Device ASR", 12, 0),          # tight spacing: still the title
        (50, 140, "Rami Botros*, Anmol Gulati, Tara N. Sainath", 12, 0),   # bigger gap: author block
        (50, 180, "Abstract", 10, 0),
        (560, 300, "arXiv:2304.00171v1 [cs.CL] 31 Mar 2023", 20, 90),     # rotated margin stamp, biggest font
        (50, 200, "We study conformer models for speech recognition and report results on several tasks here.", 10, 0)])
    r = generate_metadata(p)
    assert r["title"] == "Practical Conformer: Optimizing Size and Speed of Conformer for On-Device ASR"
    assert r["authors"] == ["Rami Botros", "Anmol Gulati", "Tara N. Sainath"]


def test_title_tail_is_not_an_author_and_hyphen_join(tmp_path):
    p = _pdf(tmp_path, [(50, 100, "Alignment of Remote-", 16, 0), (50, 119, "Refocusing Systems", 16, 0),
                        (50, 150, "WENZHI HONG,1 HUGH SPARKS,1 AND CHRIS DUNSBY,1,*", 12, 0),
                        (50, 175, "1Photonics Group, Imperial College London", 9, 0)])
    r = generate_metadata(p)
    assert r["title"] == "Alignment of Remote-Refocusing Systems"
    assert r["authors"] == ["Wenzhi Hong", "Hugh Sparks", "Chris Dunsby"]


def test_authors_one_per_line_with_affiliations(tmp_path):
    t = tmp_path / "a.txt"
    t.write_text("Learning Things With Care\nTailia Malloy\nRensselaer Polytechnic Institute\nmallot@rpi.edu\n"
                 "Tim Klinger\nIBM Research AI\nAbstract\nBody text body text body text body text body text.\nSkip Me Please\n")
    assert offline.guess_authors(extract_text(str(t)), "Learning Things With Care")[0] == ["Tailia Malloy", "Tim Klinger"]


def test_abstract_used_as_summary():
    text = ("Title Here\nAda Lovelace\nAbstract\n" + "We propose a method that works well on many tasks and data sets. " * 4
            + "\n\nKeywords: x\n1 Introduction\nOther text.")
    a = offline.find_abstract(text)
    assert a and a.startswith("We propose") and "Keywords" not in a and "Introduction" not in a
    assert offline.find_abstract("No heading here at all. " * 30) is None


def test_ocr_noise_is_not_a_title():
    assert not offline._looks_clean("�oahelper In/problems/OTEWMOAXNZUXIDA/st")
    assert not offline._looks_clean("http://example.com/x")
    assert offline._looks_clean("Hierarchical Vision Transformers: A Study")


def test_real_ocr_on_image_only_pdf(tmp_path):
    from mars.extract import _tesseract_available
    if not _tesseract_available():
        pytest.skip("Tesseract not installed")
    src = _pdf(tmp_path, [(50, 100, "The quick brown fox jumps over the lazy dog near the river bank", 20, 0)], "src.pdf")
    pix = pymupdf.open(src)[0].get_pixmap(dpi=200)
    img = pymupdf.open(); pg = img.new_page(); pg.insert_image(pg.rect, pixmap=pix); img.save(tmp_path / "scan.pdf")
    ex = extract_text(str(tmp_path / "scan.pdf"))
    assert ex.ocr_pages == [1] and "quick brown fox" in ex.text.lower()


def test_cover_page_title_set_low_on_page_with_mixed_sizes(tmp_path):
    p = _pdf(tmp_path, [(50, 500, "Making great", 22, 0), (50, 560, "decisions", 68, 0),
                        (50, 640, "Two experts discuss new research and tools for decision makers.", 10, 0),
                        (50, 100, "A note about the experts who wrote this piece for readers.", 8, 0),
                        (50, 300, "More ordinary body text appears here in a smaller font size for readers.", 9, 0)])
    assert generate_metadata(p)["title"] == "Making great decisions"


def test_junk_is_not_an_author_name():
    for bad in ("A P R I L", "Stanford\u2019s Chip Heath", "Stanford\ufffds Chip Heath"):
        assert offline.parse_author_line(bad) == []
    assert offline.parse_author_line("Ada Lovelace, Alan M. Turing and Grace Hopper") == ["Ada Lovelace", "Alan M. Turing", "Grace Hopper"]
