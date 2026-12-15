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
