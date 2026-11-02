"""Unit tests for sentence-aware chunking."""
import ingest
from ingest import Unit, chunk_document, join_units, pack, to_units


def units(*sizes):
    return [Unit(f"s{i}.", page=1, para_start=(i == 0), ntok=n) for i, n in enumerate(sizes)]


def test_pack_never_exceeds_the_size_limit():
    for group in pack(units(40, 40, 40, 40, 40), size=100, overlap=0):
        assert sum(u.ntok for u in group) <= 100


def test_pack_keeps_every_sentence():
    us = units(30, 30, 30, 30)
    flat = [u for g in pack(us, size=70, overlap=0) for u in g]
    assert [u.text for u in flat] == [u.text for u in us]


def test_pack_carries_whole_sentences_as_overlap():
    groups = pack(units(30, 30, 30), size=70, overlap=35)
    # the last sentence of chunk 1 starts chunk 2
    assert groups[1][0].text == groups[0][-1].text


def test_pack_drops_overlap_that_would_not_fit():
    groups = pack(units(50, 60), size=100, overlap=50)
    assert [u.text for u in groups[1]] == ["s1."]


def test_to_units_marks_paragraph_starts():
    us = to_units([(3, "First sentence. Second one.\n\nNew paragraph.")], max_unit=1000)
    assert [u.para_start for u in us] == [True, False, True]
    assert all(u.page == 3 for u in us)


def test_join_units_restores_paragraph_breaks():
    us = to_units([(1, "One. Two.\n\nThree.")], max_unit=1000)
    assert join_units(us) == "One. Two.\n\nThree."


def test_chunk_document_repeats_header_and_records_metadata():
    doc = {"source": "art99.md", "header": "# Article 99: Penalties",
           "pages": [(1, "Fines apply. " * 50)]}
    out = chunk_document(doc, size=200, overlap=20)
    assert len(out) >= 1
    for i, c in enumerate(out):
        assert c["text"].startswith("# Article 99: Penalties")
        assert c["id"] == f"art99.md::{i}"
        assert c["metadata"]["title"] == "Article 99: Penalties"
        assert c["metadata"]["chunk_index"] == i


def test_load_documents_reads_markdown_headers(tmp_path):
    (tmp_path / "a.md").write_text("# Article 5: Prohibited\n\nBody text here.", encoding="utf-8")
    (tmp_path / "skip.csv").write_text("ignored", encoding="utf-8")
    docs = ingest.load_documents(str(tmp_path))
    assert len(docs) == 1
    assert docs[0]["header"] == "# Article 5: Prohibited"
    assert docs[0]["pages"] == [(1, "Body text here.")]
