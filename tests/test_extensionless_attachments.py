"""A file whose name does not say what it is gets the parser its bytes call for.

Old Zotero snapshots are often stored under the page title with no extension
("Whistle blowing Preventive strategies"), or under the URL's script name
("retrieve.cgi"), and some PDFs are too. Read by suffix alone, an HTML
snapshot was indexed as raw markup and a PDF as binary noise.
"""

from pathlib import Path

import pytest

from zotero_mcp import extract
from zotero_mcp.local_db import _source_for_path

HTML = (
    '<!DOCTYPE HTML PUBLIC "-//W3C//DTD HTML 4.01 Transitional//EN">\n'
    "<html><head><title>Document View</title><style>p {color: red}</style></head>"
    "<body><p>Whistle blowing is a preventive strategy.</p></body></html>"
)


@pytest.fixture
def snapshot(tmp_path) -> Path:
    path = tmp_path / "Whistle blowing Preventive strategies"
    path.write_text(HTML, encoding="utf-8")
    return path


def test_an_extensionless_html_snapshot_is_read_as_html(snapshot):
    doc = extract.extract_file(snapshot)
    assert "Whistle blowing is a preventive strategy." in doc.text
    assert "<!DOCTYPE" not in doc.text and "<p>" not in doc.text and "color: red" not in doc.text


@pytest.mark.parametrize("name", ["retrieve.cgi", "article.php", "Is business ethics an oxymoron"])
def test_html_under_an_unknown_suffix_is_read_as_html(tmp_path, name):
    path = tmp_path / name
    path.write_text("\ufeff\n  <html lang='en'><body>Body text</body></html>", encoding="utf-8")
    assert extract._extraction_kind(path) == "html"
    assert _source_for_path(path) == "html"


def test_an_extensionless_pdf_is_read_as_pdf(tmp_path, monkeypatch):
    path = tmp_path / "fulltext"
    path.write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n")
    seen = []
    monkeypatch.setattr(extract, "extract_pdf", lambda p, **k: seen.append(p))
    extract.extract_file(path)
    assert seen == [path]
    assert _source_for_path(path) == "pdf"


def test_the_fingerprint_follows_the_sniffed_kind(snapshot, tmp_path):
    pdf = tmp_path / "download.ashx"
    pdf.write_bytes(b"%PDF-1.7\n")
    assert extract.extraction_fingerprint(snapshot, pdf_max_pages=50).startswith("html;")
    assert extract.extraction_fingerprint(pdf, pdf_max_pages=50).startswith("pdf;")


def test_plain_text_under_an_unknown_suffix_stays_text(tmp_path):
    path = tmp_path / "README"
    path.write_text("Notes on <html> tags and %PDF- headers, mid-sentence.\n", encoding="utf-8")
    assert extract._extraction_kind(path) == "text"
    assert _source_for_path(path) == "file"


def test_a_known_suffix_is_not_second_guessed(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("<html><body>kept as typed</body></html>", encoding="utf-8")
    assert extract._extraction_kind(notes) == "text"


def test_a_missing_file_falls_back_to_the_suffix(tmp_path):
    assert extract._extraction_kind(tmp_path / "gone") == "text"
    assert extract._extraction_kind(tmp_path / "gone.pdf") == "pdf"
