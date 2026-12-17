"""An attachment whose file is missing must not count as "already attached".

Zotero can hold an attachment item with no file behind it: a sync that never
brought the file down leaves the item, its filename and an empty storage
folder. Matching on the filename alone made zotero_attach_file and
zotero_add_item skip the upload, so the item kept no readable file, and made
zotero_library_coverage count the item as having a PDF.
"""

import hashlib
import types

import pytest
from conftest import DummyContext, FakeZotero

from zotero_mcp import server
from zotero_mcp.tools import _helpers, discovery, write


@pytest.fixture
def dummy_ctx():
    return DummyContext()


@pytest.fixture
def remote(monkeypatch):
    """Web-API mode: no local storage folder to look in."""
    monkeypatch.setattr(_helpers, "_local_storage_dir", lambda: None)


@pytest.fixture
def storage(tmp_path, monkeypatch):
    """Local mode with Zotero's storage folder at tmp_path/storage."""
    root = tmp_path / "storage"
    root.mkdir()
    monkeypatch.setattr(_helpers, "_local_storage_dir", lambda: root)
    return root


class FakeZoteroForAttach(FakeZotero):
    def __init__(self):
        super().__init__()
        self.attachments = []

    def item_template(self, item_type, linkmode=None):
        template = super().item_template(item_type)
        if linkmode:
            template["linkMode"] = linkmode
        return template

    def attachment_both(self, files, parentid=None, **kwargs):
        self.attachments.append({"files": files, "parentid": parentid})
        return {"success": [{"key": "ATCH0001"}], "failure": [], "unchanged": []}


def _patch_write_client(monkeypatch, fake):
    monkeypatch.setattr(_helpers, "_get_write_client", lambda ctx: (fake, fake))


def _stored(key, filename, md5=None):
    data = {"itemType": "attachment", "linkMode": "imported_file",
            "contentType": "application/pdf", "filename": filename}
    if md5:
        data["md5"] = md5
    return {"key": key, "data": data}


def _linked(key, path):
    return {"key": key, "data": {"itemType": "attachment", "linkMode": "linked_file",
                                 "contentType": "application/pdf", "path": path}}


def _md5(content):
    return hashlib.md5(content).hexdigest()


# ---------------------------------------------------------------------------
# _attachment_has_file
# ---------------------------------------------------------------------------


class TestAttachmentHasFile:
    def test_remote_stored_child_without_md5_has_no_file(self, remote):
        assert _helpers._attachment_has_file(_stored("SHELL001", "a.pdf")) is False

    def test_remote_stored_child_with_md5_has_file(self, remote):
        assert _helpers._attachment_has_file(_stored("ATT00001", "a.pdf", md5="abc")) is True

    def test_local_file_on_disk_without_md5_has_file(self, storage):
        # A library that never syncs files has no md5 on any attachment.
        (storage / "ATT00001").mkdir()
        (storage / "ATT00001" / "a.pdf").write_bytes(b"%PDF")
        assert _helpers._attachment_has_file(_stored("ATT00001", "a.pdf")) is True

    def test_local_only_a_fulltext_cache_has_no_file(self, storage):
        (storage / "SHELL001").mkdir()
        (storage / "SHELL001" / ".zotero-ft-cache").write_text("text")
        assert _helpers._attachment_has_file(_stored("SHELL001", "a.pdf")) is False

    def test_local_md5_without_download_has_file(self, storage):
        # "Download files as needed": the server holds it, the disk not yet.
        assert _helpers._attachment_has_file(_stored("ATT00001", "a.pdf", md5="abc")) is True

    def test_local_linked_file_missing_target_has_no_file(self, storage, tmp_path):
        assert _helpers._attachment_has_file(_linked("LINK0001", str(tmp_path / "gone.pdf"))) is False

    def test_remote_linked_file_cannot_be_told(self, remote):
        assert _helpers._attachment_has_file(_linked("LINK0001", "/nowhere/a.pdf")) is None


# ---------------------------------------------------------------------------
# zotero_attach_file
# ---------------------------------------------------------------------------


class TestAttachFileOverEmptyShell:
    def test_uploads_when_same_name_attachment_has_no_file(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "Anderson 1991.pdf"
        pdf.write_bytes(b"%PDF-1.4 real")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("SHELL001", "Anderson 1991.pdf")]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert len(fake.attachments) == 1
        assert "File attached" in result
        assert "SHELL001" in result and "no file" in result

    def test_skips_when_same_name_attachment_has_the_file(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        content = b"%PDF-1.4 real"
        pdf = tmp_path / "Anderson 1991.pdf"
        pdf.write_bytes(content)
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("ATT00001", "Anderson 1991.pdf", md5=_md5(content))]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert fake.attachments == []
        assert "already present" in result and "ATT00001" in result

    def test_same_name_other_content_uploads_and_keeps_the_old_one(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "smith-2020.pdf"
        pdf.write_bytes(b"%PDF-1.4 corrected")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("OLDATT01", "smith-2020.pdf", md5=_md5(b"%PDF-1.4 old"))]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert len(fake.attachments) == 1
        assert "File attached" in result
        assert "OLDATT01" in result and "different content" in result

    def test_local_unsynced_file_on_disk_still_dedupes(
        self, tmp_path, storage, monkeypatch, dummy_ctx
    ):
        content = b"%PDF-1.4 real"
        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(content)
        (storage / "ATT00001").mkdir()
        (storage / "ATT00001" / "a.pdf").write_bytes(content)
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("ATT00001", "a.pdf")]  # never synced: no md5
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert fake.attachments == []
        assert "already present" in result

    def test_local_unsynced_file_with_other_content_uploads(
        self, tmp_path, storage, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(b"%PDF-1.4 new")
        (storage / "ATT00001").mkdir()
        (storage / "ATT00001" / "a.pdf").write_bytes(b"%PDF-1.4 old")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("ATT00001", "a.pdf")]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert len(fake.attachments) == 1
        assert "ATT00001" in result and "different content" in result


class TestAttachLinkedFile:
    def test_link_to_another_file_with_the_same_name_is_created(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "new" / "smith-2020.pdf"
        pdf.parent.mkdir()
        pdf.write_bytes(b"%PDF")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_linked("LINK0001", str(tmp_path / "old" / "smith-2020.pdf"))]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(
            item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx
        )

        assert len(fake.created) == 1, result

    def test_link_to_the_same_file_is_not_repeated(self, tmp_path, remote, monkeypatch, dummy_ctx):
        pdf = tmp_path / "smith-2020.pdf"
        pdf.write_bytes(b"%PDF")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_linked("LINK0001", str(pdf))]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(
            item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx
        )

        assert fake.created == []
        assert "already present" in result and "LINK0001" in result

    def test_a_stored_shell_does_not_block_a_link(self, tmp_path, remote, monkeypatch, dummy_ctx):
        pdf = tmp_path / "smith-2020.pdf"
        pdf.write_bytes(b"%PDF")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("SHELL001", "smith-2020.pdf")]
        _patch_write_client(monkeypatch, fake)

        server.attach_file(item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx)

        assert len(fake.created) == 1


# ---------------------------------------------------------------------------
# zotero_add_item (local file onto a reused item)
# ---------------------------------------------------------------------------


class _Reused(str):
    key = "ITEM1"
    status = "reused"


def _drive_add_from_file(monkeypatch, fake, pdf):
    _patch_write_client(monkeypatch, fake)
    import zotero_mcp.pdf_utils as pdf_utils

    monkeypatch.setattr(pdf_utils, "doi_from_pdf", lambda p: ("10.1/x", "one"))
    monkeypatch.setattr(write, "add_by_doi", lambda **kw: _Reused("Item reused: `ITEM1`"))
    return write.add_from_file(file_path=str(pdf), ctx=DummyContext())


class TestAddFromFileOntoReusedItem:
    def test_uploads_over_an_empty_shell(self, tmp_path, remote, monkeypatch):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 real")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("SHELL001", "paper.pdf")]

        result = _drive_add_from_file(monkeypatch, fake, pdf)

        assert len(fake.attachments) == 1, result
        assert "SHELL001" in result

    def test_skips_when_the_file_is_there(self, tmp_path, remote, monkeypatch):
        content = b"%PDF-1.4 real"
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(content)
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("ATT00001", "paper.pdf", md5=_md5(content))]

        result = _drive_add_from_file(monkeypatch, fake, pdf)

        assert fake.attachments == []
        assert "already present" in result


# ---------------------------------------------------------------------------
# zotero_library_coverage
# ---------------------------------------------------------------------------


def _parent(key):
    return {"key": key, "data": {"key": key, "itemType": "journalArticle", "title": "T"}}


class TestCoverageIgnoresEmptyShells:
    def test_remote_shell_is_not_a_pdf(self, remote):
        children = {"PAR00001": [_stored("SHELL001", "a.pdf")]}
        assert discovery._item_has_pdf(children, _parent("PAR00001")) is False

    def test_remote_stored_pdf_counts(self, remote):
        children = {"PAR00001": [_stored("ATT00001", "a.pdf", md5="abc")]}
        assert discovery._item_has_pdf(children, _parent("PAR00001")) is True

    def test_local_file_on_disk_counts_without_md5(self, storage):
        (storage / "ATT00001").mkdir()
        (storage / "ATT00001" / "a.pdf").write_bytes(b"%PDF")
        children = {"PAR00001": [_stored("ATT00001", "a.pdf")]}
        assert discovery._item_has_pdf(children, _parent("PAR00001")) is True

    def test_linked_pdf_that_cannot_be_checked_counts(self, remote):
        children = {"PAR00001": [_linked("LINK0001", "/elsewhere/a.pdf")]}
        assert discovery._item_has_pdf(children, _parent("PAR00001")) is True

    def test_standalone_shell_is_not_a_pdf(self, remote):
        item = _stored("SHELL001", "a.pdf")
        assert discovery._item_has_pdf({}, item) is False

    def test_coverage_report_lists_the_shell_item_as_missing(self, remote, monkeypatch):
        zot = FakeZotero()
        zot._items = [_parent("PAR00001")]
        zot._children = {"PAR00001": [_stored("SHELL001", "a.pdf")]}
        zot.items = types.MethodType(
            lambda self, start=None, limit=None, **kw: self._items[start or 0:(start or 0) + (limit or 100)], zot
        )
        monkeypatch.setattr("zotero_mcp.client.get_zotero_client", lambda: zot)
        out = discovery.library_coverage(ctx=DummyContext())
        assert "Missing PDF: 1" in out
