import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

from rankmill.data import FILES, download


class FakeResponse:
    """Stand-in for urlopen's response: context manager with read()."""

    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_zip(root: Path) -> bytes:
    path = root / "scifact.zip"
    with ZipFile(path, "w") as archive:
        for name in FILES:
            archive.writestr("scifact/" + name, f"content of {name}")
    return path.read_bytes()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.target = self.root / "scifact"

    def _patched(self, payload, digest=None):
        # Patch the opener and the expected checksum: no network access,
        # and the fake archive is "the" SciFact zip for the test.
        return mock.patch.multiple(
            "rankmill.data",
            urlopen=mock.Mock(return_value=FakeResponse(payload)),
            SHA256=digest or hashlib.sha256(payload).hexdigest(),
        )

    def test_matching_checksum_extracts_the_four_files(self):
        payload = make_zip(self.root)
        with self._patched(payload):
            download(self.target)
        self.assertTrue(self.target.is_dir())
        for name in FILES:
            self.assertEqual(
                (self.target / name).read_text(), f"content of {name}"
            )

    def test_checksum_mismatch_leaves_no_dataset_folder(self):
        payload = make_zip(self.root)
        with self._patched(payload, digest="0" * 64):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                download(self.target)
        self.assertFalse(self.target.exists())
        # Nothing half extracted next to the target either.
        self.assertEqual(
            [p.name for p in self.root.iterdir() if p.name != "scifact.zip"], []
        )

    def test_existing_folder_is_rejected_without_fetching(self):
        self.target.mkdir()
        opener = mock.Mock()
        with mock.patch.multiple("rankmill.data", urlopen=opener, SHA256="0" * 64):
            with self.assertRaisesRegex(ValueError, "already exists"):
                download(self.target)
        opener.assert_not_called()

    def test_existing_plain_file_fails_without_clobbering(self):
        self.target.write_text("keep me", encoding="utf-8")
        opener = mock.Mock()
        with mock.patch.multiple("rankmill.data", urlopen=opener, SHA256="0" * 64):
            with self.assertRaises(ValueError) as caught:
                download(self.target)
        message = str(caught.exception)
        self.assertIn(str(self.target), message)
        self.assertIn("not a directory", message)
        self.assertEqual(self.target.read_text(encoding="utf-8"), "keep me")
        opener.assert_not_called()

    def test_existing_empty_folder_reports_missing_files(self):
        self.target.mkdir()
        opener = mock.Mock()
        with mock.patch.multiple("rankmill.data", urlopen=opener, SHA256="0" * 64):
            with self.assertRaises(ValueError) as caught:
                download(self.target)
        message = str(caught.exception)
        self.assertIn(str(self.target), message)
        for name in FILES:
            self.assertIn(name, message)
        opener.assert_not_called()

    def test_existing_incomplete_folder_reports_missing_files(self):
        self.target.mkdir()
        (self.target / "corpus.jsonl").write_text("{}", encoding="utf-8")
        opener = mock.Mock()
        with mock.patch.multiple("rankmill.data", urlopen=opener, SHA256="0" * 64):
            with self.assertRaises(ValueError) as caught:
                download(self.target)
        message = str(caught.exception)
        self.assertIn(str(self.target), message)
        self.assertNotIn("corpus.jsonl", message)
        for name in FILES[1:]:
            self.assertIn(name, message)
        opener.assert_not_called()

    def test_complete_existing_dataset_skips_download(self):
        for name in FILES:
            path = self.target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"existing {name}", encoding="utf-8")
        opener = mock.Mock()
        with mock.patch.multiple("rankmill.data", urlopen=opener, SHA256="0" * 64):
            download(self.target)
        opener.assert_not_called()
        for name in FILES:
            self.assertEqual(
                (self.target / name).read_text(encoding="utf-8"), f"existing {name}"
            )
