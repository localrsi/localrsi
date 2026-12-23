"""Corpus ingestion: root confinement, no links, regular files, budgets before reads (11c, High)."""

from __future__ import annotations

import os
import pathlib
import tempfile
import time
import unittest

from _support import parts  # noqa: F401  (adds the package to sys.path)

from localrsi_pretrain_runner import corpus as C


class DirectoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name, "corpus")
        self.root.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write(self, rel: str, data: bytes) -> pathlib.Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def refused(self, code: str, **budgets) -> None:
        with self.assertRaises(C.CorpusError) as ctx:
            C.load_directory(self.root, **budgets)
        self.assertEqual(ctx.exception.code, code)

    def test_ids_domains_and_hidden_entries(self):
        self.write("a.txt", b"root file")
        self.write("prose/b.txt", b"prose file")
        self.write("prose/deep/c.txt", b"deep file")
        self.write(".git/config", b"skipped")
        self.write("prose/.keep", b"kept: only top-level dot entries are skipped")
        docs = C.load_directory(self.root)
        self.assertEqual(
            [(d.doc_id, d.domain) for d in docs],
            [
                ("a.txt", "default"),
                ("prose/.keep", "prose"),
                ("prose/b.txt", "prose"),
                ("prose/deep/c.txt", "prose"),
            ],
        )
        self.assertEqual(docs[0].data, b"root file")

    def test_a_symlinked_root_is_refused(self):
        self.write("a.txt", b"x")
        link = pathlib.Path(self.tmp.name, "link")
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(C.CorpusError) as ctx:
            C.load_directory(link)
        self.assertEqual(ctx.exception.code, "corpus_symlink")

    def test_symlinks_below_the_root_are_refused(self):
        outside = pathlib.Path(self.tmp.name, "secret.txt")
        outside.write_bytes(b"outside the root")
        self.write("a.txt", b"x")
        (self.root / "leak.txt").symlink_to(outside)
        self.refused("corpus_symlink")
        (self.root / "leak.txt").unlink()
        (self.root / "dir-link").symlink_to(pathlib.Path(self.tmp.name), target_is_directory=True)
        self.refused("corpus_symlink")

    def test_special_files_are_refused(self):
        self.write("a.txt", b"x")
        os.mkfifo(self.root / "pipe")
        self.refused("corpus_special_file")

    def test_budgets_are_checked_before_reading(self):
        self.write("a.txt", b"x" * 1000)
        self.write("b.txt", b"y" * 1000)
        self.refused("corpus_too_large", max_file_bytes=999)
        self.refused("corpus_too_large", max_total_bytes=1500)
        self.refused("corpus_too_large", max_documents=1)
        self.assertEqual(len(C.load_directory(self.root, max_total_bytes=2000)), 2)

    def test_a_file_is_not_a_root(self):
        path = self.write("a.txt", b"x")
        with self.assertRaises(C.CorpusError) as ctx:
            C.load_directory(path)
        self.assertEqual(ctx.exception.code, "corpus_not_directory")


class SyntheticTest(unittest.TestCase):
    def test_generation_is_linear(self):
        # 11c Medium: every appended sentence re-summed all earlier ones.
        started = time.perf_counter()
        (doc,) = C.synthetic(0, 1, 1_000_000)
        self.assertEqual(len(doc.data), 1_000_000)
        self.assertLess(time.perf_counter() - started, 5.0)
        self.assertEqual(C.synthetic(3, 9, 320), C.synthetic(3, 9, 320))

    def test_sizes_and_types_are_bounded(self):
        for args in ((0, 0, 320), (0, 10, 0), (0, True, 320), (0, 10, "320"), (-1, 10, 320),
                     (0, C.MAX_SYNTHETIC_DOCUMENTS + 1, 1), (0, 2000, C.MAX_SYNTHETIC_SIZE)):  # fmt: skip
            with self.assertRaises(C.CorpusError, msg=args):
                C.synthetic(*args)


class RecordsTest(unittest.TestCase):
    def test_types_are_checked_not_coerced(self):
        good = C.from_records([{"doc_id": "a", "text": "hello", "domain": "prose"}])
        self.assertEqual((good[0].doc_id, good[0].data, good[0].domain), ("a", b"hello", "prose"))
        for bad in (
            {"doc_id": 1, "text": "x"},
            {"doc_id": "a", "text": 5},
            {"doc_id": "a", "text": "x", "domain": ""},
            {"doc_id": "a", "text": "x", "extra": 1},
            {"doc_id": "", "text": "x"},
            {"doc_id": "a", "text": "\ud800"},
        ):
            with self.assertRaises(C.CorpusError, msg=bad):
                C.from_records([bad])
        with self.assertRaises(C.CorpusError):
            C.from_records({"doc_id": "a"})
        with self.assertRaises(C.CorpusError):
            C.from_records([{"doc_id": f"d{i}", "text": "x" * 10} for i in range(5)], max_total_bytes=20)


if __name__ == "__main__":
    unittest.main()
