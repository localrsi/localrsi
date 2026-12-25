"""Corpus ingestion: root confinement, no links, regular files, budgets before reads (11c, High)."""

from __future__ import annotations

import contextlib
import os
import pathlib
import sys
import tempfile
import time
import unittest
from unittest import mock

from _support import parts  # noqa: F401  (adds the package to sys.path)

from localrsi_pretrain_runner import corpus as C
from localrsi_pretrain_runner.__main__ import CORPUS_CLASSES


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

    def test_a_link_in_a_parent_of_the_root_is_refused(self):
        # 11d, High: only the last component was checked, so `alias/corpus` with `alias` a link
        # the user made reached another tree. Links owned by root in root-owned directories, as
        # `/var` and `/tmp` on macOS, are the only ones followed; this test runs below one.
        self.write("a.txt", b"x")
        alias = pathlib.Path(self.tmp.name, "alias")
        alias.symlink_to(pathlib.Path(self.tmp.name), target_is_directory=True)
        with self.assertRaises(C.CorpusError) as ctx:
            C.load_directory(alias / "corpus")
        self.assertEqual(ctx.exception.code, "corpus_symlink")
        self.assertEqual([d.doc_id for d in C.load_directory(self.root)], ["a.txt"])

    def test_a_directory_swapped_for_a_link_during_the_walk_is_never_followed(self):
        # 11d, High: a directory checked by path and then opened by path could be replaced by a
        # link in between. Each directory is opened relative to its parent's descriptor without
        # following links, and must be the one that was listed.
        outside = pathlib.Path(self.tmp.name, "outside")
        outside.mkdir()
        (outside / "secret.txt").write_bytes(b"never part of the corpus")
        self.write("prose/a.txt", b"x")
        real_open = os.open
        swapped: list[bool] = []

        def racing_open(path, flags, *args, **kwargs):
            if path == "prose" and kwargs.get("dir_fd") is not None and not swapped:
                swapped.append(True)
                (self.root / "prose").rename(self.root / "moved")
                (self.root / "prose").symlink_to(outside, target_is_directory=True)
            return real_open(path, flags, *args, **kwargs)

        with mock.patch.object(C.os, "open", racing_open):
            with self.assertRaises(C.CorpusError) as ctx:
                C.load_directory(self.root)
        self.assertTrue(swapped)
        self.assertIn(ctx.exception.code, ("corpus_symlink", "corpus_unreadable", "corpus_changed"))

    def test_every_listed_name_counts_against_one_entry_budget(self):
        # 11d, Medium: the entry cap was per directory, so many directories bypassed it. Hidden
        # top-level names are listed, so they count too.
        for d in ("a", "b", "c"):
            for f in ("1", "2", "3"):
                self.write(f"{d}/{f}.txt", b"x")
        self.write(".hidden", b"x")
        self.assertEqual(len(C.load_directory(self.root, max_entries=13)), 9)
        self.refused("corpus_too_large", max_entries=12)
        self.assertEqual(C.MAX_DIRECTORY_ENTRIES, 2 * C.MAX_DOCUMENTS)

    def test_special_files_are_refused(self):
        self.write("a.txt", b"x")
        os.mkfifo(self.root / "pipe")
        self.refused("corpus_special_file")

    def test_a_mount_point_is_known_by_its_device(self):
        # Astra 10b, as `fix4_13_a_mount_point_below_the_root_is_refused_by_its_device` in Rust: on
        # every machine /dev (macOS) or /proc (Linux) is another file system than /.
        root = os.stat("/")
        mounted = os.lstat("/proc" if sys.platform == "linux" else "/dev")
        self.assertNotEqual(mounted.st_dev, root.st_dev)
        with self.assertRaises(C.CorpusError) as ctx:
            C._on_device(mounted, root.st_dev)
        self.assertEqual(ctx.exception.code, "corpus_mount")
        C._on_device(mounted, mounted.st_dev)
        self.assertEqual(CORPUS_CLASSES["corpus_mount"], "security")

    def test_mounts_below_the_root_are_refused_before_they_are_opened(self):
        self.write("a.txt", b"x")
        self.write("prose/b.txt", b"y")
        self.assertEqual(len(C.load_directory(self.root)), 2)
        real, really_open, opened = os.scandir, os.open, []

        def opening(path, *args, **kwargs):
            opened.append(path)
            return really_open(path, *args, **kwargs)

        class Mounted:
            """A directory entry that lies on another device."""

            def __init__(self, entry: os.DirEntry[str]) -> None:
                self.name, self._entry = entry.name, entry

            def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
                st = self._entry.stat(follow_symlinks=follow_symlinks)
                return os.stat_result((*st[:2], st.st_dev + 1, *st[3:]))

        for mount in ("a.txt", "prose"):

            @contextlib.contextmanager
            def scandir(fd: int, mount: str = mount):
                with real(fd) as entries:
                    yield (Mounted(e) if e.name == mount else e for e in entries)

            with mock.patch.object(C.os, "scandir", scandir), mock.patch.object(C.os, "open", opening):
                self.refused("corpus_mount")
            self.assertNotIn(mount, opened)
            opened.clear()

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
