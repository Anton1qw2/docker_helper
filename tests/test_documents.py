import os
import tempfile
import unittest
from pathlib import Path

from doc_helper.documents import Documents


class DocumentsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        self.root = self.workspace / "docs"
        self.root.mkdir()
        self.documents = Documents(self.root)

    def write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
        return path

    def link(self, relative, target, *, directory=False):
        try:
            (self.root / relative).symlink_to(target, target_is_directory=directory)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"Symlinks are unavailable: {exc}")

    def test_lists_immediate_directories_and_markdown_files(self):
        self.write("Главная.md", "# Главная")
        self.write("Guides/More/Setup.md", "# Setup")
        self.write("Guides/Tips.MD", "# Tips")
        self.write("notes.txt", "Ignored")
        self.assertEqual(self.documents.list_docs(), {
            "directory": ".",
            "directories": ["Guides"],
            "documents": ["Главная.md"],
            "truncated": False,
        })
        self.assertEqual(self.documents.list_docs("./Guides/"), {
            "directory": "Guides",
            "directories": ["Guides/More"],
            "documents": ["Guides/Tips.MD"],
            "truncated": False,
        })

    def test_search_is_literal_recursive_and_uses_unicode_case_folding(self):
        self.write("Guides/More/Setup.md", "Intro\nДля настройки нужна Straße.\nUse [literal].")
        self.write("notes.txt", "STRASSE")
        self.write("Other.md", "STRASSE elsewhere")
        result = self.documents.search_docs("STRASSE", directory="Guides")
        self.assertEqual(result["matches"], [{
            "path": "Guides/More/Setup.md",
            "line": 2,
            "text": "Для настройки нужна Straße.",
        }])
        self.assertFalse(result["truncated"])
        self.assertEqual(self.documents.search_docs("[literal]")["matches"][0]["line"], 3)
        self.assertEqual(self.documents.search_docs("настройки")["matches"][0]["line"], 2)
        path_search = self.documents.search_docs("more/SETUP")
        self.assertEqual(path_search["paths"], ["Guides/More/Setup.md"])
        self.assertEqual(path_search["matches"], [])

    def test_read_ranges_and_edits(self):
        path = self.write("Пример.md", "\ufeffFirst\r\nВторая\rThird\nFourth")
        result = self.documents.read_doc("Пример.md", start_line=2, line_count=2)
        self.assertEqual(result, {
            "path": "Пример.md",
            "start_line": 2,
            "end_line": 3,
            "text": "Вторая\nThird\n",
            "truncated": True,
        })
        self.assertEqual(self.documents.read_doc("Пример.md")["text"], "First\nВторая\nThird\nFourth")
        self.assertEqual(self.documents.read_doc("Пример.md", start_line=5)["end_line"], 4)
        path.write_text("Updated", encoding="utf-8")
        self.assertEqual(self.documents.read_doc("Пример.md")["text"], "Updated")
        self.assertEqual(len(self.documents.search_docs("updated")["matches"]), 1)

    def test_validates_paths_and_line_arguments(self):
        self.write("One.md", "Content")
        self.write("One.txt", "Content")
        for path in ["../One.md", "folder/../../One.md", "/One.md", "C:/One.md", "folder\\One.md"]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.documents.read_doc(path)
        with self.assertRaises(ValueError):
            self.documents.read_doc("One.txt")
        with self.assertRaises(FileNotFoundError):
            self.documents.read_doc("missing.md")
        with self.assertRaises(NotADirectoryError):
            self.documents.list_docs("One.md")
        for start_line in (0, True, 2.5):
            with self.subTest(start_line=start_line), self.assertRaises(ValueError):
                self.documents.read_doc("One.md", start_line=start_line)
        with self.assertRaises(ValueError):
            self.documents.read_doc("One.md", line_count=0)
        with self.assertRaises(ValueError):
            self.documents.search_docs(" ")

    def test_reads_requested_line_past_four_mibibytes(self):
        self.write("Large.md", "x" * (4 * 1024 * 1024 + 17) + "\r\nLa dernière ligne")
        self.assertEqual(self.documents.read_doc("Large.md", start_line=2, line_count=1), {
            "path": "Large.md",
            "start_line": 2,
            "end_line": 2,
            "text": "La dernière ligne",
            "truncated": False,
        })

    def test_blocks_symlinks_to_outside_root_and_non_markdown_targets(self):
        outside = self.workspace / "outside"
        outside.mkdir()
        secret = outside / "secret.md"
        secret.write_text("secret", encoding="utf-8")
        hidden = self.write("notes.txt", "secret")
        self.link("escape.md", secret)
        self.link("escape", outside, directory=True)
        self.link("notes.md", hidden)
        with self.assertRaises(ValueError):
            self.documents.read_doc("escape.md")
        with self.assertRaises(ValueError):
            self.documents.read_doc("escape/secret.md")
        with self.assertRaises(ValueError):
            self.documents.list_docs("escape")
        with self.assertRaises(FileNotFoundError):
            self.documents.read_doc("notes.md")
        self.assertEqual(self.documents.list_docs()["documents"], [])
        self.assertEqual(self.documents.list_docs()["directories"], [])
        self.assertEqual(self.documents.search_docs("secret")["matches"], [])

    def test_supports_internal_symlinks_without_recursing_into_links(self):
        document = self.write("Guides/One.md", "Lorem ipsum")
        self.link("Alias.md", document)
        self.link("Alias", document.parent, directory=True)
        self.link("Guides/Loop", self.root, directory=True)
        self.assertEqual(self.documents.read_doc("Alias.md")["text"], "Lorem ipsum")
        self.assertEqual(self.documents.list_docs("Alias")["documents"], ["Alias/One.md"])
        self.assertEqual(
            [match["path"] for match in self.documents.search_docs("lorem")["matches"]],
            ["Alias.md", "Guides/One.md"],
        )

    def test_bounds_listing_matches_and_excerpts(self):
        for index in range(101):
            self.write(f"{index:03d}.md", "hit\n")
        listing = self.documents.list_docs()
        self.assertEqual(len(listing["documents"]), 100)
        self.assertTrue(listing["truncated"])

        search = self.documents.search_docs("hit")
        self.assertEqual(len(search["matches"]), 50)
        self.assertTrue(search["truncated"])
        path_search = self.documents.search_docs(".md")
        self.assertEqual(len(path_search["paths"]), 50)
        self.assertTrue(path_search["truncated"])
        self.write("Long.md", "đ" * 25_000 + "Needle\nAnother line")
        snippet = self.documents.search_docs("needle")["matches"][0]["text"]
        self.assertIn("Needle", snippet)
        self.assertLessEqual(len(snippet), 240)
        excerpt = self.documents.read_doc("Long.md")
        self.assertEqual(len(excerpt["text"]), 20_000)
        self.assertEqual(excerpt["end_line"], 1)
        self.assertTrue(excerpt["truncated"])

        self.write("Many.md", "line\n" * 201)
        excerpt = self.documents.read_doc("Many.md", line_count=1000)
        self.assertEqual(excerpt["end_line"], 200)
        self.assertTrue(excerpt["truncated"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "FIFOs require Unix")
    def test_ignores_special_files_with_markdown_names(self):
        os.mkfifo(self.root / "fifo.md")
        self.assertEqual(self.documents.list_docs()["documents"], [])
        self.assertEqual(self.documents.search_docs("anything")["matches"], [])
        with self.assertRaises(FileNotFoundError):
            self.documents.read_doc("fifo.md")


if __name__ == "__main__":
    unittest.main()
