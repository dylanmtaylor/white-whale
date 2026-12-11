"""Documentation hygiene: every dated note is tagged and indexed, and every relative Markdown link resolves.

tools/gen_notes_index.py renders docs/notes/README.md from the status tag at the top of each note;
tools/check_links.py checks relative links and anchors across the repository (target/ excluded).
"""
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import check_links  # noqa: E402
import gen_notes_index  # noqa: E402


class Notes(unittest.TestCase):
    def test_every_note_has_a_status_tag(self):
        notes = [p for p in (REPO / "docs" / "notes").glob("*.md") if p.name != "README.md"]
        self.assertTrue(notes)
        for p in notes:
            with self.subTest(note=p.name):
                self.assertTrue(p.read_text().startswith("<!-- status: "), "first line must be the status tag")
                gen_notes_index.parse(p)  # raises Fail on a bad status, missing conclusion or date

    def test_every_note_is_indexed(self):
        index = (REPO / "docs" / "notes" / "README.md").read_text()
        for p in gen_notes_index.note_files():
            rel = p.name if p.parent.name == "notes" else f"../{p.name}"
            with self.subTest(note=p.name):
                self.assertIn(f"]({rel})", index)

    def test_index_is_current(self):
        with redirect_stderr(io.StringIO()) as err:
            sys.argv = ["gen_notes_index.py", "--check"]
            rc = gen_notes_index.main()
        self.assertEqual(rc, 0, err.getvalue())

    def test_only_long_lived_docs_stay_at_the_top_of_docs(self):
        allowed = {"README.md", "engine.md", "serving.md", "testing.md", "dashboard.md", "requirements.md", "setup.md",
                   "operate.md", "workstation.md", "names.md",
                   "glossary.md", "documentation-guidelines.md"}
        for p in (REPO / "docs").glob("*.md"):
            if p.name in allowed:
                continue
            with self.subTest(doc=p.name):
                # A dated note may wait at the top of docs/ for another branch; it must still be tagged.
                self.assertTrue(p.read_text().startswith("<!-- status: "), f"move {p.name} to docs/notes/")


class Links(unittest.TestCase):
    def test_relative_links_and_anchors_resolve(self):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            rc = check_links.main([])
        self.assertEqual(rc, 0, out.getvalue())

    def test_checker_catches_a_broken_link_and_anchor(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=REPO) as d:
            md = Path(d) / "x.md"
            md.write_text("# Title\n\n[a](missing.md) [b](#title) [c](#nope) `[d](inside-code.md)`\n\n```\n[e](fenced.md)\n```\n")
            errors = check_links.check_file(md)
        self.assertEqual(len(errors), 2, errors)
        self.assertIn("missing target missing.md", errors[0])
        self.assertIn("no anchor #nope", errors[1])


if __name__ == "__main__":
    unittest.main()
