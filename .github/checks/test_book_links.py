import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from book_links import check


class BookLinksTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.page = self.root / "en" / "index.html"
        chapter = self.root / "en" / "tools"
        chapter.mkdir(parents=True)
        (chapter / "index.html").write_text('<h1 id="math">Math</h1>', encoding="utf-8")

    def test_fixes_readme_with_query_and_anchor_without_changing_other_attributes(self):
        self.page.write_text(
            """<a title='href="ignored"' href='tools/README.html?x=1&amp;y=2#math'>math</a>
<a href="/agent_learning/en/tools/README.html#math">root link</a>
<a href="https://example.org/README.html">external</a>""",
            encoding="utf-8",
        )
        self.assertEqual(len(check(self.root, editions=("en",))), 2)
        self.assertEqual(check(self.root, fix=True, editions=("en",)), [])
        result = self.page.read_text(encoding="utf-8")
        self.assertIn('href="tools/index.html?x=1&amp;y=2#math"', result)
        self.assertIn('href="/agent_learning/en/tools/index.html#math"', result)
        self.assertIn("""title='href="ignored"'""", result)
        self.assertIn("https://example.org/README.html", result)

    def test_does_not_paper_over_missing_pages_or_anchors(self):
        self.page.write_text(
            '<a href="missing/README.html">lost</a><a href="tools/README.html#lost">bad anchor</a>',
            encoding="utf-8",
        )
        errors = check(self.root, fix=True, editions=("en",))
        self.assertEqual(len(errors), 2)
        self.assertIn("missing local target: missing/README.html", errors[0])
        self.assertIn("missing anchor: tools/index.html#lost", errors[1])
