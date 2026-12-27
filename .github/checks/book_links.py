"""Normalize mdBook chapter-home links and validate the generated site."""

import argparse
from html import escape, unescape
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit, urlunsplit

# Consume complete attributes so href-like text inside another value is not rewritten.
ATTRIBUTE = re.compile(r"""([^\s=/<>]+)(?:\s*=\s*("[^"]*"|'[^']*'|[^\s>]+))?""")
LINK_ATTRIBUTES = {"a": "href", "link": "href", "iframe": "src", "script": "src"}


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.offsets = [0, *(m.end() for m in re.finditer("\n", source))]
        self.anchors = set()
        self.links = []
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for anchor in [attrs.get("id"), attrs.get("name") if tag == "a" else None]:
            if anchor:
                self.anchors.add(anchor)
        key = LINK_ATTRIBUTES.get(tag)
        if key and attrs.get(key):
            line, col = self.getpos()
            start = self.offsets[line - 1] + col
            self.links.append((tag, key, attrs[key], line, start, self.get_starttag_text()))


def target(root, page, url):
    path = unquote(url.path)
    if path.startswith("/agent_learning/"):
        target_path = root / path.removeprefix("/agent_learning/")
    elif path.startswith("/"):
        target_path = root / path.lstrip("/")
    else:
        target_path = page.parent / path if path else page
    return target_path.resolve()


def normalize(root, file, page):
    replacements = []
    for tag, key, href, _, start, raw in page.links:
        url = urlsplit(href)
        if tag != "a" or url.scheme or url.netloc:
            continue
        dest = target(root, file, url)
        if dest.name != "README.html" or not dest.is_relative_to(root):
            continue
        if dest.is_file() or not dest.with_name("index.html").is_file():
            continue
        # Keep the same relative/root prefix, query string and anchor.
        new_url = urlunsplit(url._replace(path=url.path.rsplit("/", 1)[0] + "/index.html"
                                        if "/" in url.path else "index.html"))
        for match in ATTRIBUTE.finditer(raw, len("<a")):
            if match[1].lower() != key or match[2] is None:
                continue
            quoted = match[2].startswith(('"', "'"))
            old = match[2][1:-1] if quoted else match[2]
            if unescape(old) == href:
                lo, hi = match.span(2)
                replacements.append((start + lo, start + hi, f'"{escape(new_url, quote=True)}"'))
            break
    source = page.source
    for lo, hi, value in reversed(replacements):
        source = source[:lo] + value + source[hi:]
    if replacements:
        file.write_text(source, encoding="utf-8")
    return len(replacements)


def check(root, fix=False, editions=("zh", "en")):
    root = Path(root).resolve()
    errors = []
    for edition in editions:
        if not (root / edition / "index.html").is_file():
            errors.append(f"Missing built {edition} book in {root}")
    files = sorted(file for edition in editions for file in (root / edition).rglob("*.html"))
    root_index = root / "index.html"
    if root_index.is_file() and len(editions) == 2:
        files.append(root_index)
    pages = {file: Page(file.read_text(encoding="utf-8")) for file in files}
    if fix:
        fixed = 0
        for file, page in pages.items():
            count = normalize(root, file, page)
            if count:
                fixed += count
                pages[file] = Page(file.read_text(encoding="utf-8"))
        print(f"Normalized {fixed} chapter-home link(s).")
    for file, page in pages.items():
        for _, _, href, line, _, _ in page.links:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            path = target(root, file, url)
            if path.is_dir():
                path /= "index.html"
            where = f"{file.relative_to(root)}:{line}"
            if not path.is_relative_to(root) or not path.is_file():
                errors.append(f"{where}: missing local target: {href}")
            elif url.fragment and path.suffix == ".html":
                if path not in pages:
                    pages_for_target = Page(path.read_text(encoding="utf-8"))
                else:
                    pages_for_target = pages[path]
                if unquote(url.fragment) not in pages_for_target.anchors:
                    errors.append(f"{where}: missing anchor: {href}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    parser.add_argument("--fix-readme-links", action="store_true")
    parser.add_argument("--edition", choices=("zh", "en"))
    args = parser.parse_args()
    problems = check(args.book.resolve(), args.fix_readme_links,
                     (args.edition,) if args.edition else ("zh", "en"))
    if problems:
        parser.exit(1, "\n".join(problems) + "\n")
    print("Built book routes and anchors passed.")
