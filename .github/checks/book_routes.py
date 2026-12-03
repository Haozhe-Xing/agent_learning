"""Check the bilingual table of contents and chapter 1, 23 and 24 reader routes."""

import re
import sys
from difflib import unified_diff
from pathlib import Path
from urllib.parse import unquote, urlsplit


CAPSTONES = (
    "chapter_23_coding_agent/README.md",
    "chapter_24_data_agent/README.md",
)
LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")
NUMBER = re.compile(r"^(?:Chapter\s+|第\s*)?(\d+[A-Z]?(?:\.\d+)*)(?=章|\s|:|：|$)")


def local_links(page, root):
    for line_number, line in enumerate(page.read_text().splitlines(), 1):
        for label, url in LINK.findall(line):
            target = urlsplit(url)
            path = unquote(target.path)
            if target.scheme or target.netloc or not path.endswith(".md"):
                continue
            dest = (page.parent / path).resolve()
            if not dest.is_relative_to(root) or not dest.is_file():
                raise ValueError(f"{page}:{line_number}: missing local book page {url}")
            match = NUMBER.match(label)
            yield dest.relative_to(root).as_posix(), match[1] if match else None, line_number


def navigation(root):
    summary = root / "SUMMARY.md"
    entries = list(local_links(summary, root))
    numbers = {path: number for path, number, _ in entries}
    routes = {"SUMMARY.md": [path for path, _, _ in entries]}
    for name in ("chapter_intro/README.md", *CAPSTONES):
        page = root / name
        route = []
        for target, number, line in local_links(page, root):
            if target not in numbers:
                raise ValueError(f"{page}:{line}: {target} is missing from SUMMARY.md")
            if number is not None and number != numbers[target]:
                raise ValueError(f"{page}:{line}: link says {number}, {target} is {numbers[target]}")
            route.append(target)
        if name in CAPSTONES:
            sections = {p for p in numbers if Path(p).parent == Path(name).parent and p != name}
            missing = sections.difference(route)
            if missing:
                raise ValueError(f"{page}: missing section links: {', '.join(sorted(missing))}")
        routes[name] = route
    return routes


def check(source):
    en = navigation((source / "en").resolve())
    zh = navigation((source / "zh").resolve())
    for page in en:
        if en[page] != zh[page]:
            diff = unified_diff(en[page], zh[page], f"en/{page}", f"zh/{page}", lineterm="")
            raise ValueError("\n".join(diff))


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("src")
    try:
        check(source)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
