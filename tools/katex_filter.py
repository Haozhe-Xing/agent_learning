"""Protect KaTeX markup and resolve chapter landing pages for mdBook."""
import json
import re
import subprocess
import sys

SPAN = re.compile(r"<span(?: [^>]+)?>|</span>")
ENTITIES = {ord(ch): f"&#{ord(ch)};" for ch in "*_~|`^[]"}


def protect(content):
    depth = cursor = 0
    parts = []
    for tag in SPAN.finditer(content):
        if not depth and not tag.group().startswith('<span class="katex'):
            continue
        chunk = content[cursor:tag.start()]
        parts.extend((chunk.translate(ENTITIES) if depth else chunk, tag.group()))
        depth += -1 if tag.group() == "</span>" else 1
        cursor = tag.end()
    if depth:
        raise ValueError("Unbalanced KaTeX spans")
    return "".join(parts) + content[cursor:]


def web_links(content):
    # mdBook emits index.html for chapter README files. Keep GitHub links
    # in the source and adjust only relative Markdown links in the build.
    return re.sub(
        r"(\]\((?:(?:\.\.?|[a-zA-Z0-9_-]+)/)*)README\.md(?=[)#])",
        r"\1index.md", content
    )


def walk(items):
    for item in items:
        if isinstance(item, dict) and "Chapter" in item:
            chapter = item["Chapter"]
            chapter["content"] = web_links(protect(chapter["content"]))
            walk(chapter["sub_items"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(subprocess.call(["mdbook-katex", *sys.argv[1:]]))
    output = subprocess.check_output(["mdbook-katex"], input=sys.stdin.buffer.read())
    book = json.loads(output)
    walk(book.get("items", book.get("sections", [])))
    json.dump(book, sys.stdout)
