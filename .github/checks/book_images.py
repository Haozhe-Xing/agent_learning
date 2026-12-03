"""Check local images referenced by the generated Chinese and English mdBooks."""

import sys
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class ImageSources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            src = dict(attrs).get("src")
            if src:
                self.images.append((self.getpos()[0], src))


def check_images(book):
    errors = []
    checked_svgs = set()
    for language in ("zh", "en"):
        pages = sorted((book / language).rglob("*.html"))
        if not pages:
            errors.append(f"No {language} HTML pages under {book}")
        for page in pages:
            parser = ImageSources()
            parser.feed(page.read_text(encoding="utf-8"))
            parser.close()
            for line, src in parser.images:
                url = urlsplit(src)
                if url.scheme or url.netloc or not url.path:
                    continue
                path = unquote(url.path)
                if path.startswith("/agent_learning/"):
                    image = book / path.removeprefix("/agent_learning/")
                elif path.startswith("/"):
                    errors.append(f"{page}:{line}: {src} is outside the Pages project")
                    continue
                else:
                    image = page.parent / path
                image = image.resolve()
                if not image.is_relative_to(book) or not image.is_file():
                    errors.append(f"{page}:{line}: missing local image {src}")
                elif image.suffix.lower() == ".svg" and image not in checked_svgs:
                    checked_svgs.add(image)
                    try:
                        if ET.parse(image).getroot().tag != "{http://www.w3.org/2000/svg}svg":
                            errors.append(f"{image}: expected an SVG root element")
                    except ET.ParseError as exc:
                        errors.append(f"{image}: invalid SVG: {exc}")
    return errors


if __name__ == "__main__":
    book = Path(sys.argv[1] if len(sys.argv) > 1 else "book").resolve()
    errors = check_images(book)
    for error in errors:
        print(error, file=sys.stderr)
    sys.exit(bool(errors))
