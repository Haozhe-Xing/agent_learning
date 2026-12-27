"""Compare arXiv IDs in corresponding chapters of the two mdBook editions offline."""

import argparse
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src"
MARKER = "<!-- research-reading -->"
# A missing marker in *both* translations should also fail the check.
READINGS = {
    "chapter_tools/06_paper_readings.md",
    "chapter_memory/06_paper_readings.md",
    "chapter_planning/06_paper_readings.md",
    "chapter_rag/06_paper_readings.md",
    "chapter_context_engineering/05_latest_advances.md",
    "chapter_agentic_rl/07_latest_research.md",
    "chapter_skill/06_paper_readings.md",
    "chapter_18_multi_agent/06_paper_readings.md",
    "chapter_21_security/06_paper_readings.md",
}
ARXIV = re.compile(r"https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?!\d)")
SUMMARY_LINK = re.compile(r"\]\((?:\./)?([^()#:\s]+\.md)(?:#[^)]*)?\)")


def collect(root):
    pages, readings = {}, {}
    contents = (root / "SUMMARY.md").read_text(encoding="utf-8")
    for path in SUMMARY_LINK.findall(contents):
        text = (root / path).read_text(encoding="utf-8")
        pages[path] = set(ARXIV.findall(text))
        if MARKER in text:
            if text.count(MARKER) != 1:
                raise ValueError(f"{root.name}/{path} has multiple reading markers")
            readings[path] = set(ARXIV.findall(text.partition(MARKER)[2]))
            if not readings[path]:
                raise ValueError(f"{root.name}/{path} has no papers after its marker")
    missing = READINGS - readings.keys()
    if missing:
        raise ValueError(f"{root.name} missing reading sections: {sorted(missing)}")
    return pages, readings


def compare(zh, en, label):
    errors = []
    for path in sorted(zh.keys() | en.keys()):
        for lang, items, other in (("zh", zh, en), ("en", en, zh)):
            if path not in items:
                errors.append(f"{lang}/{path} missing {label}")
            elif path in other and (missing := other[path] - items[path]):
                errors.append(f"{lang}/{path} missing in {label}: {', '.join(sorted(missing))}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on unequal citation sets")
    args = parser.parse_args()
    try:
        zh, zh_sections = collect(SOURCE / "zh")
        en, en_sections = collect(SOURCE / "en")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    errors = []
    for label, left, right in (("reading section", zh_sections, en_sections), ("chapter", zh, en)):
        errors.extend(compare(left, right, label))
        for lang, entries in (("zh", left), ("en", right)):
            print(f"{lang}: {len(entries)} {label}s, {len(set().union(*entries.values()))} distinct arXiv IDs")
    if errors:
        print("\n".join(errors))
        if args.check:
            parser.exit(1)
    else:
        print("Citation IDs match in each chapter and reading section.")


if __name__ == "__main__":
    main()
