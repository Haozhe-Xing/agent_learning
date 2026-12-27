"""Smoke-test the exact snippets readers copy from the rendered capstones."""

import argparse
import ast
import asyncio
import base64
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import List
from unittest.mock import Mock

import numpy as np
from PIL import Image


class PythonBlocks(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.blocks = []
        self.parts = None
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "code" and "language-python" in dict(attrs).get("class", "").split():
            self.parts = []

    def handle_endtag(self, tag):
        if tag == "code" and self.parts is not None:
            self.blocks.append("".join(self.parts))
            self.parts = None

    def handle_data(self, text):
        if self.parts is not None:
            self.parts.append(text)


def lesson_types(path, *names, **namespace):
    blocks = PythonBlocks(path).blocks
    for name in names:
        candidates = [block for block in blocks if f"class {name}:" in block
                      or f"def {name}(" in block]
        if len(candidates) != 1:
            raise AssertionError(f"{path}: expected one rendered block for {name}")
        # Parse the full block so truncated Markdown fences cannot pass.
        tree = ast.parse(candidates[0], filename=str(path))
        tree.body = [item for item in tree.body if getattr(item, "name", None) == name]
        assert len(tree.body) == 1, (path, name)
        exec(compile(tree, str(path), "exec"), namespace)
    return [namespace[name] for name in names]


class OfflineReply:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, request):
        self.calls.append(request)
        return SimpleNamespace(content="Offline fixture response")


class VisionTransport:
    """Capture the SDK request without importing a real provider or calling it."""

    def __init__(self, image):
        self.expected = image
        self.calls = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **request):
        self.calls.append(request)
        content = request["messages"][0]["content"]
        url = next(part["image_url"]["url"] for part in content if part["type"] == "image_url")
        assert url.startswith("data:image/jpeg;base64,"), url
        assert base64.b64decode(url.split(",", 1)[1]) == self.expected.read_bytes()
        assert any(part["type"] == "text" for part in content)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="Offline vision fixture response")
        )])


def verify_retrieval(edition):
    # Use the exact class printed in each language. Fake only the two indexes
    # and the embedding service, so no credentials or model download are needed.
    documents = ["Saturday", "Weekend", "Saturday"]
    collection = Mock()
    collection.get.return_value = {"ids": ["a", "b", "c"], "documents": documents}
    keywords = Mock()
    keywords.get_scores.return_value = np.array([4., 8., 10.])
    client = Mock()
    client.embeddings.create.return_value.data = [SimpleNamespace(embedding=[0.0])]
    cls, = lesson_types(
        edition / "chapter_rag/04_retrieval_strategies.html", "HybridRetriever",
        np=np, List=List, client=client, BM25Okapi=lambda docs: keywords,
        jieba=SimpleNamespace(cut=str.split),
    )
    retriever = cls(collection)
    assert retriever.retrieve("Saturday", n=0) == []
    client.embeddings.create.assert_not_called()
    collection.query.return_value = {
        "ids": [["b", "a"]], "documents": [["Weekend", "Saturday"]],
        "distances": [[0.3, 0.2]],
    }
    hits = retriever.retrieve("Saturday")
    # Keyword normalization uses c's score. Its text matches a but its ID differs.
    assert [h["id"] for h in hits] == ["b", "a", "c"]
    assert np.allclose([h["combined_score"] for h in hits], [0.73, 0.68, 0.30])
    assert collection.query.call_args.kwargs["n_results"] == 3
    keywords.get_scores.return_value = np.zeros(3)
    hits = retriever.retrieve("closed")
    assert [h["id"] for h in hits] == ["a", "b"]
    assert all(h["keyword_score"] == 0 for h in hits)
    collection.query.return_value["documents"][0][0] = "Updated notice"
    try:
        retriever.retrieve("Saturday")
    except ValueError as error:
        assert "Rebuild" in str(error)
    else:
        raise AssertionError("Changed text should invalidate the keyword index")


async def verify(book):
    for lang in ("zh", "en"):
        edition = book / lang
        verify_retrieval(edition)
        charts, = lesson_types(
            edition / "chapter_24_data_agent/03_analysis_visualization.html", "ChartGenerator"
        )
        report, = lesson_types(
            edition / "chapter_24_data_agent/04_report_generation.html",
            "ReportGenerator", datetime=datetime
        )
        multimodal = edition / "chapter_25_multimodal"
        assistant, = lesson_types(
            multimodal / "04_practice_multimodal_assistant.html",
            "MultimodalAssistant"
        )
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            draw = charts(directory)
            results = {}
            for n, kind in [(3, "pie"), (7, "bar"), (21, "line")]:
                rows = [{"day": str(i), "sales": i + 1} for i in range(n)]
                assert draw._infer_chart_type(rows, ["day", "sales"]) == kind
                image = Path(draw.auto_chart(rows, f"Sales chart: {kind}"))
                with Image.open(image) as picture:
                    picture.load()
                    assert picture.format == "PNG" and picture.width > 0 and picture.height > 0
                results[kind] = image.name

            llm = OfflineReply()
            writer = report(llm)
            sql = "SELECT day, sales FROM example"
            summary = await writer.generate_report(
                "What are the sales?", sql, [{"day": "1", "sales": 3}],
                {"numeric_stats": {"sales": {"mean": 3, "median": 3, "min": 3, "max": 3}}},
                ["One recorded day"], results["bar"]
            )
            output = folder / "sales.md"
            writer.save_report(summary, str(output))
            body = output.read_text(encoding="utf-8")
            assert f"```sql\n{sql}\n```" in body and "3.00" in body, body
            assert f"]({results['bar']})" in body and "Offline fixture response" in body
            assert len(llm.calls) == 1

            photo = folder / "receipt.jpg"
            Image.new("RGB", (8, 8), "blue").save(photo)
            transport = VisionTransport(photo)
            vision, = lesson_types(
                multimodal / "02_image_understanding.html", "VisionTool",
                base64=base64, OpenAI=lambda: transport
            )
            agent = assistant.__new__(assistant)
            agent.vision = vision()
            agent.llm = OfflineReply()
            agent.history = []
            valid = await agent.process({"image": str(photo), "text": "Describe this image"})
            assert valid["text"] == "Offline vision fixture response"
            assert len(transport.calls) == 1 and not agent.llm.calls
            await agent.process({"image": str(photo)})
            assert len(transport.calls) == 2 and not agent.llm.calls
            missing_path = folder / "not-found.jpg"
            missing = await agent.process({"image": str(missing_path)})
            assert str(missing_path) in missing["text"]
            assert len(transport.calls) == 2 and not agent.llm.calls
            assert (await agent.process({"text": "hello"}))["text"] == "Offline fixture response"
            assert len(agent.llm.calls) == 1
        print(f"{lang}: hybrid retrieval, pie/bar/line PNG, Markdown report, and image routing passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", type=Path)
    args = parser.parse_args()
    asyncio.run(verify(args.book))
