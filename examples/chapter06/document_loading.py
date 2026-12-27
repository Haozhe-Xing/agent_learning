"""Bounded windows for the examples in sections 6.2, 6.3 and 6.5."""
import re


class TextSplitter:
    def __init__(self, chunk_size=500, chunk_overlap=50):
        if type(chunk_size) is not int or type(chunk_overlap) is not int:
            raise TypeError("Use integer sizes")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Require 0 <= overlap < chunk size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _windows(self, data, limit, separators=()):
        overlap = self.chunk_overlap
        if limit <= overlap and len(data) > limit:
            raise ValueError("Leave room for the heading, overlap and new text")
        start = 0
        while start < len(data):
            end = min(start + limit, len(data))
            if end < len(data):
                for sep in separators:
                    pos = data.rfind(sep, start, end)
                    if pos >= start and pos + len(sep) > start + overlap:
                        end = pos + len(sep)
                        break
            yield data[start:end]
            if end == len(data):
                break
            start = end - overlap

    def split_by_separator(self, text, separators=None):
        if separators is None:
            separators = ["\n\n", "\n", "。", "！", "？", ".", "!", "?", " "]
        return list(self._windows(text, self.chunk_size, separators))

    def split_by_tokens(self, text, model="gpt-4.1"):
        import tiktoken

        enc = tiktoken.encoding_for_model(model)
        ids = enc.encode_ordinary(text)
        return [enc.decode(part, errors="strict")
                for part in self._windows(ids, self.chunk_size)]

    def split_markdown(self, text):
        chunks, headers, lines = [], [], []

        def flush():
            body = "\n".join(lines).strip()
            if not body:
                return
            path = " > ".join(title for level, title in headers)
            prefix = f"[{path}]\n" if path else ""
            room = self.chunk_size - len(prefix)
            for part in self._windows(body, room, ["\n\n", "\n", "。", ". ", " "]):
                chunks.append(prefix + part)

        for line in text.splitlines():
            match = re.match(r"^(#{1,6})[ \t]+(.+)$", line)
            if match:
                flush()
                lines.clear()
                level = len(match.group(1))
                while headers and headers[-1][0] >= level:
                    headers.pop()
                headers.append((level, match.group(2).strip()))
            else:
                lines.append(line)
        flush()
        return chunks
