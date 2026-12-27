# 6.2 Document Loading and Text Splitting

“Open until 8 pm on exam Saturday.” Would you send someone to the main library on the strength of that line? The heading above it says “East branch.” A **chunk** is a passage we can retrieve on its own. Read one in isolation and ask what information was left behind.

![Extract text and source first. Choose a splitting unit and keep a reference to the source with each chunk.](../svg/chapter_rag_02_doc_pipeline.svg)

## Load the text

The splitting exercise below needs Python 3.9 or later. You can skip straight to it. This optional loader keeps the `source` field so you can trace a passage back to its file.

<details>
<summary>Optional exercise · Read text, Markdown, PDF, Word or a web page</summary>

Plain text and Markdown need no extra packages. The other functions name their dependencies. Only read sources you have permission to use. A scanned PDF may contain no searchable text. Check empty results against the original. This Word example places tables at the end, so you may need to preserve links to surrounding paragraphs separately. `whitespace_fields` counts whitespace-separated fields and is a poor estimate of word count in languages such as Chinese.

```python
from pathlib import Path

# ============================
# Plain Text Document Loading
# ============================

def load_text_file(path: str) -> str:
    """Load a plain text file"""
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def load_markdown(path: str) -> str:
    """Load a Markdown file"""
    content = load_text_file(path)
    return content  # Markdown is already plain text

# ============================
# PDF Document Loading
# ============================

def load_pdf(path: str) -> str:
    """Load a PDF document"""
    # pip install pypdf
    try:
        from pypdf import PdfReader
        
        reader = PdfReader(path)
        text_parts = []
        
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                text_parts.append(f"[Page {i+1}]\n{text}")
        
        return "\n\n".join(text_parts)
    
    except ImportError:
        raise ImportError("Please install pypdf: pip install pypdf")

# ============================
# Word Document Loading
# ============================

def load_word(path: str) -> str:
    """Load a Word document"""
    # pip install python-docx
    try:
        from docx import Document
        
        doc = Document(path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        
        # Also extract table content
        tables_text = []
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join([cell.text for cell in row.cells])
                tables_text.append(row_text)
        
        full_text = "\n\n".join(paragraphs)
        if tables_text:
            full_text += "\n\n[Table Data]\n" + "\n".join(tables_text)
        
        return full_text
    
    except ImportError:
        raise ImportError("Please install python-docx: pip install python-docx")

# ============================
# Web Page Loading
# ============================

def load_webpage(url: str) -> str:
    """Load web page content and extract plain text"""
    # pip install requests beautifulsoup4
    import requests
    from bs4 import BeautifulSoup
    
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"
    }
    
    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()
    
    soup = BeautifulSoup(response.text, 'html.parser')
    
    # Remove unwanted elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    
    # Extract main content
    main_content = soup.find("main") or soup.find("article") or soup.find("body")
    
    if main_content:
        text = main_content.get_text(separator="\n", strip=True)
    else:
        text = soup.get_text(separator="\n", strip=True)
    
    # Clean up extra blank lines
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return "\n".join(lines)

# ============================
# Unified Document Loader
# ============================

class DocumentLoader:
    """Unified document loader"""
    
    LOADERS = {
        ".txt": load_text_file,
        ".md": load_markdown,
        ".pdf": load_pdf,
        ".docx": load_word,
    }
    
    @classmethod
    def load(cls, source: str) -> dict:
        """
        Load a document, automatically detecting format.
        
        Args:
            source: file path or URL
        
        Returns:
            {"content": str, "source": str, "type": str}
        """
        if source.startswith("http://") or source.startswith("https://"):
            content = load_webpage(source)
            doc_type = "webpage"
        else:
            path = Path(source)
            suffix = path.suffix.lower()
            
            loader = cls.LOADERS.get(suffix)
            if not loader:
                raise ValueError(f"Unsupported file format: {suffix}")
            
            content = loader(str(path))
            doc_type = suffix[1:]  # remove the dot
        
        return {
            "content": content,
            "source": source,
            "type": doc_type,
            "char_count": len(content),
            "whitespace_fields": len(content.split())
        }
    
    @classmethod
    def load_directory(cls, dir_path: str, extensions: list = None) -> list[dict]:
        """Load all supported documents in a directory"""
        extensions = extensions or list(cls.LOADERS.keys())
        documents = []
        
        for path in Path(dir_path).rglob("*"):
            if path.is_file() and path.suffix.lower() in extensions:
                try:
                    doc = cls.load(str(path))
                    documents.append(doc)
                    print(f"✅ Loaded: {path.name} ({doc['char_count']} characters)")
                except Exception as e:
                    print(f"❌ Failed: {path.name} - {e}")
        
        return documents
```

</details>

## Two windows on one string

Slide a four-character window over `abcdef`, keeping one character from the previous window. When should you stop?

| Step | Indices (end excluded) | Chunk | Decision |
| --- | --- | --- | --- |
| 1 | `[0, 4)` | `abcd` | We still need `ef`. Resume at 4 − 1 = 3. |
| 2 | `[3, 6)` | `def` | We reached the end. Stop. |

**Check for the end before stepping back.** If we also stepped back after the second window, every subsequent window would read just `f`. Each new window must include at least one new character. This requires `0 ≤ overlap < chunk_size`. We prefer breaks between paragraphs, lines or sentences, skipping any break that would keep us in place. If none fits, cut at the limit. Overlap helps preserve context. A sentence longer than the window still cannot fit in a single chunk.

Save the following code as `document_loading.py`. The same splitter lives in `examples/chapter06/document_loading.py` in the book repository. Sections 6.3 and 6.5 import it.

```python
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
```

## Keep the branch name

Back to the two notices. `split_markdown` builds a path from headings. It reserves space for that path and a newline before splitting the body. A new heading and the end of the file both finish a section, so both call `flush()`. Run the example in the directory where you saved the splitter.

```python
from document_loading import TextSplitter

assert TextSplitter(4, 1).split_by_separator("abcdef") == ["abcd", "def"]
text = "# Library\n## Main\nSat 18:00\n## East\nExam Sat 20:00"
parts = TextSplitter(32, 3).split_markdown(text)
assert parts == ["[Library > Main]\nSat 18:00",
                 "[Library > East]\nExam Sat 20:00"]
```

Change 32 to 26. The last notice now needs two chunks. Update the second assertion after inspecting `parts`. Both chunks still name the East branch. Overlap stays within one section so no line from Main spills into East. If the path leaves too little room for overlap and fresh text, the example raises `ValueError`. Increase the window or store the path in metadata. This small parser handles headings starting with hashes and whitespace, and emits sections with a nonempty body. Use a Markdown parser for code fences and more complex formatting.

## Pick units before tuning the size

- **Characters.** `split_by_separator` and `split_markdown` use Python string lengths. Try limits of 300, 500 and 1,000 characters on the same ten questions. Count how many top results preserve the branch, applicable date and closing time together.
- **Tokens.** `split_by_tokens` needs `tiktoken`, which may download an encoding table on first use. Size and overlap are measured on the original token sequence. For 600 tokens, a size of 500 and overlap of 50 give `[0, 500)` and `[450, 600)`. The second window has just 150 tokens. Check the encoding whenever you switch models.
- **Multibyte characters.** A token boundary can cut a character’s UTF-8 bytes in two. We use [strict decoding](https://github.com/openai/tiktoken/blob/main/tiktoken/core.py) so such a cut raises `UnicodeDecodeError`. For readable text, another option is to split by character, encode each chunk again and shorten it if needed. In a model request, allow room for the heading, prompt and citations as well.

---

*Next: [6.3 Vector Embeddings and Vector Databases](./03_embeddings_vectordb.md)*
