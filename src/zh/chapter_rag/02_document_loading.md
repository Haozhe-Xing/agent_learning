# 6.2 文档加载与文本分割

“考试周周六延长开放到 20 点。”只看这一行，你敢告诉别人主馆几点关门吗？把上一节的通知按标题展开，才会发现这句话在“东分馆”下面。搜索系统找到的每个小片段叫作一个**块**（chunk）。试着把一个块从原文中拿出来单独读，看看还缺什么。

![先从文件提取正文和来源，再选分割单位，为每块保留出处。](../svg/chapter_rag_02_doc_pipeline.svg)

## 先读出正文

本节的分块实验只需 Python 3.9 或更高版本。想先动手，可以直接跳到下一小节。这里的加载器给每份资料记下 `source`，后面才能追查某个片段来自哪个文件。

<details>
<summary>可选实验　读文本、Markdown、PDF、Word 或网页</summary>

文本和 Markdown 直接读取。其他格式用到的包写在各函数旁边。只读取你有权使用的文件和网页。扫描版 PDF 可能没有文字层，空白结果要核对原件。Word 示例把表格另列在文末，表格与附近段落的对应关系需要另行保留。`whitespace_fields` 只数空白隔开的字段，不能当作中文词数。

```python
from pathlib import Path

# ============================
# 纯文本文档加载
# ============================

def load_text_file(path: str) -> str:
    """加载纯文本文件"""
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def load_markdown(path: str) -> str:
    """加载 Markdown 文件"""
    content = load_text_file(path)
    return content  # Markdown 本身就是纯文本

# ============================
# PDF 文档加载
# ============================

def load_pdf(path: str) -> str:
    """加载 PDF 文档"""
    # pip install pypdf
    try:
        from pypdf import PdfReader
        
        reader = PdfReader(path)
        text_parts = []
        
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                text_parts.append(f"[第{i+1}页]\n{text}")
        
        return "\n\n".join(text_parts)
    
    except ImportError:
        raise ImportError("请安装 pypdf：pip install pypdf")

# ============================
# Word 文档加载
# ============================

def load_word(path: str) -> str:
    """加载 Word 文档"""
    # pip install python-docx
    try:
        from docx import Document
        
        doc = Document(path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        
        # 也提取表格内容
        tables_text = []
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join([cell.text for cell in row.cells])
                tables_text.append(row_text)
        
        full_text = "\n\n".join(paragraphs)
        if tables_text:
            full_text += "\n\n【表格数据】\n" + "\n".join(tables_text)
        
        return full_text
    
    except ImportError:
        raise ImportError("请安装 python-docx：pip install python-docx")

# ============================
# 网页内容加载
# ============================

def load_webpage(url: str) -> str:
    """加载网页内容，提取纯文本"""
    # pip install requests beautifulsoup4
    import requests
    from bs4 import BeautifulSoup
    
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"
    }
    
    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()
    
    soup = BeautifulSoup(response.text, 'html.parser')
    
    # 移除不需要的元素
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    
    # 提取主要内容
    main_content = soup.find("main") or soup.find("article") or soup.find("body")
    
    if main_content:
        text = main_content.get_text(separator="\n", strip=True)
    else:
        text = soup.get_text(separator="\n", strip=True)
    
    # 清理多余空行
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return "\n".join(lines)

# ============================
# 统一文档加载器
# ============================

class DocumentLoader:
    """统一的文档加载器"""
    
    LOADERS = {
        ".txt": load_text_file,
        ".md": load_markdown,
        ".pdf": load_pdf,
        ".docx": load_word,
    }
    
    @classmethod
    def load(cls, source: str) -> dict:
        """
        加载文档，自动识别格式
        
        Args:
            source: 文件路径或 URL
        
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
                raise ValueError(f"不支持的文件格式：{suffix}")
            
            content = loader(str(path))
            doc_type = suffix[1:]  # 去掉点
        
        return {
            "content": content,
            "source": source,
            "type": doc_type,
            "char_count": len(content),
            "whitespace_fields": len(content.split())
        }
    
    @classmethod
    def load_directory(cls, dir_path: str, extensions: list = None) -> list[dict]:
        """加载目录下所有支持的文档"""
        extensions = extensions or list(cls.LOADERS.keys())
        documents = []
        
        for path in Path(dir_path).rglob("*"):
            if path.is_file() and path.suffix.lower() in extensions:
                try:
                    doc = cls.load(str(path))
                    documents.append(doc)
                    print(f"✅ 加载：{path.name} ({doc['char_count']} 字符)")
                except Exception as e:
                    print(f"❌ 失败：{path.name} - {e}")
        
        return documents
```

</details>

## 一段文字，两个窗口

在 `abcdef` 上滑动一个最多容纳 4 个字符的窗口。让相邻两块共享 1 个字符。你会在哪里停下？

| 轮次 | 下标范围（不含右端） | 这一块 | 下一步 |
| --- | --- | --- | --- |
| 1 | `[0, 4)` | `abcd` | 还剩 `ef`，从 4 − 1 = 3 再读 |
| 2 | `[3, 6)` | `def` | 已经读到末尾，结束 |

**先看是否读完，再决定是否回退。** 如果在第二轮末尾也回退一格，以后每轮就只会读到 `f`。只要还没读完，每块至少要多读一个新字符。代码因此要求 `0 ≤ overlap < chunk_size`。优先找段落、换行或句末等自然断点，太靠前的断点会被跳过。如果一直没有合适的标点，就在上限处切开。重叠能保留一些上下文，但一句话若比窗口还长，再多重叠也放不进一个块。

将下面的代码保存为 `document_loading.py`。书稿仓库里也有同一份分块器，路径为 `examples/chapter06/document_loading.py`。第 6.3 和 6.5 节会用到它。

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

## 把馆名带上

回到两份通知。`split_markdown` 用标题拼出一条路径，先从字符上限中扣掉路径和换行占的空间，再切正文。换标题和读到文末都要做同一件事，所以两处都调用 `flush()`。在上面文件的同一目录运行下面的例子。

```python
from document_loading import TextSplitter

assert TextSplitter(4, 1).split_by_separator("abcdef") == ["abcd", "def"]
text = "# 图书馆\n## 主馆\n周六 18 点关门。\n## 东分馆\n考试周周六延长开放到 20 点。"
parts = TextSplitter(32, 3).split_markdown(text)
assert parts == ["[图书馆 > 主馆]\n周六 18 点关门。",
                 "[图书馆 > 东分馆]\n考试周周六延长开放到 20 点。"]
```

把 32 改为 26，先用 `print(parts)` 替换第二条断言，看看结果。最后一条通知要拆成两块，现在两块都能看出是哪家分馆。只在同一节正文里重叠，不把主馆的尾句带到东分馆。路径太长、剩余空间放不下重叠与新内容时，会得到 `ValueError`。此时可以增大窗口或把路径单独存入元数据。这个小解析器只处理行首 `#` 加空白的标题和非空正文，遇到围栏代码、复杂标题时应改用 Markdown 解析器。

## 先确定单位，再调整大小

- **字符**　`split_by_separator` 和 `split_markdown` 按 Python 字符串的长度计数。可以先用 300、500、1000 三组上限，拿相同的十个问题去查。每次记录前几条结果里有几条同时保留了馆名、适用日期和时间。
- **词元**　`split_by_tokens` 需要 `tiktoken`。首次使用可能下载编码表。上限与重叠都按原始词元序列计。600 个词元用 500 和 50 分块，得到 `[0, 500)` 和 `[450, 600)`，第二块只有 150 个词元。换模型时要重新选择编码表。
- **多字节字符**　词元边界可能落在一个字符的 UTF-8 字节之间。这里用[严格解码](https://github.com/openai/tiktoken/blob/main/tiktoken/core.py)，遇到这种切口会抛出 `UnicodeDecodeError`。需要可读文本时可以先按字符切，逐块重新编码核算预算，超限就缩短。真正的模型输入还要计入标题、提示和引用。

---

*下一节：[6.3 向量嵌入与向量数据库](./03_embeddings_vectordb.md)*
