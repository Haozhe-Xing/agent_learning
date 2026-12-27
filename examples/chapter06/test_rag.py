"""Offline checks for chapter 6. Run with python3 -B examples/chapter06/test_rag.py."""
import json
from math import hypot
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from agentic_rag import answer, demo_search
from doc_qa_agent import DocumentQAAgent, NOTICES
from document_loading import TextSplitter
from vector_store import VectorStore, make_embedder


class Windows(unittest.TestCase):
    def test_token_ends(self):
        # Bound the number of calls so a repeated final window fails immediately.
        for n, sizes in ((0, []), (1, [1]), (500, [500]), (501, [500, 51]),
                         (600, [500, 150]), (950, [500, 500]), (951, [500, 500, 51])):
            with self.subTest(tokens=n):
                text = ''.join(chr(i + 1000) for i in range(n))
                encoding = NS(encode_ordinary=list, decode=Mock(side_effect=[
                    text[i * 450:i * 450 + size] for i, size in enumerate(sizes)]))
                with patch.dict(sys.modules, tiktoken=NS(encoding_for_model=lambda _: encoding)):
                    parts = TextSplitter().split_by_tokens(text)
                self.assertEqual(list(map(len, parts)), sizes)
                for i, call in enumerate(encoding.decode.call_args_list):
                    self.assertEqual(''.join(call.args[0]), parts[i])
                    self.assertEqual(call.kwargs, {'errors': 'strict'})

    def test_bad_parameters(self):
        for pair in [(0, 0), (4, -1), (4, 4), (4, 5)]:
            with self.assertRaises(ValueError):
                TextSplitter(*pair)
        with self.assertRaises(TypeError):
            TextSplitter(1.5, 0)

    def test_overlap(self):
        self.assertEqual(TextSplitter(4, 1).split_by_separator('abcdef'), ['abcd', 'def'])
        text = 'abcdef\n\nghi。jkl mno pqr！s t'
        for size in range(1, 14):
            for overlap in range(size):
                windows = TextSplitter(size, overlap).split_by_separator(text)
                self.assertTrue(all(0 < len(s) <= size for s in windows))
                self.assertEqual(windows[0] + ''.join(s[overlap:] for s in windows[1:]), text)
                for left, right in zip(windows, windows[1:]):
                    self.assertEqual(left[len(left)-overlap:], right[:overlap])

    def test_heading_prefix_includes_last_section(self):
        text = '# A\nabcdefghi\n## B\nabcdefghijkl\n# C\n123456789'
        pieces = TextSplitter(12, 1).split_markdown(text)
        self.assertEqual(pieces, ['[A]\nabcdefgh', '[A]\nhi',
                                  '[A > B]\nabcd', '[A > B]\ndefg',
                                  '[A > B]\nghij', '[A > B]\njkl',
                                  '[C]\n12345678', '[C]\n89'])
        with self.assertRaises(ValueError):
            TextSplitter(6, 1).split_markdown('# Main\ntext')


class Collection:
    """In-memory, exact cosine search over nonzero vectors. No Chroma dependency."""

    def __init__(self):
        self.rows = {}

    def count(self):
        return len(self.rows)

    def get(self, include, where=None):
        rows = {k: row for k, row in self.rows.items()
                if not where or row['metadatas']['source'] == where['source']}
        return {'ids': list(rows), **{field: [v[field] for v in rows.values()]
                                      for field in include}}

    def upsert(self, ids, documents, embeddings, metadatas):
        assert len(ids) == len(documents) == len(embeddings) == len(metadatas)
        for key, text, vec, meta in zip(ids, documents, embeddings, metadatas):
            self.rows[key] = dict(documents=text, vector=vec, metadatas=meta)

    def delete(self, ids=None, where=None):
        for key in self.get([], where)['ids'] if ids is None else ids:
            del self.rows[key]

    def query(self, query_embeddings, n_results, where, include):
        q = query_embeddings[0]
        scores = []
        for key in self.get([], where)['ids']:
            v = self.rows[key]['vector']
            similarity = sum(x*y for x, y in zip(v, q)) / (hypot(*v)*hypot(*q))
            scores.append((1 - similarity, key))
        hits = sorted(scores)[:n_results]
        return {'ids': [[key for _, key in hits]], 'distances': [[d for d, _ in hits]],
                **{k: [[self.rows[key][k] for _, key in hits]]
                   for k in ('documents', 'metadatas')}}


class Library(unittest.TestCase):
    def setUp(self):
        data = dict(zip(NOTICES.values(), [(3, 4), (0, 1), (1, 0)]))
        self.embed = Mock(side_effect=lambda docs: [data.get(d, (1, 0)) for d in docs])
        self.store = VectorStore(Collection(), self.embed)
        self.agent = DocumentQAAgent(self.store, Mock(), 'offline')

    def test_repeat_import_and_search(self):
        for _ in range(3):
            for source, doc in NOTICES.items():
                self.agent.add_text(doc, source)
            self.assertEqual(self.store.collection.count(), 3)
            self.assertEqual(self.agent.list_sources(), ['A', 'B', 'C'])
            hits = self.store.search('main exam Saturday')
            self.assertEqual([h['id'] for h in hits], ['C#0', 'A#0', 'B#0'])
            self.assertAlmostEqual(hits[1]['relevance'], 0.6)
        self.assertEqual(self.embed.call_count, 6)  # three writes and three searches
        self.assertEqual(len(self.store.search('q', min_relevance=0.7)), 1)
        self.assertEqual(self.store.search('q', where={'source': 'A'})[0]['id'], 'A#0')

    def test_replace_shorter(self):
        self.agent.add_text('other branch', 'B')
        self.assertEqual(self.agent.add_text('x'*401, 'A'), ['A#0', 'A#1'])
        self.assertEqual([len(self.store.collection.rows[k]['documents'])
                          for k in ('A#0', 'A#1')], [400, 1])
        self.agent.add_text('new notice', 'A')
        self.assertEqual(set(self.store.collection.rows), {'A#0', 'B#0'})
        self.assertEqual(self.store.collection.rows['A#0']['documents'], 'new notice')
        self.store.delete_by_source('A')
        self.assertEqual(self.agent.list_sources(), ['B'])

    def test_batches(self):
        self.store.replace_source('A', 'x'*103, 2, 0)
        self.assertEqual([len(c.args[0]) for c in self.embed.call_args_list], [50, 2])
        self.assertEqual(self.store.collection.rows['A#51']['metadatas']['chunk_index'], 51)

    def test_answer_evidence(self):
        create = self.agent.client.chat.completions.create
        self.assertFalse(self.agent.ask('empty')['evidence'])
        create.assert_not_called()
        self.agent.add_text(NOTICES['C'], 'C')
        create.return_value = NS(choices=[NS(message=NS(content='21:00 [C#0]'))])
        for _ in range(4):
            response = self.agent.ask('main exam Saturday')
        sent = json.loads(create.call_args.kwargs['messages'][-1]['content'])
        self.assertEqual(response['evidence'], sent['evidence'])
        self.assertEqual(sent['evidence'][0]['id'], 'C#0')
        self.assertEqual(len(self.agent.history), 6)

    def test_embedding_order(self):
        client = Mock()
        client.embeddings.create.return_value = NS(data=[NS(index=1, embedding=[1]),
                                                          NS(index=0, embedding=[0])])
        self.assertEqual(make_embedder(client)(['a', 'b']), [[0], [1]])


class Evidence(unittest.TestCase):
    def test_supported(self):
        result = answer(demo_search)
        self.assertEqual(result['attempts'], 2)
        self.assertEqual(result['final_answer'], '21:00 [C]')

    def test_missing(self):
        search = Mock(side_effect=[[], [], []])
        result = answer(search)
        self.assertEqual((result['attempts'], result['status']), (3, 'missing'))
        self.assertEqual(search.call_count, 3)

    def test_conflict(self):
        result = answer(lambda _: [('C', 'main', 'exam-sat', 21),
                                   ('D', 'main', 'exam-sat', 18)])
        self.assertEqual((result['attempts'], result['status']), (1, 'conflict'))
        self.assertEqual(result['sources'], ['C', 'D'])

    def test_book_sources(self):
        here = Path(__file__).resolve().parent
        for lang in ('en', 'zh'):
            src = here.parents[1] / 'src' / lang / 'chapter_rag'
            for lesson, module in [('02', 'document_loading'), ('03', 'vector_store'),
                                   ('05', 'doc_qa_agent'), ('07', 'agentic_rag')]:
                page = next(src.glob(lesson + '_*.md')).read_text(encoding='utf8')
                samples = [s.strip() for s in re.findall(r'```python\n(.*?)```', page, re.S)]
                self.assertIn((here / (module + '.py')).read_text(encoding='utf8').strip(),
                              samples, f'Example differs in {lang} {module}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
