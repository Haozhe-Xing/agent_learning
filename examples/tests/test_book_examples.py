"""Offline checks for the printed examples. Requires Python 3.11+, SciPy and LangGraph."""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from typing import Optional
import unittest
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
from chapter03 import search_calc_agent as tools
from chapter04.long_term_memory import LongTermMemory
from chapter04.window import pack
from chapter07.gssc_pipeline import ContextBudget, GSSCPipeline, estimate
from chapter13.content_workflow import run
from chapter22.token_budget import BudgetConfig, TokenBudgetManager


def snippet(lang, path, marker):
    page = next((ROOT / "src" / lang).glob(path))
    blocks = re.findall(r"^(`{3,4})python[ \t]*\n(.*?)^\1[ \t]*$", page.read_text(), re.M | re.S)
    return next(code for fence, code in blocks if marker in code)


def load(lang, path, *markers, **env):
    with redirect_stdout(StringIO()):
        for marker in markers:
            exec(snippet(lang, path, marker), env)
    return Obj(**env)


class LocalExamples(unittest.TestCase):
    def test_tool_rounds(self):
        for km in (384400, 300000):
            with patch.dict(tools.REGISTRY, search_web=lambda **kw: [dict(distance_km=km, source="fixture")]):
                agent = tools.SearchCalcAgent(tools.recorded_reply)
                text = agent.chat("Moon")
                self.assertIn(f"{km * 1000 / 299792458:.2f}", text)
                self.assertEqual([r["role"] for r in agent.messages[-5:]],
                                 ["assistant", "tool", "assistant", "tool", "assistant"])
                self.assertIn(str(km), agent.messages[-3]["tool_calls"][0]["function"]["arguments"])

    def test_arguments(self):
        def call(key, name="search_web", **args):
            return tools.execute(dict(id=key, type="function",
                                      function=dict(name=name, arguments=json.dumps(args))))
        for key in ("a", "b"):
            result = call(key, query="Moon", num_results=1)
            self.assertEqual(result["tool_call_id"], key)
            self.assertIn("result", json.loads(result["content"]))
        for bad in (call("a", query="Moon"), call("a", query="Moon", num_results=11),
                    call("a", query="Moon", num_results=1, extra=0), call("a", "other")):
            self.assertIn("error", json.loads(bad["content"]))

    def test_units_and_math(self):
        self.assertEqual(tools.unit_converter(1, "km", "m"), 1000)
        self.assertEqual(tools.unit_converter(0, "°C", "°F"), 32)
        for unit, other in (("m", "kg"), ("°C", "m")):
            with self.assertRaises(ValueError):
                tools.unit_converter(1, unit, other)
        self.assertEqual(tools.calculate("sqrt(81) + 4"), 13)
        for invalid in ("[1, 2]", "2**100", "1" * 161):
            with self.assertRaises(ValueError):
                tools.calculate(invalid)

    def test_window(self):
        system, u, a, q = [dict(role=r, content=s) for r, s in
                            zip(["system", "user", "assistant", "user"], ["s", "u", "a", "q"])]
        self.assertEqual(pack([q], len, 100), [q])
        self.assertEqual(pack([u, a, q], len, 500, 1), [u, a, q])
        rows = [system, u, dict(role="assistant", tool_calls=[dict(id="x")]),
                dict(role="tool", tool_call_id="x", content="data"), a, q]
        self.assertEqual(pack(rows, len, 1000), rows)
        self.assertEqual(pack(rows, len, 1000, max_messages=5), [system, q])
        with self.assertRaises(ValueError):
            pack([system, q], len, 2)

    def test_memory(self):
        memory = LongTermMemory("local")
        self.assertEqual(memory.search([1, 0]), [])
        for name, direction, kind, score in [("a", 1, "fact", 5), ("b", -1, "fact", 5),
                                              ("c", 1, "fact", 1), ("d", 1, "note", 5)]:
            memory.add(name, [direction, 0], kind, score)
        hits = memory.search([1, 0], 2, "fact", 5)
        self.assertEqual([x["relevance"] for x in hits], [1, -1])
        self.assertEqual(len(memory.search([1, 0], 2)), 2)

    def test_context(self):
        pipeline = GSSCPipeline(ContextBudget(total_tokens=1024, output_reserve=256))
        for length, expected in [(700, 2), (568, 2), (300, 3)]:
            result = pipeline.build("s"*100, "q"*100, retrieved_docs=[dict(content="d"*length, score=1)])
            self.assertLessEqual(estimate(json.dumps(result, ensure_ascii=False)), 768)
            self.assertEqual(len(result), expected)
        with self.assertRaises(ValueError):
            pipeline.build("s"*400, "q"*400)

    def test_revisions(self):
        for scores, count, status in [([8], 0, "passed"), ([7, 8], 1, "passed"),
                                      ([7, 7, 8], 2, "passed"), ([7, 7, 7], 2, "manual")]:
            state = run(scores)
            self.assertEqual((state["review_count"], state["revision_count"], state["status"]),
                             (len(scores), count, status))

    def test_reservations(self):
        day = "2026-12-31"
        ledger = TokenBudgetManager(config=BudgetConfig(per_user_daily_limit=100), clock=lambda: day)
        reserve = lambda key: ledger.check_and_reserve("u", "s", 8, key)
        self.assertTrue(ledger.check_and_reserve("u", "s", 90, "prior")[0])
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(reserve, ("first", "second")))
        self.assertEqual(sum(ok for ok, _ in results), 1)
        key = next(key for ok, key in results if ok)
        self.assertFalse(reserve(key)[0])
        day = "2027-01-01"
        for _ in range(2):
            self.assertEqual(ledger.record_actual_usage(key, 5), "2026-12-31")
        self.assertEqual(ledger.get_usage_report("u")["daily_used"], 0)
        day = "2026-12-31"
        self.assertEqual(ledger.get_usage_report("u")["daily_used"], 95)
        with self.assertRaises(ValueError):
            ledger.record_actual_usage(key, 4)
        for cap in (4195, 4196, 8192):
            ledger = TokenBudgetManager(config=BudgetConfig(per_request_limit=cap))
            self.assertEqual(ledger.check_and_reserve("u", "s", 100+4096, "r")[0], cap >= 4196)


class Manuscripts(unittest.TestCase):
    def test_retries(self):
        class Status(Exception):
            def __init__(self, code):
                self.status_code = code
        class Connection(Exception):
            pass
        class Timeout(Connection):
            pass
        for lang in ("zh", "en"):
            code = snippet(lang, "chapter_llm/04*", "def robust_chat")
            scope = dict(APIStatusError=Status, APIConnectionError=Connection, APITimeoutError=Timeout)
            exec("import time\n" + code[code.index("def robust_chat"):].split("\n#")[0], scope)
            for failure, count, waits in [(Status(429), 3, [1, 2]), (Connection(), 3, [1, 2]),
                                           (Timeout(), 3, [1, 2]), (Status(400), 1, [])]:
                api = Mock()
                create = api.with_options.return_value.chat.completions.create
                create.side_effect = failure
                slept = []
                with self.assertRaises((Status, RuntimeError)):
                    scope["robust_chat"]("q", api=api, sleep=slept.append)
                api.with_options.assert_called_once_with(max_retries=0)
                self.assertEqual((create.call_count, slept), (count, waits))
            create.side_effect = [Connection(), Obj(choices=[Obj(message=Obj(content="ok"))])]
            self.assertEqual(scope["robust_chat"]("q", api=api, sleep=slept.append), "ok")
            self.assertEqual(slept, [1])

    def test_chroma_queries(self):
        for lang in ("zh", "en"):
            m = load(lang, "chapter_memory/03*", "class LongTermMemory",
                     Optional=Optional, get_embedding=lambda _: [1, 0])
            obj = m.LongTermMemory.__new__(m.LongTermMemory)
            obj.user_id, obj.collection = "u", Mock()
            obj._embed = lambda _: [1, 0]
            search = obj.search if lang == "zh" else obj.search_memories
            obj.collection.count.return_value = 0
            self.assertEqual(search("question", 2, "fact", 5), [])
            obj.collection.query.assert_not_called()
            obj.collection.count.return_value = 3
            obj.collection.query.return_value = {
                "documents": [["a", "b"]], "metadatas": [[{}, {}]], "distances": [[0, 2]]
            }
            rows = search("question", 2, "fact", 5)
            self.assertEqual([row["relevance"] for row in rows], [1, -1])
            args = obj.collection.query.call_args.kwargs
            self.assertEqual(args["n_results"], 2)
            self.assertEqual(args["where"], {"$and": [
                {"user_id": "u"}, {"importance": {"$gte": 5}}, {"type": "fact"}]})
            obj.collection.query.reset_mock()
            obj.collection.query.side_effect = ValueError("invalid filter")
            with self.assertRaises(ValueError):
                search("question", 2, "fact", 5)
            obj.collection.query.assert_called_once()

    def test_multimodal_routing(self):
        for lang in ("zh", "en"):
            voice = load(lang, "chapter_25*/03*", "class RealtimeVoiceAgent").agent
            self.assertEqual(voice.settings()["session"]["audio"]["input"]["format"]["rate"], 24000)
            self.assertEqual(voice.parse({"type": "response.output_audio_transcript.done",
                                         "transcript": "Hello"}), ("transcript", "Hello"))
            with self.assertRaises(RuntimeError):
                voice.parse({"type": "error", "error": {"message": "disconnected"}})
            with patch.dict(sys.modules, {
                "openai": Obj(OpenAI=Mock), "langchain_openai": Obj(ChatOpenAI=Mock),
                "vision_tool": Obj(VisionTool=Mock), "image_generator": Obj(ImageGenerator=lambda client: Mock()),
                "speech_to_text": Obj(SpeechToText=Mock), "text_to_speech": Obj(TextToSpeech=Mock),
            }):
                m = load(lang, "chapter_25*/04*", "class MultimodalAssistant", __name__="demo")
            agent = m.MultimodalAssistant()
            agent.vision.analyze_local_image.return_value = "a cup"
            with redirect_stdout(StringIO()):
                result = asyncio.run(agent.process({"image": "cup.png"}))
            self.assertEqual(result["text"], "a cup")
            agent.vision.analyze_local_image.assert_called_once()
            agent.image_gen.generate.assert_not_called()
            with TemporaryDirectory() as temp:
                agent.image_gen.generate.return_value = [b"sample bytes"]
                with patch("tempfile.tempdir", temp), redirect_stdout(StringIO()):
                    prompt = "画一个杯子" if lang == "zh" else "draw a cup"
                    result = asyncio.run(agent.process({"text": prompt}))
                self.assertEqual(Path(result["image"]).read_bytes(), b"sample bytes")

    def test_scoring(self):
        for lang in ("zh", "en"):
            m = load(lang, "chapter_20*/02*", "def type_aware_match", "def compute_win_rate",
                     "class AgentBenchmarkRunner", LLMJudge=object)
            self.assertTrue(m.type_aware_match(["a"], "a"))
            self.assertFalse(m.type_aware_match([1], ["1"]))
            self.assertFalse(m.type_aware_match(True, 1))
            with self.assertRaises(ValueError):
                m.compute_win_rate(None, ["a", "b"], ["a"], ["a"])
            self.assertIsNone(m.compute_win_rate(None, [], [], [])["tie_rate"])
            runner = m.AgentBenchmarkRunner(Mock(side_effect=[{"answer": "a"}, TimeoutError()] * 2),
                                            [{"input": x, "expected": "a"} for x in "ab"])
            for _ in range(2):
                metrics = runner.run()
                self.assertEqual([r["status"] for r in runner.results], ["success", "timeout"])
                self.assertEqual(metrics.success_rate, .5)
                self.assertEqual(metrics.accuracy, .5)

    def test_pairs(self):
        for lang in ("zh", "en"):
            m = load(lang, "chapter_20*/07*", "class ABTestConfig", "class ABTestFramework")
            obj = m.ABTestFramework.__new__(m.ABTestFramework)
            obj.judge_llm = Mock()
            obj.judge_llm.invoke.return_value.content = "{}"
            config = m.ABTestConfig("demo")
            for expected, actual, score in [(["s"], ["s", "c"], .5), (["s", "c"], ["s"], .5),
                                             (["s"], ["s"], 1), ([], [], 1), ([], ["s"], 0),
                                             (None, [], None)]:
                a = m.TestRun("id", "A", "", tools_called=actual)
                b = m.TestRun("id", "B", "", tools_called=actual)
                obj._judge_outputs(m.TestCase("id", "?", expected_tools=expected), a, b)
                self.assertEqual(a.judge_score, score)
            report = obj._analyze_results([a], [b], config)
            self.assertEqual(report["judge_failure_rate"], 1)
            b.error = "timeout"
            self.assertEqual(obj._analyze_results([a], [b], config)["one_sided_failures"], ["id"])
            x, y = [0.2, 0.6]*15, [0.6, 0.7]*15
            self.assertIsNone(obj._compare_groups(x[:2], y[:2], config)["p_value"])
            forward, backward = (obj._compare_groups(a, b, config) for a, b in [(x,y), (y,x)])
            self.assertAlmostEqual(forward["p_value"], backward["p_value"])
            self.assertAlmostEqual(forward["delta"], -backward["delta"])
            self.assertEqual(obj._determine_winner(forward), "B")

    def test_cost(self):
        for lang in ("zh", "en"):
            m = load(lang, "chapter_20*/04*", "class CostTracker")
            tracker = m.CostTracker()
            for month, day in [(1,30), (1,31), (2,1)]:
                tracker.record_call("gpt-4.1", 4000, 1000, at=datetime(2026,month,day,tzinfo=timezone.utc))
                self.assertAlmostEqual(tracker.daily_cost, .016)
                self.assertAlmostEqual(tracker.monthly_cost, .032 if day == 31 else .016)
            self.assertAlmostEqual(tracker.record_call("gpt-4.1", 4000, 1000, cached=4000)["cost"], .010)

    def test_router(self):
        for lang in ("zh", "en"):
            path = "chapter_20*/08*"
            m = load(lang, path, "class CostQualityAnalyzer", "strategy_smart =",
                     "class RouterEvaluationMetrics", "class RouterEvaluator", "def estimate_cascade_cost")
            for ratios, cost, quality in [(m.strategy_all_large,636,.95),
                                          (m.strategy_all_medium,127.2,.85),
                                          (m.strategy_smart,190.8,.818)]:
                row = m.analyzer.analyze_routing(m.tasks, ratios)
                self.assertAlmostEqual(row["monthly_cost"], cost)
                self.assertAlmostEqual(row["weighted_quality"], quality)
            self.assertEqual(m.r["cascade_daily"], 47)
            mixed = {"gpt-4.1": .5, "gpt-4.1-mini": .5}
            self.assertEqual(sum(m.allocate(1, mixed).values()), 1)
            with self.assertRaises(ValueError):
                m.analyzer.analyze_routing([], {"gpt-4.1": .9})
            t = m.TaskProfile("one", 400, 100, 1, .8)
            self.assertAlmostEqual(m.analyzer.analyze_routing([t], mixed)["daily_cost"], .00096)
            t.daily_volume = 0
            self.assertIsNone(m.analyzer.analyze_routing([t], mixed)["weighted_quality"])
            self.assertIsNone(m.RouterEvaluator(m.FixedRouter(), []).evaluate())
            for n in (1, 2):
                result = m.RouterEvaluator(m.FixedRouter(), [m.case]*n).evaluate()
                self.assertEqual(result.routing_accuracy, 1)
                self.assertAlmostEqual(result.total_cost, n*.00032)
            for raw in [dict(model="gpt-4.1-mini"), Obj(model_name="gpt-4.1-mini"),
                        Obj(model_id="gpt-4.1-mini"), (None, "gpt-4.1-mini")]:
                self.assertAlmostEqual(m.adapt(raw, m.case, 0).cost, .00032)
            replay = m.FixedRouter((None, "gpt-4.1"))
            routed = m.RouterEvaluator(replay, [m.row]).evaluate()
            self.assertAlmostEqual(routed.total_cost, .00032 + .0016)
            direct = m.adapt("gpt-4.1", m.row, 3)
            self.assertIs(m.adapt(direct, m.row, 99), direct)
            self.assertEqual(direct.latency_ms, 12)
            with patch.dict(sys.modules, {"langchain_openai": Obj(ChatOpenAI=Mock)}):
                router = load(lang, path, "class LLMRouter").LLMRouter()
            router.llm.invoke.return_value.content = "invalid"
            fallback = router.route("question")
            self.assertGreater(fallback["router_cost"], 0)
            self.assertEqual(fallback["model"], "gpt-4.1-mini")
            env = vars(m)
            with redirect_stdout(StringIO()):
                exec(snippet(lang, path, 'TaskProfile("FAQ",'), env)
                exec(snippet(lang, path, 'routed = analyzer.analyze_routing'), env)
            self.assertAlmostEqual(m.analyzer.analyze_routing(m.tasks, m.strategy_all_large)["monthly_cost"], 720.6)
            self.assertAlmostEqual(m.routed["monthly_cost"], 245.004)
            self.assertAlmostEqual(m.routed["weighted_quality"], .823)

    def test_skill_review(self):
        m = load("zh", "chapter_hermes/04*", "def offline_improve")
        with TemporaryDirectory() as tmp:
            m.offline_improve.__globals__["SKILLS_DIR"] = Path(tmp)
            (Path(tmp) / "mail").mkdir()
            self.assertEqual(m.offline_improve("mail"), "keep")
            for successes, expected in [(9, "prune"), (10, "improve"),
                                        (18, "improve"), (19, "keep")]:
                # An earlier failure must not change the decision for the latest 20.
                m.record_usage("mail", {"ok": False})
                for i in range(20):
                    m.record_usage("mail", {"ok": i < successes})
                self.assertEqual(m.offline_improve("mail"), expected)

    def test_deployment_router(self):
        for lang in ("zh", "en"):
            path = "chapter_22*/08*"
            # Count one token per character so 90 content + 4 role + 6 overhead = 100.
            encoding = Obj(encode=list)
            api = Mock()
            api.chat.completions.create.return_value = Obj(
                choices=[Obj(message=Obj(content="complex"))])
            with patch.dict(sys.modules, {
                "tiktoken": Obj(encoding_for_model=lambda model: encoding),
                "token_budget": Obj(TokenBudgetManager=TokenBudgetManager),
                "openai": Obj(OpenAI=lambda: api),
            }):
                estimator = load(lang, path, "class TokenEstimator")
                with patch.dict(sys.modules, {"token_estimator": estimator}):
                    router = load(lang, path, "class CostAwareModelRouter")
            msgs = [{"role": "user", "content": "x"*90}]
            self.assertEqual(estimator.TokenEstimator().estimate_messages(msgs), 100)
            calls = [dict(role="assistant", content=None, tool_calls=[{"function": {}}])]
            self.assertEqual(estimator.TokenEstimator().estimate_messages(calls), 17)
            for limit, expected, estimate in [(8192, "gpt-4.1", 4196),
                                               (4196, "gpt-4.1", 4196),
                                               (4195, "gpt-4.1-mini", 1124),
                                               (1124, "gpt-4.1-mini", 1124),
                                               (1123, None, 1124)]:
                budget = TokenBudgetManager(config=BudgetConfig(per_user_daily_limit=limit))
                route = router.CostAwareModelRouter(budget).route
                model, info = asyncio.run(route("u", "s", msgs, "job"))
                self.assertEqual(model, expected)
                self.assertEqual(info["estimated_tokens"], estimate)
                if expected:
                    self.assertEqual(info["max_output_tokens"], estimate - 100)
                self.assertEqual(budget.get_usage_report("u")["daily_used"],
                                 estimate if expected else 0)

    def test_guardrails(self):
        for lang in ("zh", "en"):
            m = load(lang, "chapter_21*/07*", "class LLMAuditor")
            record = dict(is_safe=True, confidence=.99, reason="ok",
                          risk_type="safe" if lang == "en" else "安全")
            for result, passed in [(record, True), ({}, False), (dict(record, is_safe=1), False),
                                   (dict(record, confidence=.1), False), ("bad", False), (None, False)]:
                fake = AsyncMock()
                if result is None:
                    fake.ainvoke.side_effect = TimeoutError()
                else:
                    fake.ainvoke.return_value.content = result if isinstance(result,str) else json.dumps(result)
                out = asyncio.run(m.LLMAuditor(fake).audit_input("sample"))
                self.assertIs(out["passed"], passed)

    def test_sql_and_trend(self):
        for lang in ("zh", "en"):
            query = load(lang, "chapter_24*/02*", "def text_to_sql_with_retry").text_to_sql_with_retry
            for last in ([], ValueError()):
                db, llm = Mock(), AsyncMock()
                db.execute_readonly.side_effect = [ValueError(), ValueError(), last]
                llm.ainvoke.side_effect = [Obj(content="SELECT 2"), Obj(content="SELECT 3")]
                task = query("q", AsyncMock(return_value="SELECT 1"), db, llm)
                if last == []:
                    self.assertEqual(asyncio.run(task), "SELECT 3")
                else:
                    with self.assertRaises(RuntimeError):
                        asyncio.run(task)
                self.assertEqual(db.execute_readonly.call_count, 3)
                self.assertEqual(llm.ainvoke.await_count, 2)
            m = load(lang, "chapter_24*/03*", "class DataAnalyzer")
            for days in ([0, 5], [0, 1, 5]):
                trend = m.DataAnalyzer().find_trends([dict(d=d, n=d*2) for d in days], "d", "n")
                self.assertEqual((trend["slope"], trend["absolute_change"], trend["growth_rate"]), (2,10,None))
            llm = AsyncMock()
            llm.ainvoke.return_value.content = "• a"
            insight = load(lang, "chapter_24*/03*", "class InsightGenerator").InsightGenerator(llm)
            report = load(lang, "chapter_24*/04*", "class ReportGenerator").ReportGenerator(llm)
            prepare = load(lang, "chapter_24*/05*", "async def prepare").prepare
            for parallel in (True, False):
                self.assertEqual(asyncio.run(prepare(insight, report, [], {}, "q", parallel)), (["a"], "• a"))

    def test_images_and_screenshots(self):
        for lang in ("zh", "en"):
            m = load(lang, "chapter_25*/02*", "class ImageGenerator")
            png = b"\x89PNG\r\n\x1a\nsample"
            data = base64.b64encode(png).decode()
            image = Obj(data=[Obj(b64_json=data)])
            self.assertEqual(m.ImageGenerator.decode(image), [png])
            a = load(lang, "chapter_25*/05*", "def run_computer_use")
            call = Obj(id="x", type="tool_use", name="computer", input={"action": "screenshot"})
            send = Mock(side_effect=[Obj(content=[call]), Obj(content=[Obj(type="text", text="ok")])])
            self.assertEqual(a.run_computer_use("q", send, lambda: data)["answer"], "ok")
            self.assertEqual(send.call_args.kwargs["messages"][-1]["content"][0]["tool_use_id"], "x")
            o = load(lang, "chapter_25*/05*", "def run_cua_agent")
            call = Obj(type="computer_call", call_id="c", actions=[Obj(type="screenshot")])
            first = Obj(id="r", output=[call])
            send = Mock(side_effect=[first, Obj(output=[], output_text="ok")])
            self.assertEqual(o.run_cua_agent("q", send, lambda: data)["answer"], "ok")
            self.assertEqual(send.call_args.kwargs["previous_response_id"], "r")
            self.assertEqual(send.call_args.kwargs["input"][0]["call_id"], "c")
            self.assertEqual(o.run_cua_agent("q", lambda **k: first, lambda: data, 1)["status"], "limit")
            call.actions[0].type = "click"
            self.assertEqual(o.run_cua_agent("q", lambda **k: first, None)["status"], "manual")

    def test_dice(self):
        ratios = [1/3] + [5/3]*5
        bits = sum(map(math.log2, ratios))/6
        nats = sum(map(math.log, ratios))/6
        self.assertAlmostEqual(bits * math.log(2), nats)
        for lang in ("zh", "en"):
            page = (ROOT / "src" / lang / "appendix/kl_divergence.md").read_text()
            for number in (bits, nats):
                self.assertIn(f"{number:.6f}", page)


if __name__ == "__main__":
    unittest.main()
