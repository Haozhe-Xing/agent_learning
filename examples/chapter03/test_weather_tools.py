"""Run from the repo root with python3 -m unittest examples.chapter03.test_weather_tools."""
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from threading import Event
from types import SimpleNamespace as Item
from unittest.mock import Mock, patch

if __package__:
    from . import weather_tools as demo
else:
    import weather_tools as demo


def response(*items, status="completed", text=""):
    return Item(status=status, output=list(items), output_text=text)


def message(phase, text):
    return Item(type="message", phase=phase, content=[Item(type="output_text", text=text)])


def call(key, raw='{"city":"Beijing"}'):
    return Item(type="function_call", id="fc_01", call_id=key, name="get_weather",
                arguments=raw)


class WeatherTest(unittest.TestCase):
    def test_both_loops_use_tool_results(self):
        with redirect_stdout(StringIO()):
            for run in (demo.run_responses, demo.run_chat):
                self.assertEqual(run(demo.replay, demo.QUESTION), "Shanghai is 3 °C warmer.")
                with patch.dict(demo.WEATHER, Beijing=19):
                    self.assertEqual(run(demo.replay, demo.QUESTION), "Beijing is 1 °C warmer.")
                with patch.dict(demo.WEATHER, {"Beijing": 15}, clear=True):
                    self.assertIn("Cannot compare", run(demo.replay, demo.QUESTION))

    def test_responses_replays_all_items_and_correlates_each_turn(self):
        reason = Item(type="reasoning", encrypted_content="opaque")
        note = message("commentary", "Checking.")
        first = response(reason, note, call("bad", "{"), text="Checking.")
        second = response(call("retry"))
        final = response(note, message("final_answer", "done"), text="Checking.done")
        create = Mock(side_effect=[first, second, final])
        self.assertEqual(demo.run_responses(create, "weather?"), "done")
        one, two, three = [req.kwargs for req in create.call_args_list]
        self.assertEqual(one["tools"][0]["name"], "get_weather")
        self.assertEqual(two["input"][:-1], one["input"] + first.output)
        self.assertEqual(three["input"][:-1], two["input"] + second.output)
        for req, key, field in [(two, "bad", "error"), (three, "retry", "temperature_c")]:
            row = req["input"][-1]
            self.assertEqual((row["type"], row["call_id"]), ("function_call_output", key))
            self.assertIn(field, json.loads(row["output"]))

    def test_chat_replays_assistant_before_each_tool_result(self):
        first = demo.replay(messages=[{}])
        assistant = first.choices[0].message
        first.choices[0].message.tool_calls[1].function.arguments = "{}"
        final = Item(content="missing", refusal=None, tool_calls=None)
        create = Mock(side_effect=[first, Item(choices=[Item(message=final, finish_reason="stop")])])
        self.assertEqual(demo.run_chat(create, "weather?"), "missing")
        req = create.call_args.kwargs
        self.assertEqual(req["tools"][0]["function"]["name"], "get_weather")
        user, original, bj, sh = req["messages"]
        self.assertIs(original, assistant)
        self.assertEqual((bj["role"], bj["tool_call_id"]), ("tool", "call_bj"))
        self.assertEqual((sh["role"], sh["tool_call_id"]), ("tool", "call_sh"))
        self.assertEqual(json.loads(bj["content"])["temperature_c"], 15)
        self.assertIn("error", json.loads(sh["content"]))

    def test_out_of_order_workers_keep_their_ids(self):
        ready = Event()

        def lookup(city):
            if city == "Beijing":
                self.assertTrue(ready.wait(timeout=3))
            else:
                ready.set()
            return {"city": city}

        batch = [(key, "get_weather", json.dumps({"city": city}))
                 for key, city in demo.CITIES.items()]
        with patch.object(demo, "get_weather", lookup):
            result = demo.run_batch(batch, set())
        self.assertEqual({k: json.loads(v)["city"] for k, v in result.items()}, demo.CITIES)

    def test_one_timeout_does_not_hide_the_other_result(self):
        def lookup(city):
            if city == "Shanghai":
                raise TimeoutError("Do not forward this internal detail")
            return {"city": city, "temperature_c": 15}

        batch = [(key, "get_weather", json.dumps({"city": city}))
                 for key, city in demo.CITIES.items()]
        with patch.object(demo, "get_weather", lookup):
            result = demo.run_batch(batch, set())
        self.assertEqual(json.loads(result["call_bj"])["temperature_c"], 15)
        self.assertEqual(json.loads(result["call_sh"]), {"error": "Weather lookup timed out"})

    def test_invalid_tool_and_arguments(self):
        self.assertIn("error", demo.execute("send_email", "{}"))
        for raw in [None, "x" * 513, "{", "[]", "{}", '{"city":true}', '{"city":" "}',
                    '{"city":"Beijing","other":1}', '{"city":"London"}']:
            with self.subTest(raw=raw):
                self.assertIn("error", demo.execute("get_weather", raw))

    def test_invalid_ids_or_excess_budget_stop_before_execution(self):
        with patch.object(demo, "execute") as execute:
            for ids in [[None], ["  "], ["old"], ["x", "x"]]:
                with self.assertRaises(ValueError):
                    demo.run_batch([(key, "get_weather", "{}") for key in ids], {"old"})
            with self.assertRaises(RuntimeError):
                demo.run_batch([("a", "", ""), ("b", "", "")], {"1", "2", "3"})
            execute.assert_not_called()

    def test_call_limit_across_turns(self):
        create = Mock(side_effect=[response(call(str(i))) for i in range(demo.MAX_CALLS + 1)])
        with patch.object(demo, "execute", return_value={}) as execute:
            with self.assertRaisesRegex(RuntimeError, "limit"):
                demo.run_responses(create, "again")
            self.assertEqual(execute.call_count, demo.MAX_CALLS)

    def test_no_calls_on_incomplete_refused_or_empty_replies(self):
        refused = Item(type="message", content=[Item(type="refusal")])
        with patch.object(demo, "execute") as execute:
            for reply in [response(call("x"), status="incomplete"), response(status="failed"),
                          response(message("commentary", "Checking."), text="Checking."),
                          response(call("x"), refused), response(text=" ")]:
                with self.assertRaises(RuntimeError):
                    demo.run_responses(Mock(return_value=reply), "q")
            for reason, refusal in [("length", None), ("tool_calls", "no"), ("stop", None)]:
                reply = demo.replay(messages=[{}])
                reply.choices[0].finish_reason = reason
                reply.choices[0].message.refusal = refusal
                with self.assertRaises(RuntimeError):
                    demo.run_chat(Mock(return_value=reply), "q")
            execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
