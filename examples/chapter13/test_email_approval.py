"""Run from the repository root with python -m unittest examples.chapter13.test_email_approval."""
import unittest

from langgraph.types import Command

if __package__:
    from .email_approval import build_app
else:
    from email_approval import build_app


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.outbox = {}
        self.app = build_app(self.outbox)
        self.draft = {"action": "email", "request_id": "notice",
                      "to": "reader@example.org", "body": "Open 09:00-17:00"}

    def pause(self, thread_id, **changes):
        config = {"configurable": {"thread_id": thread_id}}
        draft = {**self.draft, **changes}
        pending = self.app.invoke(draft, config, version="v2")
        self.assertEqual([item.value for item in pending.interrupts], [draft])
        self.assertEqual(self.app.get_state(config).next, ("review",))
        return config

    def resume(self, config, decision):
        final = self.app.invoke(Command(resume=decision), config, version="v2")
        self.assertFalse(final.interrupts)
        self.assertFalse(self.app.get_state(config).next)
        return final.value["result"]

    def test_lookup_runs_without_review(self):
        config = {"configurable": {"thread_id": "hours"}}
        result = self.app.invoke({"action": "lookup"}, config, version="v2")
        self.assertFalse(result.interrupts)
        self.assertEqual(result.value["result"], self.draft["body"])
        self.assertEqual(self.outbox, {})

    def test_decisions_apply_only_to_the_selected_thread(self):
        first = self.pause("first")
        second = self.pause("second", request_id="another")
        self.assertEqual(self.outbox, {})
        self.assertEqual(self.resume(second, False), "rejected")
        self.assertEqual(self.outbox, {})
        self.assertEqual(self.app.get_state(first).next, ("review",))
        self.assertEqual(self.resume(first, True), "queued")
        self.assertEqual(self.outbox, {"notice": (self.draft["to"], self.draft["body"])})

    def test_truthy_values_do_not_grant_approval(self):
        for decision in ("false", "yes", 1):
            with self.subTest(decision=decision):
                self.assertEqual(self.resume(self.pause(str(decision)), decision), "rejected")
                self.assertEqual(self.outbox, {})

    def test_duplicate_requests_and_reused_id(self):
        for thread in ("first", "retry"):
            self.assertEqual(self.resume(self.pause(thread), True), "queued")
        changed = self.pause("changed", to="someone-else@example.org")
        with self.assertRaisesRegex(ValueError, "Request ID"):
            self.resume(changed, True)
        self.assertEqual(self.outbox, {"notice": (self.draft["to"], self.draft["body"])})


if __name__ == "__main__":
    unittest.main()
