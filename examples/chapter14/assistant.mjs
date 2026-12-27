// Run with Node.js. All inputs and outputs are fictional and stay in memory.
import assert from "node:assert/strict";

const inbox = [{subject: "Plan review"}, {subject: "Lunch time"}];
const events = ["09:00 Team meeting"];
const notes = [];
const operations = new Map([
  ["email_summary", () => inbox.map(mail => mail.subject)],
  ["today", () => [...events]],
  ["save_note", text => { notes.push(text); return notes.length; }],
  ["disk_usage", () => ({freeGiB: 12, totalGiB: 20})],
  ["digest", () => ({emails: inbox.length, events: events.length, notes: notes.length})],
]);

// The adapter authenticates the sender. Never take the identity from a prompt.
function dispatch(sender, action, text) {
  if (sender !== "123456789" || !operations.has(action)) return {ok: false};
  if (action === "save_note") {
    if (typeof text !== "string" || !text.trim() || text.length > 200) return {ok: false};
  } else if (text !== undefined) {
    return {ok: false};
  }
  return {ok: true, result: operations.get(action)(text)};
}

const owner = "123456789";
assert.deepEqual(dispatch(owner, "email_summary").result, ["Plan review", "Lunch time"]);
assert.deepEqual(dispatch(owner, "today").result, ["09:00 Team meeting"]);
assert.equal(dispatch("guest", "save_note", "hello").ok, false);
assert.equal(dispatch(owner, "save_note", "").ok, false);
assert.equal(dispatch(owner, "disk_usage", "extra").ok, false);
assert.equal(dispatch(owner, "delete").ok, false);
assert.equal(dispatch(owner, "disk_usage").result.freeGiB, 12);
assert.equal(dispatch(owner, "save_note", "Review on Friday").result, 1);
const report = dispatch(owner, "digest").result;
assert.deepEqual(report, {emails: 2, events: 1, notes: 1});
console.log(report);
