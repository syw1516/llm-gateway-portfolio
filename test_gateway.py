"""Unit tests for the protocol translation layer.

Runs with the standard library only:  python3 -m unittest test_gateway
"""
import json
import unittest

from claude_compatibility import build_claude_to_openai_messages, build_claude_response

try:
    from gateway_core import _json_complete, normalize_tools
    HAVE_GATEWAY_CORE = True
except Exception:  # gateway_core needs fastapi/uvicorn/httpx, and is 3.12+ (PEP 701
    HAVE_GATEWAY_CORE = False  # f-strings); if it can't import, skip its pure-logic tests


class TestClaudeToOpenAIMessages(unittest.TestCase):
    def test_string_content_and_system(self):
        body = {
            "system": "You are terse.",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        }
        out = build_claude_to_openai_messages(body)
        self.assertEqual(out[0], {"role": "system", "content": "You are terse."})
        self.assertEqual(out[1], {"role": "user", "content": "hi"})
        self.assertEqual(out[2], {"role": "assistant", "content": "hello"})

    def test_tool_use_block_becomes_tool_calls(self):
        body = {"messages": [
            {"role": "user", "content": "read the file"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Let me read it."},
                {"type": "tool_use", "id": "toolu_1", "name": "read_file",
                 "input": {"path": "/tmp/a"}},
            ]},
        ]}
        out = build_claude_to_openai_messages(body)
        asst = out[1]
        self.assertEqual(asst["content"], "Let me read it.")
        tc = asst["tool_calls"][0]
        self.assertEqual(tc["id"], "toolu_1")
        self.assertEqual(tc["function"]["name"], "read_file")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"path": "/tmp/a"})

    def test_tool_result_becomes_tool_message(self):
        body = {"messages": [
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "file body"},
            ]},
        ]}
        out = build_claude_to_openai_messages(body)
        tool_msg = [m for m in out if m.get("role") == "tool"]
        self.assertEqual(len(tool_msg), 1)
        self.assertEqual(tool_msg[0]["tool_call_id"], "toolu_1")
        self.assertEqual(tool_msg[0]["content"], "file body")

    def test_system_as_list_of_blocks(self):
        body = {"system": [{"type": "text", "text": "rule one"}, "rule two"],
                "messages": [{"role": "user", "content": "x"}]}
        out = build_claude_to_openai_messages(body)
        self.assertIn("rule one", out[0]["content"])
        self.assertIn("rule two", out[0]["content"])
        self.assertEqual(out[0]["role"], "system")

    def test_non_dict_entries_are_ignored(self):
        body = {"messages": ["garbage", None, {"role": "user", "content": "ok"}]}
        out = build_claude_to_openai_messages(body)
        self.assertEqual(out[-1], {"role": "user", "content": "ok"})


class TestBuildClaudeResponse(unittest.TestCase):
    def test_plain_text_response(self):
        resp = build_claude_response({
            "id": "chatcmpl-1",
            "model": "gpt-x",
            "choices": [{"message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }, "claude-sonnet")
        self.assertEqual(resp["stop_reason"], "end_turn")
        self.assertEqual(resp["content"], [{"type": "text", "text": "done"}])
        self.assertEqual(resp["usage"], {"input_tokens": 10, "output_tokens": 5})
        self.assertEqual(resp["model"], "claude-sonnet")  # client-facing model name preserved

    def test_tool_call_with_valid_json_arguments(self):
        resp = build_claude_response({
            "choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [{"id": "tc_9", "function": {
                    "name": "read_file", "arguments": json.dumps({"path": "/a"})}}],
            }}],
        }, "m")
        self.assertEqual(resp["stop_reason"], "tool_use")
        block = resp["content"][-1]
        self.assertEqual(block["type"], "tool_use")
        self.assertEqual(block["input"], {"path": "/a"})
        self.assertEqual(block["id"], "tc_9")

    def test_truncated_arguments_degrade_to_raw_string(self):
        """Broken JSON in tool arguments must degrade to the raw string, not raise."""
        broken = '{"path": "/a"'  # truncated: missing closing brace
        resp = build_claude_response({
            "choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [{"id": "tc_9", "function": {
                    "name": "read_file", "arguments": broken}}],
            }}],
        }, "m")
        self.assertEqual(resp["content"][-1]["input"], broken)

    def test_empty_message_gets_empty_text_block(self):
        resp = build_claude_response({"choices": [{"message": {"role": "assistant", "content": None}}]}, "m")
        self.assertEqual(resp["content"], [{"type": "text", "text": ""}])
        self.assertEqual(resp["stop_reason"], "end_turn")

    def test_no_choices_yields_defaults(self):
        resp = build_claude_response({}, "m")
        self.assertEqual(resp["content"], [{"type": "text", "text": ""}])
        self.assertEqual(resp["usage"], {"input_tokens": 0, "output_tokens": 0})


class TestGatewayCoreLogic(unittest.TestCase):
    """Pure-function tests from gateway_core (skipped when its deps are unavailable)."""

    def setUp(self):
        if not HAVE_GATEWAY_CORE:
            self.skipTest("fastapi/uvicorn/httpx not installed")

    def test_json_complete_accepts_empty_as_zero_args(self):
        self.assertTrue(_json_complete(""))
        self.assertTrue(_json_complete("   "))
        self.assertTrue(_json_complete("{}"))
        self.assertTrue(_json_complete('{"a": 1}'))

    def test_json_complete_rejects_truncated(self):
        self.assertFalse(_json_complete('{"a": 1'))
        self.assertFalse(_json_complete('{"a": "unterminated'))

    def test_normalize_tools_filters_placeholder_entries(self):
        out = normalize_tools([
            {"type": "function", "name": "ok_tool", "description": "d", "parameters": {}},
            {"type": "function", "name": "", "description": "placeholder", "parameters": {}},
            {"name": "claude_style", "input_schema": {"type": "object"}},
        ])
        names = [t["function"]["name"] for t in out]
        self.assertEqual(names, ["ok_tool", "claude_style"])
        self.assertEqual(out[1]["function"]["parameters"], {"type": "object"})


if __name__ == "__main__":
    unittest.main()
