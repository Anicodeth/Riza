import json
import os
import unittest
from unittest.mock import patch

from lab.agents import (ANTHROPIC_DEFAULT_MODEL, MAX_TOKENS, AnthropicEndpoint, ChatEndpoint, consult,
                        parse_json_text, provider_from_env)

DRAFT = {"proposal": "Test", "limitations": "Synthetic", "next_test": "Reproduce", "source_ids": ["p"]}
ANTHROPIC_ENV = {"LAB_LLM_PROVIDER": "anthropic", "LAB_LLM_API_KEY": "sk-test"}
OPENAI_ENV = {"LAB_LLM_PROVIDER": "openai-compatible", "LAB_LLM_ENDPOINT": "https://example.org/v1/chat/completions",
              "LAB_LLM_API_KEY": "k", "LAB_LLM_MODEL": "m"}


def no_network(req):
    raise AssertionError("network access attempted")


class ProviderSelectionTests(unittest.TestCase):
    def test_default_is_openai_compatible(self):
        env = {k: v for k, v in OPENAI_ENV.items() if k != "LAB_LLM_PROVIDER"}
        with patch.dict(os.environ, env, clear=True):
            self.assertIsInstance(provider_from_env(opener=no_network), ChatEndpoint)

    def test_anthropic_selected(self):
        with patch.dict(os.environ, ANTHROPIC_ENV, clear=True):
            p = provider_from_env(opener=no_network)
        self.assertIsInstance(p, AnthropicEndpoint)
        self.assertEqual(p.model, ANTHROPIC_DEFAULT_MODEL)

    def test_unknown_provider(self):
        with patch.dict(os.environ, {"LAB_LLM_PROVIDER": "other"}, clear=True):
            with self.assertRaises(ValueError):
                provider_from_env()

    def test_https_required(self):
        with patch.dict(os.environ, {**OPENAI_ENV, "LAB_LLM_ENDPOINT": "http://x"}, clear=True):
            with self.assertRaises(ValueError):
                ChatEndpoint()
        with patch.dict(os.environ, {**ANTHROPIC_ENV, "LAB_ANTHROPIC_ENDPOINT": "http://x"}, clear=True):
            with self.assertRaises(ValueError):
                AnthropicEndpoint()


class AnthropicAdapterTests(unittest.TestCase):
    def endpoint(self, **env):
        with patch.dict(os.environ, {**ANTHROPIC_ENV, **env}, clear=True):
            return AnthropicEndpoint(opener=no_network)

    def test_request_construction(self):
        req = self.endpoint().build_request("SYSTEM", {"paper": {"id": "p"}})
        self.assertEqual(req.full_url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(req.get_method(), "POST")
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(headers["x-api-key"], "sk-test")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertEqual(headers["content-type"], "application/json")
        self.assertNotIn("authorization", headers)
        body = json.loads(req.data)
        self.assertEqual(body["model"], "claude-opus-5-5")
        self.assertEqual(body["system"], "SYSTEM")
        self.assertEqual(body["max_tokens"], MAX_TOKENS)
        self.assertEqual(body["messages"], [{"role": "user", "content": json.dumps({"paper": {"id": "p"}})}])
        self.assertNotIn("tools", body)

    def test_fallbacks_toggle_and_model_override(self):
        ep = self.endpoint(LAB_ANTHROPIC_FALLBACKS="0", LAB_LLM_MODEL="claude-sonnet-5-5",
                           LAB_ANTHROPIC_API_KEY="sk-specific")
        req = ep.build_request("s", {})
        body = json.loads(req.data)
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertNotIn("fallbacks", body)
        self.assertNotIn("anthropic-beta", headers)
        self.assertEqual(body["model"], "claude-sonnet-5-5")
        self.assertEqual(headers["x-api-key"], "sk-specific")

    def test_response_parsing(self):
        raw = json.dumps({"type": "message", "stop_reason": "end_turn", "content": [
            {"type": "thinking", "thinking": ""},
            {"type": "text", "text": "```json\n" + json.dumps(DRAFT) + "\n```"}]}).encode()
        self.assertEqual(AnthropicEndpoint.parse_response(raw), DRAFT)

    def test_response_failures(self):
        cases = [
            {"type": "error", "error": {"type": "overloaded_error"}},
            {"type": "message", "stop_reason": "refusal", "content": []},
            {"type": "message", "stop_reason": "max_tokens", "content": [{"type": "text", "text": "{"}]},
            {"type": "message", "stop_reason": "end_turn", "content": []},
            {"type": "message", "stop_reason": "end_turn", "content": [{"type": "text", "text": "[1]"}]},
        ]
        for case in cases:
            with self.assertRaises((ValueError, RuntimeError)):
                AnthropicEndpoint.parse_response(json.dumps(case).encode())

    def test_consult_with_fake_transport_never_executes_output(self):
        malicious = dict(DRAFT, proposal="__import__('os').system('echo pwned')")
        reply = json.dumps({"type": "message", "stop_reason": "end_turn",
                            "content": [{"type": "text", "text": json.dumps(malicious)}]}).encode()
        sent = []
        def opener(req):
            sent.append(req)
            return reply
        with patch.dict(os.environ, ANTHROPIC_ENV, clear=True):
            ep = AnthropicEndpoint(opener=opener)
        out = consult(ep, {"id": "p"}, ["statistician", "ml_scientist"], 2)
        self.assertEqual(len(sent), 2)
        self.assertEqual([o["status"] for o in out], ["Draft", "Draft"])
        self.assertEqual(out[0]["output"]["proposal"], malicious["proposal"])  # stored as inert text

    def test_budget_still_enforced(self):
        with self.assertRaises(ValueError):
            consult(self.endpoint(), {"id": "p"}, ["statistician"] * 2, 2)


class ChatAdapterTests(unittest.TestCase):
    def test_request_and_parse(self):
        with patch.dict(os.environ, OPENAI_ENV, clear=True):
            ep = ChatEndpoint(opener=no_network)
        req = ep.build_request("S", {"a": 1})
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(headers["authorization"], "Bearer k")
        body = json.loads(req.data)
        self.assertEqual(body["messages"][0], {"role": "system", "content": "S"})
        self.assertEqual(body["max_tokens"], MAX_TOKENS)
        raw = json.dumps({"choices": [{"message": {"content": json.dumps(DRAFT)}}]}).encode()
        self.assertEqual(ChatEndpoint.parse_response(raw), DRAFT)

    def test_parse_json_text(self):
        self.assertEqual(parse_json_text(' {"a": 1} '), {"a": 1})
        with self.assertRaises(ValueError):
            parse_json_text("not json")


if __name__ == "__main__":
    unittest.main()
