"""The optional LLM path, exercised against a local mock of the chat-completions protocol.

No real language model is contacted by the test-suite; these tests check the
protocol handling, the validation of replies and the grounding guard.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from eoexplain.llm import LLMClassifier, LLMClient, LLMConfig, LLMError, classification_prompt, verbalise
from eoexplain.service import ExplanationService


class MockLLM(BaseHTTPRequestHandler):
    mode = "good"
    requests: list = []

    def log_message(self, *args):          # keep test output quiet
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockLLM.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        system, user = body["messages"][0]["content"], body["messages"][1]["content"]
        if "classify questions" in system:
            reply = {"good": 'Here you go: {"type": "contrastive"}', "garbage": "I think it is about drugs."}.get(
                MockLLM.mode, '{"type": "contrastive"}')
        elif MockLLM.mode == "hallucinate":
            reply = "The drug lowers the risk by 99 percent, as shown in a trial with 123456 participants, so it is best."
        else:
            facts = user.split("Facts to convey:\n", 1)[1]
            reply = "In short: " + " ".join(facts.split())[:600]
        payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture(scope="module")
def server():
    httpd = HTTPServer(("127.0.0.1", 0), MockLLM)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


@pytest.fixture()
def config(server):
    MockLLM.mode = "good"
    MockLLM.requests.clear()
    return LLMConfig(server, "mock-model", api_key="secret", timeout=5)


def test_chat_protocol(config):
    reply = LLMClient(config).chat("classify questions please", "Question: Why not B?")
    assert "contrastive" in reply
    sent = MockLLM.requests[-1]
    assert sent["path"] == "/v1/chat/completions" and sent["auth"] == "Bearer secret"
    assert sent["body"]["model"] == "mock-model" and sent["body"]["temperature"] == 0
    assert [m["role"] for m in sent["body"]["messages"]] == ["system", "user"]


def test_prompt_is_built_from_the_ontology(svc):
    prompt = classification_prompt(svc.eo)
    for t in svc.eo.types():
        assert f"- {t.key}: {t.label}" in prompt
    assert "Why this and not that?" in prompt or "Why administer this new drug" in prompt


def test_llm_classifier_accepts_valid_and_rejects_garbage(config, svc):
    classifier = LLMClassifier(LLMClient(config), svc.eo)
    assert classifier.predict("Why not a sulfonylurea?").type_key == "contrastive"
    MockLLM.mode = "garbage"
    assert classifier.predict("Why not a sulfonylurea?").type_key is None


def test_unreachable_server_raises_llm_error():
    client = LLMClient(LLMConfig("http://127.0.0.1:9", "m", timeout=1))
    with pytest.raises(LLMError):
        client.chat("s", "u")


def test_verbalise_accepts_grounded_and_rejects_ungrounded(config):
    facts = "An SGLT2 inhibitor is recommended. EMPA-REG OUTCOME, 7,020 participants: hazard ratio 0.86 (95% CI 0.74-0.99)."
    text, status = verbalise(LLMClient(config), "Which studies?", facts)
    assert text and status.startswith("llm")
    MockLLM.mode = "hallucinate"
    text, status = verbalise(LLMClient(config), "Which studies?", facts)
    assert text is None and "rejected" in status and "99" in status


def test_service_with_llm_strategy_and_verbaliser(config):
    svc = ExplanationService(llm_config=config)
    assert "llm" in svc.classifiers and svc.status()["llm"]["model"] == "mock-model"
    r = svc.ask("P3", "Why not a sulfonylurea?", strategy="llm", verbaliser="llm")
    assert r["type"] == "contrastive" and r["classification"]["strategy"] == "llm"
    assert r["verbalised_by"].startswith("llm") and r["llm_text"].startswith("In short:")
    assert r["reasoner"]["conforms"]                       # the ontology check does not depend on the wording
    MockLLM.mode = "hallucinate"
    r = svc.ask("P3", "Why not a sulfonylurea?", strategy="hybrid", verbaliser="llm")
    assert r["llm_text"] is None and "rejected" in r["verbalised_by"]
    assert r["text"].startswith("An SGLT2 inhibitor rather than a sulfonylurea")


def test_service_falls_back_when_llm_gives_garbage(config):
    svc = ExplanationService(llm_config=config)
    MockLLM.mode = "garbage"
    r = svc.ask("P1", "What if the patient had heart failure?", strategy="llm")
    assert r["type"] == "counterfactual" and r["classification"]["strategy"] == "llm->hybrid"
