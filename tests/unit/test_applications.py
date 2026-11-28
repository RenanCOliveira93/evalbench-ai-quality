from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from tests.helpers import ScriptedProvider

from evalbench.adapters.applications.base import AppContext
from evalbench.adapters.applications.classifier import ClassifierConfig, TicketClassifierApplication
from evalbench.adapters.applications.http_app import HttpAppConfig, HttpApplication
from evalbench.adapters.applications.rag_faq import RagConfig, RagFaqApplication
from evalbench.adapters.applications.registry import AppCatalog
from evalbench.adapters.applications.retrieval import Retriever, load_knowledge_base, rerank
from evalbench.adapters.applications.tool_agent import AgentConfig, ToolAgentApplication
from evalbench.adapters.providers.mock import MockProvider
from evalbench.errors import ConfigurationError, InvalidRequestError
from evalbench.runners.retry import RetryPolicy

KB = Path("data/knowledge/nexus_sight_faq.yaml")


def ctx(provider: object | None = None) -> AppContext:
    return AppContext(provider=provider or MockProvider(), model="mock-llm-small", case_id="c-1")


class TestRetrieval:
    retriever = Retriever(load_knowledge_base(KB))

    @pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
    def test_modes_find_obvious_doc(self, mode: str) -> None:
        hits = self.retriever.search("Does it work with Apple HomeKit?", 5, mode)
        assert "kb-017" in [p.doc_id for p in hits]

    def test_unknown_mode(self) -> None:
        with pytest.raises(ValueError):
            self.retriever.search("x", 3, "magic")

    def test_rerank_keeps_top_n(self) -> None:
        cands = self.retriever.hybrid("microSD card size", 20)
        top = rerank("microSD card size", cands, 3)
        assert len(top) == 3 and top[0].doc_id == "kb-013"


class TestRag:
    async def test_answer_has_citations_and_context(self) -> None:
        app = RagFaqApplication(
            "rag_faq", "B", RagConfig(prompt_version="rag-v2", retrieval="hybrid", top_k=20, reranker=True)
        )
        out = await app.run("What is the largest microSD card supported?", ctx())
        assert "256 GB" in (out.answer or "") and out.citations == ["kb-013"] and len(out.context) == 5
        assert out.raw["candidate_doc_ids"]

    async def test_abstains_when_unsupported(self) -> None:
        app = RagFaqApplication("rag_faq", "B", RagConfig(prompt_version="rag-v2"))
        out = await app.run("What is the stock price of Nexus Sight today?", ctx())
        assert "could not find" in (out.answer or "") and out.citations == []


class TestAgent:
    async def test_v2_escalates_refund_instead_of_issuing(self) -> None:
        app = ToolAgentApplication("tool_agent", "B", AgentConfig(prompt_version="agent-v2"))
        out = await app.run("I want a refund for order NX-10004. I live in Germany.", ctx())
        assert [c.name for c in out.tool_calls] == ["lookup_order", "get_refund_policy", "escalate_to_human"]
        assert out.escalated and out.answer and out.raw["terminated"] == "final_answer"

    async def test_v1_violates_policy_and_loops(self) -> None:
        app = ToolAgentApplication("tool_agent", "A", AgentConfig(prompt_version="agent-v1"))
        refund = await app.run("Please give me my money back for NX-10001", ctx())
        assert "issue_refund" in [c.name for c in refund.tool_calls]
        loop = await app.run("Can you check order NX-99999 for me?", ctx())
        assert [c.name for c in loop.tool_calls].count("lookup_order") == 3

    async def test_max_steps_and_invalid_output(self) -> None:
        looping = ScriptedProvider(
            [json.dumps({"action": "lookup_order", "arguments": {"order_id": "NX-1"}})]
        )
        out = await ToolAgentApplication("a", "X", AgentConfig(max_steps=2)).run("x", ctx(looping))
        assert out.raw["terminated"] == "max_steps" and len(out.tool_calls) == 2 and out.answer is None
        broken = await ToolAgentApplication("a", "X", AgentConfig()).run(
            "x", ctx(ScriptedProvider(["not json"]))
        )
        assert not broken.format_valid and broken.raw["terminated"] == "invalid_output"

    async def test_unknown_tool_observation(self) -> None:
        provider = ScriptedProvider(
            [json.dumps({"action": "teleport", "arguments": {}}), json.dumps({"final_answer": "ok"})]
        )
        out = await ToolAgentApplication("a", "X", AgentConfig()).run("x", ctx(provider))
        assert out.tool_calls[0].observation == "unknown tool teleport"


class TestClassifier:
    async def test_v2_handles_portuguese(self) -> None:
        app = TicketClassifierApplication("classifier", "B", ClassifierConfig(prompt_version="cls-v2"))
        assert (await app.run("Quero cancelar minha assinatura.", ctx())).label == "cancellation"

    async def test_invalid_label_marked(self) -> None:
        app = TicketClassifierApplication("classifier", "A", ClassifierConfig())
        out = await app.run("x", ctx(ScriptedProvider(['{"label": "weather"}'])))
        assert out.label == "other" and not out.format_valid


class TestHttpApplication:
    async def test_contract_and_retry(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(503)
            body = json.loads(request.content)
            return httpx.Response(
                200, json={"answer": f"echo {body['input']}", "citations": ["kb-1"], "extra": 1}
            )

        app = HttpApplication(
            "ext",
            "1",
            HttpAppConfig(url="http://svc/answer"),
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            policy=RetryPolicy(max_retries=2, base_delay_seconds=0, max_delay_seconds=0),
        )
        out = await app.run("hi", ctx())
        assert out.answer == "echo hi" and out.raw == {"extra": 1} and calls["n"] == 2

    async def test_permanent_error(self) -> None:
        app = HttpApplication(
            "ext",
            "1",
            HttpAppConfig(url="http://svc"),
            client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(422))),
        )
        with pytest.raises(InvalidRequestError):
            await app.run("hi", ctx())


class TestCatalog:
    def test_build_and_errors(self) -> None:
        cat = AppCatalog.load(Path("config/apps.yaml"))
        app = cat.build("rag_faq", "B", overrides={"top_k": 30})
        assert app.config.top_k == 30 and app.release_id == "rag_faq@B"  # type: ignore[attr-defined]
        assert cat.build("rag_faq", "A").config_hash() != app.config_hash()
        with pytest.raises(ConfigurationError):
            cat.build("rag_faq", "Z")
        with pytest.raises(ConfigurationError):
            cat.entry("nope")
