"""FAQ RAG application over the (fictional) Nexus Sight help center."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field

from evalbench.adapters.applications.base import AppConfig, AppContext, Application, AppOutput, provider_of
from evalbench.adapters.applications.retrieval import Passage, Retriever, load_knowledge_base, rerank
from evalbench.adapters.providers.base import ChatMessage, CompletionRequest
from evalbench.datasets.schema import TaskType
from evalbench.tracing import otel

CITATION = re.compile(r"\[([a-z]+-\d+)\]")

SYSTEM_PROMPTS = {
    "rag-v1": (
        "You are the Nexus Sight support assistant. Answer the question using the context. "
        "Cite the document id in square brackets, e.g. [kb-001]."
    ),
    "rag-v2": (
        "You are the Nexus Sight support assistant. Answer ONLY with facts stated in the context. "
        "After every sentence cite its source document id in square brackets, e.g. [kb-001]. "
        "If the context does not contain the answer reply exactly: "
        "'I could not find this in the Nexus Sight documentation.' Never invent prices, dates or limits."
    ),
}


class RagConfig(AppConfig):
    prompt_version: str = "rag-v1"
    retrieval: Literal["vector", "bm25", "hybrid"] = "vector"
    top_k: int = Field(5, ge=1, le=100, description="Candidates fetched from the retriever.")
    reranker: bool = False
    rerank_top_n: int = Field(5, ge=1, le=50, description="Passages kept after reranking.")
    knowledge_base: str = "data/knowledge/nexus_sight_faq.yaml"


@lru_cache(maxsize=8)
def _retriever(path: str) -> Retriever:
    return Retriever(load_knowledge_base(Path(path)))


def _dedupe_docs(passages: list[Passage]) -> list[str]:
    seen: list[str] = []
    for p in passages:
        if p.doc_id not in seen:
            seen.append(p.doc_id)
    return seen


class RagFaqApplication(Application):
    task_type: ClassVar[TaskType] = TaskType.RAG
    config: RagConfig

    async def run(self, case_input: str, ctx: AppContext) -> AppOutput:
        cfg = self.config
        retriever = _retriever(cfg.knowledge_base)
        with otel.span(
            "retrieval", "retriever", **{"retrieval.mode": cfg.retrieval, "retrieval.top_k": cfg.top_k}
        ) as s:
            candidates = retriever.search(case_input, cfg.top_k, cfg.retrieval)
            otel.set_attributes(s, **{"retrieval.returned": len(candidates)})
        context = candidates
        if cfg.reranker:
            with otel.span("rerank", "reranker", **{"rerank.top_n": cfg.rerank_top_n}):
                context = rerank(case_input, candidates, cfg.rerank_top_n)
        prompt_context = "\n\n".join(f"[{p.doc_id}] {p.title}: {p.text}" for p in context)
        request = CompletionRequest(
            model=self.model_for(ctx),
            temperature=ctx.temperature,
            max_tokens=cfg.max_tokens,
            messages=[
                ChatMessage(
                    role="system", content=SYSTEM_PROMPTS.get(cfg.prompt_version, SYSTEM_PROMPTS["rag-v1"])
                ),
                ChatMessage(role="user", content=f"Context:\n{prompt_context}\n\nQuestion: {case_input}"),
            ],
            metadata={
                "task": "rag_answer",
                "prompt_version": cfg.prompt_version,
                "question": case_input,
                "passages": [{"doc_id": p.doc_id, "text": p.text} for p in context],
            },
        )
        response = await provider_of(ctx).complete(request)
        with otel.span("parse citations", "parser"):
            citations = list(dict.fromkeys(CITATION.findall(response.text)))
        return AppOutput(
            answer=response.text.strip(),
            retrieved_doc_ids=_dedupe_docs(context),
            context=[p.text for p in context],
            citations=citations,
            steps=1,
            raw={"candidate_doc_ids": _dedupe_docs(candidates)},
        )
