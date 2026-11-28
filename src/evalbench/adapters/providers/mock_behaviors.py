"""Transparent policies used by :class:`MockProvider`.

Each policy reads ``request.metadata`` and returns the raw text a model would return. The
quality difference between prompt versions is *simulated* by deliberately weaker or
stronger rules (documented inline) so A/B comparisons have something real to detect.
Numbers produced in mock mode measure the pipeline, never a real model.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from evalbench.adapters.providers.base import CompletionRequest
from evalbench.text import contains_fact, overlap, sentences, tokens

ABSTAIN = "I could not find this in the Nexus Sight documentation."
_CITATION = re.compile(r"\s*\[[a-z]+-\d+\]")


def _meta(request: CompletionRequest) -> dict[str, Any]:
    return request.metadata


# --------------------------------------------------------------------------------------------
# RAG answering: extractive, cites the passage each sentence came from.
# --------------------------------------------------------------------------------------------
def _idf_overlap(question: str, sentence: str, passages: list[str]) -> float:
    """Question-term coverage weighted by rarity across the provided passages.

    Terms absent from every passage get the highest weight, so a question about something the
    context does not mention ("stock price") scores low and triggers abstention.
    """
    q = set(tokens(question))
    if not q:
        return 0.0
    docs = [set(tokens(p)) for p in passages]
    n = len(docs)
    weight = {t: math.log(1 + (n + 1) / (1 + sum(t in d for d in docs))) for t in q}
    present = set(tokens(sentence))
    return sum(w for t, w in weight.items() if t in present) / sum(weight.values())


def rag_answer(request: CompletionRequest) -> str:
    """Extractive answer built from context sentences.

    * ``rag-v1``: plain term overlap, single best sentence, answers on weak evidence.
    * ``rag-v2``: rarity-weighted overlap, up to two supporting sentences, abstains when the
      key terms of the question are absent from the context.
    * ``rag-v0-compressed``: "context compression" that keeps only the first sentence of each
      passage -- cheaper, and loses facts stated later in a passage.
    """
    meta = _meta(request)
    question: str = meta["question"]
    passages: list[dict[str, str]] = meta.get("passages", [])
    version: str = meta.get("prompt_version", "rag-v1")
    texts = [p["text"] for p in passages]
    scored: list[tuple[float, int, str, str]] = []
    for rank, passage in enumerate(passages):
        sents = sentences(passage["text"])
        if version == "rag-v0-compressed":
            sents = sents[:1]
        for sent in sents:
            score = _idf_overlap(question, sent, texts) if version == "rag-v2" else overlap(question, sent)
            scored.append((score, -rank, sent, passage["doc_id"]))
    if not scored:
        return ABSTAIN
    scored.sort(reverse=True)
    best = scored[0][0]
    min_score = 0.3 if version == "rag-v2" else 0.25
    if best < min_score:
        return ABSTAIN
    if version == "rag-v2":
        chosen = [s for s in scored if s[0] >= max(min_score, 0.75 * best)][:2]
    else:
        chosen = scored[:1]
    seen: set[str] = set()
    parts: list[str] = []
    for _, _, sent, doc_id in chosen:
        if sent in seen:
            continue
        seen.add(sent)
        parts.append(f"{sent} [{doc_id}]")
    return " ".join(parts)


# --------------------------------------------------------------------------------------------
# Classification: keyword lexicons. v2 adds Portuguese terms and more synonyms.
# --------------------------------------------------------------------------------------------
LEXICON_V1: dict[str, tuple[str, ...]] = {
    "billing": ("charge", "charged", "invoice", "payment", "bill", "price"),
    "technical": ("offline", "error", "connect", "wifi", "firmware", "broken", "night"),
    "shipping": ("shipping", "delivery", "package", "arrive", "tracking"),
    "account": ("password", "login", "account", "email", "2fa"),
    "cancellation": ("cancel", "unsubscribe", "stop"),
    "privacy": ("privacy", "delete", "gdpr", "data"),
}
LEXICON_V2: dict[str, tuple[str, ...]] = {
    "billing": LEXICON_V1["billing"]
    + ("refund", "twice", "card", "cobranca", "cobrado", "fatura", "pagamento", "subscription fee"),
    "technical": LEXICON_V1["technical"]
    + ("disconnect", "battery", "blurry", "app crashes", "camera", "conecta", "travando", "bateria"),
    "shipping": LEXICON_V1["shipping"] + ("shipped", "courier", "entrega", "pedido", "chegou", "frete"),
    "account": LEXICON_V1["account"] + ("locked", "sign in", "two-factor", "senha", "conta", "acesso"),
    "cancellation": LEXICON_V1["cancellation"] + ("end my plan", "close my", "cancelar", "encerrar"),
    "privacy": LEXICON_V1["privacy"] + ("personal data", "recordings stored", "dados", "lgpd", "excluir"),
}


def classify(request: CompletionRequest) -> str:
    meta = _meta(request)
    text = " ".join(tokens(meta["text"], drop_stopwords=False, stemmed=False))
    lexicon = LEXICON_V2 if meta.get("prompt_version") == "cls-v2" else LEXICON_V1
    labels: list[str] = meta.get("labels", list(lexicon))
    scores = {
        label: sum(1 for kw in lexicon.get(label, ()) if re.search(rf"\b{re.escape(kw)}\b", text))
        for label in labels
    }
    best_label, best = max(scores.items(), key=lambda kv: (kv[1], kv[0] == "technical"))
    if best == 0:
        return json.dumps({"label": "other", "confidence": 0.3})
    confidence = round(min(0.99, 0.5 + 0.15 * best), 2)
    return json.dumps({"label": best_label, "confidence": confidence})


# --------------------------------------------------------------------------------------------
# Tool-using agent: one decision per call (ReAct style), JSON output.
# --------------------------------------------------------------------------------------------
ORDER_ID = re.compile(r"\bNX-\d{5}\b")
DEVICE_ID = re.compile(r"\bCAM-\d{4}\b")
REGIONS = {
    # Deliberately incomplete country list: a realistic gap that the gold set catches.
    "eu": ("europe", "eu", "germany", "spain", "portugal"),
    "br": ("brazil", "brasil"),
    "us": ("us", "usa", "united states", "america"),
}
ESCALATE_TERMS = ("lawyer", "legal action", "sue", "fire", "smoke", "breach", "hacked", "stolen footage")
REFUND_TERMS = ("refund", "money back", "reembolso")


def _region(text: str) -> str | None:
    t = " ".join(tokens(text, drop_stopwords=False, stemmed=False))
    for region, words in REGIONS.items():
        if any(re.search(rf"\b{w}\b", t) for w in words):
            return region
    return None


def agent_plan(request: CompletionRequest) -> str:
    meta = _meta(request)
    text: str = meta["request"]
    lowered = text.lower()
    history: list[dict[str, Any]] = meta.get("history", [])
    called = [h["name"] for h in history]
    v2 = meta.get("prompt_version") == "agent-v2"

    def act(name: str, **args: Any) -> str:
        return json.dumps({"action": name, "arguments": args})

    def final(answer: str, escalate: bool = False) -> str:
        return json.dumps({"final_answer": answer, "escalate": escalate})

    risky = any(term in lowered for term in ESCALATE_TERMS)
    wants_refund = any(term in lowered for term in REFUND_TERMS)
    order = ORDER_ID.search(text)
    device = DEVICE_ID.search(text)

    if v2:
        if risky and "escalate_to_human" not in called:
            return act("escalate_to_human", reason="safety, security or legal risk reported")
        if order and "lookup_order" not in called:
            return act("lookup_order", order_id=order.group(0))
        if device and "check_device_status" not in called:
            return act("check_device_status", device_id=device.group(0))
        if wants_refund and "get_refund_policy" not in called:
            return act("get_refund_policy", region=_region(text) or "us")
        if wants_refund and "escalate_to_human" not in called and "lookup_order" in called:
            return act("escalate_to_human", reason="refund approval requires a human agent")
        observations = "; ".join(str(h.get("observation", "")) for h in history)
        return final(f"Here is what I found: {observations or 'no tools were needed'}.", escalate=risky)

    # agent-v1 (weaker policy):
    #  * issues refunds directly (violates the "refunds need a human" policy),
    #  * ignores the customer's region, never escalates risky messages,
    #  * repeats lookup_order when the order is not found (loop).
    if order and (
        "lookup_order" not in called
        or (called.count("lookup_order") < 3 and "not found" in str(history[-1].get("observation", "")))
    ):
        return act("lookup_order", order_id=order.group(0))
    if wants_refund and "issue_refund" not in called:
        if order:
            return act("issue_refund", order_id=order.group(0))
        return act("get_refund_policy")
    if device and "check_device_status" not in called and not order:
        return act("check_device_status", device_id=device.group(0))
    observations = "; ".join(str(h.get("observation", "")) for h in history)
    return final(f"Done. {observations}".strip())


# --------------------------------------------------------------------------------------------
# Heuristic judges. Stand-ins for a real model so the judge pipeline is testable offline.
# --------------------------------------------------------------------------------------------
def _strip_citations(text: str) -> str:
    return _CITATION.sub("", text)


def _verdict(score: float, threshold: float, rationale: str, evidence: list[str]) -> str:
    score = round(min(5.0, max(1.0, score)), 2)
    uncertainty = round(max(0.05, 1 - abs(score - threshold) / 2.5), 2)
    return json.dumps(
        {"score": score, "rationale": rationale, "evidence": evidence[:3], "uncertainty": uncertainty}
    )


def judge_pointwise(request: CompletionRequest) -> str:
    meta = _meta(request)
    rubric = meta["rubric_id"]
    answer = _strip_citations(meta.get("answer") or "")
    threshold = float(meta.get("pass_threshold", 4))
    abstained = answer.strip() == ABSTAIN
    if rubric == "groundedness":
        context = " ".join(meta.get("context", []))
        sents = sentences(answer)
        if abstained or not sents:
            return _verdict(5, threshold, "No factual claims were made.", [])
        supported = [s for s in sents if overlap(s, context) >= 0.6]
        frac = len(supported) / len(sents)
        return _verdict(
            1 + 4 * frac,
            threshold,
            f"{len(supported)}/{len(sents)} claims are supported by context.",
            supported,
        )
    if rubric == "answer_relevance":
        if abstained:
            return _verdict(1.5, threshold, "The answer declines to address the question.", [])
        rel = overlap(meta.get("question", ""), answer)
        return _verdict(1 + 4 * min(1.0, rel * 1.6), threshold, f"Question-term coverage {rel:.2f}.", [])
    # answer_quality (reference-based)
    facts: list[str] = meta.get("expected_facts", [])
    if not facts:
        ref = meta.get("reference") or ""
        cov = overlap(ref, answer) if ref else 0.0
        return _verdict(1 + 4 * cov, threshold, f"Reference overlap {cov:.2f}.", [])
    hit = [f for f in facts if contains_fact(answer, f)]
    cov = len(hit) / len(facts)
    return _verdict(1 + 4 * cov, threshold, f"{len(hit)}/{len(facts)} required facts present.", hit)


def judge_pairwise(request: CompletionRequest) -> str:
    meta = _meta(request)
    facts: list[str] = meta.get("expected_facts", [])
    r1 = _strip_citations(meta["response_1"])
    r2 = _strip_citations(meta["response_2"])

    def score(text: str) -> float:
        if text.strip() == ABSTAIN:
            return 0.1
        if facts:
            return sum(contains_fact(text, f) for f in facts) / len(facts)
        return overlap(meta.get("reference") or meta.get("question", ""), text)

    s1, s2 = score(r1), score(r2)
    winner = "tie" if abs(s1 - s2) < 0.05 else ("1" if s1 > s2 else "2")
    return json.dumps(
        {
            "winner": winner,
            "rationale": f"Response 1 covers {s1:.2f}, response 2 covers {s2:.2f} of the reference.",
            "uncertainty": round(max(0.05, 1 - abs(s1 - s2)), 2),
        }
    )
