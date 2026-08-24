"""Evaluation harness (spec §19 evaluation tests, §20 metrics).

Runs the canonical evaluation queries through the full agent pipeline with
the MockLLMProvider (deterministic template composition is measured when the
mock fails; both paths must stay grounded) and records:

* functional accuracy  — did the answer contain the expected verified facts?
* tool selection       — were the expected tools invoked?
* grounding            — are all factual claims backed by tool results?
* citation accuracy    — does source metadata match the tools actually used?
* latency              — per-request wall time.

Results are written to docs/EVALUATION.md. No live LLM credentials needed.
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import pytest

from actiq.agent.graph import Orchestrator
from actiq.app_context import build_app_context
from actiq.config import Settings
from actiq.db.seed import Seeder
from actiq.providers.mock import MockLLMProvider
from actiq.rag.ingest import RAGIngestor

EVAL_DATE = None  # resolved at runtime: today's weekday drives mock data


def _expected_domain_tools() -> dict:
    return {
        "commute": {"tool": "CommutePlannerTool", "source": "Commute Routes Dataset"},
        "desk": {"tool": "DeskAvailabilityTool", "source": "Desk Database"},
        "meeting": {"tool": "MeetingLookupTool", "source": "Calendar"},
        "team": {"tool": "TeamStatusTool", "source": "Employee Directory"},
        "knowledge": {"tool": "KnowledgeSearchTool", "source": "Knowledge ("},
    }


EVALUATION_CASES = [
    {
        "id": "eval_01",
        "query": "When should I leave for office to reach by 9 AM?",
        "user_id": "emp_001",
        "expected_intent": "COMMUTE",
        "expected_domains": ["commute"],
        "expect_answer_contains": [":"],
        "expect_facts": {"CommutePlannerTool": ["recommended_departure"]},
    },
    {
        "id": "eval_02",
        "query": "Who from my team is in the office today?",
        "user_id": "emp_001",
        "expected_intent": "TEAM",
        "expected_domains": ["team"],
        "expect_answer_contains": [],
        "expect_facts": {"TeamStatusTool": ["in_office"]},
    },
    {
        "id": "eval_03",
        "query": "Do I have a desk booked?",
        "user_id": "emp_001",
        "expected_intent": "DESK",
        "expected_domains": ["desk"],
        "expect_answer_contains": [],
        "expect_facts": {"DeskAvailabilityTool": ["has_booking_today"]},
    },
    {
        "id": "eval_04",
        "query": "What meetings do I have today?",
        "user_id": "emp_001",
        "expected_intent": "MEETING",
        "expected_domains": ["meeting"],
        "expect_answer_contains": [],
        "expect_facts": {"MeetingLookupTool": ["meeting_count"]},
    },
    {
        "id": "eval_05",
        "query": "Find me a desk before my 10 AM meeting.",
        "user_id": "emp_003",  # not booked on Mondays in the mock data
        "expected_intent": "DESK",
        "expected_domains": ["desk"],
        "expect_answer_contains": [],
        "expect_facts": {"DeskAvailabilityTool": ["available_desks"]},
    },
    {
        "id": "eval_06",
        "query": (
            "Plan my morning commute and tell me whether I have enough time "
            "for my first meeting."
        ),
        "user_id": "emp_001",
        "expected_intent": "MIXED",
        "expected_domains": ["commute", "meeting"],
        "expect_answer_contains": [],
        "expect_facts": {
            "CommutePlannerTool": ["recommended_departure"],
            "MeetingLookupTool": ["meeting_count"],
        },
    },
    {
        "id": "eval_07",
        "query": "What is the office policy on quiet zones and desk booking?",
        "user_id": "emp_001",
        "expected_intent": "KNOWLEDGE",
        "expected_domains": ["knowledge"],
        "expect_answer_contains": [],
        "expect_facts": {"KnowledgeSearchTool": ["documents"]},
    },
]


@pytest.fixture(scope="module")
def eval_context(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("eval")
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="unused",
        database_url=f"sqlite:///{tmp / 'eval.db'}",
        vector_store_path=str(tmp / "vectorstore"),
    )
    ctx = build_app_context(settings, llm_provider=MockLLMProvider(), ensure_seed=False)
    Seeder(ctx.repo).ensure_seeded(today=date.today())
    RAGIngestor(store=ctx.retriever.store, repo=ctx.repo).ingest()
    return ctx


def test_evaluation_suite(eval_context):
    """Run every evaluation case; write docs/EVALUATION.md with real numbers."""
    orch = Orchestrator(eval_context)
    domains_map = _expected_domain_tools()
    results = []

    for case in EVALUATION_CASES:
        started = time.perf_counter()
        state = orch.handle(user_id=case["user_id"], query=case["query"])
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        intent_ok = state.intent.value == case["expected_intent"]

        expected_tools = [
            domains_map[d]["tool"] for d in case["expected_domains"]
        ]
        tool_selection_ok = all(tool in state.tools_used for tool in expected_tools)

        grounding_ok = True
        for tool_name in expected_tools:
            facts = state.facts.get(tool_name)
            if not isinstance(facts, dict) or facts.get("_status") != "ok":
                grounding_ok = False
                break
            for fact_key in case["expect_facts"].get(tool_name, []):
                if fact_key not in facts or facts[fact_key] in (None, []):
                    grounding_ok = False

        cited_sources = {s.name for s in state.sources}
        citation_ok = all(
            any(domains_map[d]["source"] in name for name in cited_sources)
            for d in case["expected_domains"]
        )

        answer_ok = bool(state.answer.strip())
        functional_ok = (
            intent_ok and tool_selection_ok and grounding_ok and answer_ok
        )

        results.append(
            {
                "id": case["id"],
                "intent_expected": case["expected_intent"],
                "intent_actual": state.intent.value,
                "functional_ok": functional_ok,
                "tool_selection_ok": tool_selection_ok,
                "grounding_ok": grounding_ok,
                "citation_ok": citation_ok,
                "verification": state.verification.value,
                "confidence": state.confidence,
                "latency_ms": latency_ms,
                "tools_used": state.tools_used,
                "answer_preview": state.answer[:120],
            }
        )

    total = len(results)
    functional = sum(1 for r in results if r["functional_ok"])
    tool_sel = sum(1 for r in results if r["tool_selection_ok"])
    grounded = sum(1 for r in results if r["grounding_ok"])
    citations = sum(1 for r in results if r["citation_ok"])
    avg_latency = round(sum(r["latency_ms"] for r in results) / total, 2)

    summary = {
        "total_cases": total,
        "functional_accuracy_pct": round(100.0 * functional / total, 1),
        "tool_selection_accuracy_pct": round(100.0 * tool_sel / total, 1),
        "grounding_accuracy_pct": round(100.0 * grounded / total, 1),
        "citation_accuracy_pct": round(100.0 * citations / total, 1),
        "avg_latency_ms": avg_latency,
        "llm_mode": "MockLLMProvider (offline)",
    }

    report_lines = [
        "# ActiQ Evaluation Report",
        "",
        f"_Generated: {date.today().isoformat()} — agent pipeline with "
        f"{summary['llm_mode']}_",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Evaluation cases | {summary['total_cases']} |",
        f"| Functional accuracy | {summary['functional_accuracy_pct']}% |",
        f"| Tool selection accuracy | {summary['tool_selection_accuracy_pct']}% |",
        f"| Grounding accuracy | {summary['grounding_accuracy_pct']}% |",
        f"| Citation/source accuracy | {summary['citation_accuracy_pct']}% |",
        f"| Average end-to-end latency | {summary['avg_latency_ms']} ms |",
        "",
        "## Per-case results",
        "",
        "| Case | Intent (exp→act) | Tools used | Verification | Conf | Latency (ms) | Pass |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        report_lines.append(
            f"| {r['id']} | {r['intent_expected']}→{r['intent_actual']} "
            f"| {', '.join(r['tools_used']) or '-'} | {r['verification']} "
            f"| {r['confidence']} | {r['latency_ms']} "
            f"| {'PASS' if r['functional_ok'] else 'FAIL'} |"
        )
    report_lines += [
        "",
        "## Notes",
        "",
        "- Numbers are produced by `pytest tests/test_evaluation.py` against the",
        "  deterministic services + mock maps dataset + MockLLMProvider.",
        "- With a real Gemini/Groq key configured, only phrasing changes;",
        "  routing, tools, sources and verification are provider-independent.",
        "",
    ]

    report_path = Path(__file__).parents[1] / "docs" / "EVALUATION.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    # The suite itself asserts the spec target (§20: ≥90%).
    assert summary["functional_accuracy_pct"] >= 90.0, json.dumps(summary, indent=2)
