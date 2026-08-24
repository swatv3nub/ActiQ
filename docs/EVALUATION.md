# ActiQ Evaluation Report

_Generated: 2026-08-24 — agent pipeline with MockLLMProvider (offline)_

| Metric | Value |
|---|---|
| Evaluation cases | 7 |
| Functional accuracy | 100.0% |
| Tool selection accuracy | 100.0% |
| Grounding accuracy | 100.0% |
| Citation/source accuracy | 100.0% |
| Average end-to-end latency | 1.29 ms |

## Per-case results

| Case | Intent (exp→act) | Tools used | Verification | Conf | Latency (ms) | Pass |
|---|---|---|---|---|---|---|
| eval_01 | COMMUTE→COMMUTE | CommutePlannerTool | PARTIALLY_VERIFIED | 0.85 | 1.9 | PASS |
| eval_02 | TEAM→TEAM | TeamStatusTool | VERIFIED | 0.95 | 1.37 | PASS |
| eval_03 | DESK→DESK | DeskAvailabilityTool | VERIFIED | 0.95 | 1.87 | PASS |
| eval_04 | MEETING→MEETING | MeetingLookupTool | VERIFIED | 0.95 | 0.81 | PASS |
| eval_05 | DESK→DESK | DeskAvailabilityTool | VERIFIED | 0.95 | 1.24 | PASS |
| eval_06 | MIXED→MIXED | CommutePlannerTool, MeetingLookupTool | PARTIALLY_VERIFIED | 0.85 | 1.43 | PASS |
| eval_07 | KNOWLEDGE→KNOWLEDGE | KnowledgeSearchTool | PARTIALLY_VERIFIED | 0.85 | 0.42 | PASS |

## Notes

- Numbers are produced by `pytest tests/test_evaluation.py` against the
  deterministic services + mock maps dataset + MockLLMProvider.
- With a real Gemini/Groq key configured, only phrasing changes;
  routing, tools, sources and verification are provider-independent.
