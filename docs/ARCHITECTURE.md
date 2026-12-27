# Architecture and design decisions

```
corpus (.md + front matter: title, acl)
   └─ chunk (heading-aware, sentence-packed, 1-sentence overlap)
        ├─ HybridIndex: BM25 + dense (TF-IDF default) → Reciprocal Rank Fusion, ACL filter inside search
        │     └─ RAGPipeline: retrieve → render versioned prompt → LLM → citations resolved to chunk ids
        └─ KnowledgeGraph: LLM triple extraction → validate → networkx MultiDiGraph
              └─ GraphRAGPipeline: link entities → k-hop expand → graph facts + hybrid hits (ACL-checked)

LLM (Protocol) ── GroqLLM | FakeLLM ── TracedLLM(Tracer → JSONL)
Gateway: providers[] → breaker → retry(full jitter) → schema validate/repair → cache; rate limit per key
Evals: dataset → pipeline → metrics + LLMJudge → EvalReport → RunRegistry → gate (exit 0/1/2)
Calibration: judge scores vs blind human labels → kappa, bias, correction
Agents: plan → parallel RAG researchers → critic → (follow-ups) → writer, under a call budget
Distill: teacher RAG → reference-free judge filter → SFT examples → validate/dedupe/split → manifest → LoRA
```

## Decisions worth defending

- **ACL inside retrieval, not after generation.** Filtering after the model has seen a restricted chunk is a leak. Filtering
  after retrieval can also starve the top-k. Here the index never returns chunks the caller may not see, and graph facts
  inherit the ACL of the chunk they were extracted from.
- **Hybrid with RRF.** BM25 wins on exact tokens (commands, ids); dense wins on paraphrase. RRF fuses ranks, so there is no
  score-scale tuning.
- **Refusal is a first-class outcome.** The eval set has unanswerable and access-denied questions, and the gate watches
  `false_refusal_rate` and `refusal_accuracy` so that "more cautious" and "more helpful" regressions are both caught.
- **Judges are measured, not trusted.** Pairwise runs both orders; pointwise reports parse failures instead of inventing
  scores; calibration against blind human labels is a separate, explicit step.
- **Prompts are versioned artifacts.** Every run records `name@vN:hash`, so a metric change can be tied to a prompt change.
- **A 400 is not an outage.** The gateway fails fast on client errors and does not count them against provider health.
- **Budgets beat hope.** The agent has a hard LLM-call cap, a round cap and de-duplicated follow-ups, and it still returns a
  report (with a note) when the budget runs out.
- **Fine-tuning is gated by data quality first.** Citations must resolve, duplicates are removed (they leak across the
  split), and the split is a stable hash so it never reshuffles.

## Known limits

- FakeLLM is heuristic; real models behave differently (see README).
- TF-IDF "dense" retrieval is a stand-in for embeddings.
- The graph is built from single chunks; no cross-chunk coreference or entity merging beyond normalization.
- The gateway cache is in-process and unbounded in time (no TTL); the breaker state is per process.
