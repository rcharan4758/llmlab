# Interview prep: what this repo lets you explain with evidence

Use it as practice, not as a script. Only describe a piece as yours once you have run it and can walk through the code.
Answer from what you actually saw when you ran it.

## RAG
- **Why hybrid retrieval?** Run `deployctl rollback payment-gateway` and a paraphrased question; compare `ranks` per hit.
- **How do you stop a user from retrieving documents they can't see?** Point at `HybridIndex.search(acl=...)` and the test that
  shows the salary answer flips between `acl=["all"]` and `["hr"]`. Say why post-filtering is worse.
- **How do you pick chunk size?** Change `max_chars` in `build_stack`, rerun `make eval`, read recall@k and answer F1.

## Evals and judges
- **How do you know a change helped?** Fixed dataset, fixed metrics, committed baseline, a gate that exits non-zero.
- **Can you trust an LLM judge?** Not by default. Pairwise position swap, parse-failure counts, then kappa vs blind human labels.
  Be honest that the demo labels here are synthetic, and say what real labeling would involve.
- **What is quadratic-weighted kappa and why use it for 1–5 scores?** Disagreeing by 3 is worse than by 1; plain accuracy ignores that.

## Graph RAG
- **When does a graph beat vector search?** Multi-hop questions where the answer spans documents. Run q20 and q21 at `k=2`
  with and without `--graph`.
- **What can go wrong?** Extraction errors become false facts. Look at validation and `failed_chunks`.

## Reliability
- **Walk me through a circuit breaker.** closed → open after N failures → half-open after cooldown → one probe → closed or open.
  The test with the fake clock demonstrates each transition.
- **Why jitter?** Many clients retrying on the same schedule hit the recovering service together.
- **How do you handle a model that returns bad JSON?** Validate, re-prompt with the error, cap the repairs, then fall back.

## Agents
- **How do you keep a multi-agent system from running away?** Call budget, round cap, de-duplicated follow-ups, a critic
  that can only request searches, and a writer that reports unsupported findings instead of hiding them.

## Fine-tuning and distillation
- **When do you fine-tune vs improve retrieval/prompting?** Fine-tune for style, format and cost; use retrieval for knowledge
  that changes. The dry-run warns below 200 examples for that reason.
- **How do you know a distilled student is good enough?** Same eval set, `compare()`: quality retained, refusal behaviour
  preserved, and cost ratio. State plainly that training was not run in this repo.

## Questions to ask yourself before the interview
1. What numbers did I get from a **real** model, and what did they show?
2. Which failure did I find by breaking this on purpose?
3. What would I change first at 100× the corpus size?
