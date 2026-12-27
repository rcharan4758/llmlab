from conftest import ScriptedLLM
from llmlab.evals import load_examples
from llmlab.evals.retrieval import recall_at_k
from llmlab.kg import KnowledgeGraph, Triple, extract_triples, norm_entity


def test_extraction_repairs_fenced_json_and_normalizes_entities():
    raw = '```json\n[{"subject": "The Payments Team", "relation": "owns", "object": "Gateway",},]\n```'
    triples, ok = extract_triples(ScriptedLLM(raw), "text", source="d#0")
    assert ok and triples == [Triple("payments team", "owns", "gateway", "d#0")]


def test_extraction_drops_self_loops_duplicates_and_incomplete_items():
    raw = ('[{"subject":"a","relation":"owns","object":"a"},{"subject":"a","relation":"owns","object":"b"},'
           '{"subject":"a","relation":"owns","object":"b"},{"subject":"a","relation":"","object":"c"},"junk"]')
    triples, ok = extract_triples(ScriptedLLM(raw), "t")
    assert ok and len(triples) == 1


def test_extraction_reports_unparseable_output():
    triples, ok = extract_triples(ScriptedLLM("I could not find any facts, sorry"), "t")
    assert triples == [] and not ok


def test_norm_entity():
    assert norm_entity("  The  Payments Team. ") == "payments team"


def test_graph_built_from_corpus(stack):
    stats = stack.kg.stats()
    assert stats["entities"] >= 10 and stats["relations"] >= 12 and stats["failed_chunks"] == 0


def test_entity_linking_prefers_longest_match_and_handles_plurals(stack):
    assert stack.kg.link("Who does the team that owns the payment-gateway service report to?") == ["payment-gateway service"]
    assert stack.kg.link("who does Dana Okafor escalate to") == ["dana okafor"]


def test_two_hop_expansion_reaches_the_reporting_line(stack):
    facts = {t.sentence() for t in stack.kg.expand("Who does the team that owns the payment-gateway service report to?")}
    assert "payments team owns payment-gateway service." in facts
    assert "payments team reports to dana okafor." in facts


def test_graphrag_beats_hybrid_alone_on_multi_hop_retrieval(stack, qa_path):
    multi = [e for e in load_examples(qa_path) if e.type == "multi"]
    base = sum(recall_at_k([c.doc_id for c in stack.index.search(e.question, 2) and
                            stack.rag.retrieve(e.question)[:2]], e.gold_docs, 2) for e in multi)
    graph = sum(recall_at_k([c.doc_id for c in stack.graphrag.retrieve(e.question)], e.gold_docs, 4) for e in multi)
    assert graph > base


def test_graph_facts_inherit_the_access_control_of_their_source_chunk(stack):
    kg = KnowledgeGraph()
    kg.add(Triple("senior engineer", "manages", "bonus pool", "hr_compensation_bands#0"))
    from llmlab.kg import GraphRAGPipeline

    pipe = GraphRAGPipeline(stack.index, stack.rag.llm, kg, stack.prompts)
    assert pipe.graph_contexts("what does the senior engineer manage?", acl=["all"]) == []
    assert len(pipe.graph_contexts("what does the senior engineer manage?", acl=["hr"])) == 1
