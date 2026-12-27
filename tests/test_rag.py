from llmlab.rag import Document, chunk_document, load_corpus
from llmlab.stack import DEFAULT_CORPUS


def test_chunks_never_cross_headings_and_have_unique_ids():
    docs = load_corpus(DEFAULT_CORPUS)
    ids = []
    for d in docs:
        for c in chunk_document(d):
            ids.append(c.id)
            assert c.heading, "every sample doc section has a heading"
    assert len(ids) == len(set(ids))


def test_chunking_respects_size_and_carries_overlap():
    text = "# T\n" + " ".join(f"Sentence number {i} is here." for i in range(30))
    chunks = chunk_document(Document("d", "Doc", text), max_chars=120, overlap_sentences=1)
    assert len(chunks) > 3
    assert all(len(c.text) <= 120 + 40 for c in chunks)
    first_last = chunks[0].text.split(". ")[-1].strip(". ")
    assert first_last in chunks[1].text          # overlap sentence repeated at the start of the next chunk


def test_acl_comes_from_front_matter():
    docs = {d.id: d for d in load_corpus(DEFAULT_CORPUS)}
    assert docs["hr_compensation_bands"].acl == ("hr",)
    assert docs["hr_leave_policy"].acl == ("all",)


def test_hybrid_search_finds_the_exact_command(stack):
    hits = stack.index.search("deployctl rollback payment-gateway", k=3, acl=["engineering"])
    assert hits[0].chunk.doc_id == "runbook_payments_outage"
    assert hits[0].ranks["bm25"] == 1


def test_access_control_is_enforced_inside_retrieval(stack):
    q = "senior engineer base salary band"
    public = {h.chunk.doc_id for h in stack.index.search(q, k=10, acl=["all"])}
    hr = stack.index.search(q, k=1, acl=["hr"])
    assert "hr_compensation_bands" not in public
    assert hr[0].chunk.doc_id == "hr_compensation_bands"


def test_answer_has_citations_that_resolve_to_chunks(stack):
    ans = stack.rag.answer("How many days of PTO do full-time employees accrue per year?")
    assert "20 days" in ans.text and not ans.refused
    assert ans.citations and all(c in stack.index.by_id for c in ans.citations)
    assert ans.prompt_ref.startswith("rag_answer@v1:")


def test_pipeline_refuses_when_documents_do_not_say(stack):
    ans = stack.rag.answer("What is the cafeteria menu on Fridays?")
    assert ans.refused and ans.citations == []


def test_pipeline_does_not_leak_restricted_documents_into_the_answer(stack):
    ans = stack.rag.answer("What is the base salary band for a Senior Engineer?", acl=["all"])
    assert ans.refused
    assert "150,000" not in ans.text
    allowed = stack.rag.answer("What is the base salary band for a Senior Engineer?", acl=["hr"])
    assert "150,000" in allowed.text
