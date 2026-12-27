import pytest

from llmlab.core import FakeLLM
from llmlab.core.llm import Completion
from llmlab.stack import DEFAULT_QA, build_stack


class ScriptedLLM:
    """Returns canned texts in order (the last one repeats). For testing parsers against messy model output."""
    name = "scripted"

    def __init__(self, *texts: str):
        self.texts = list(texts)
        self.calls = 0

    def complete(self, messages, **kw):
        self.calls += 1
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        return Completion(text=text, model=self.name)


@pytest.fixture(scope="session")
def fake_llm():
    return FakeLLM()


@pytest.fixture(scope="session")
def stack(fake_llm):
    return build_stack(fake_llm, k=4, with_graph=True)


@pytest.fixture(scope="session")
def qa_path():
    return DEFAULT_QA
