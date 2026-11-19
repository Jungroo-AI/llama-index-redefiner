import pytest

from llama_index_redefiner import base

TEXT = "Call Meera Nair on 020 7946 0155."


class FakeTagger:
    """Stands in for redefiner.Tagger: fixed spans per text; records each extract() call."""

    def __init__(self, spans_by_text, default_rulebook="[TYPE] PERSON"):
        self.spans_by_text = spans_by_text
        self.default_rulebook = default_rulebook
        self.calls = []

    def extract(self, texts, rulebook=None, threshold=None, none_bias=None, batch_size=16):
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        self.calls.append({"texts": batch, "rulebook": rulebook, "threshold": threshold, "none_bias": none_bias})
        found = [list(self.spans_by_text.get(t, [])) for t in batch]
        return found[0] if single else found


def span(text, sub, label, confidence):
    start = text.index(sub)
    return {"start": start, "end": start + len(sub), "text": sub, "label": label, "confidence": confidence}


@pytest.fixture
def fake(monkeypatch):
    tagger = FakeTagger({TEXT: [span(TEXT, "Meera Nair", "PERSON", 0.99), span(TEXT, "020 7946 0155", "PHONE", 0.3)]})
    monkeypatch.setattr(base, "shared_tagger", lambda *a, **k: tagger)
    return tagger
