import pytest
from conftest import TEXT, FakeTagger, span
from llama_index.core import Document
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode

from llama_index_redefiner import ReDefiNEREntityExtractor, ReDefiNERPIIMasker, ReDefiNERPIINodePostprocessor, base

RULEBOOK = "[TYPE] PERSON\n[DESCRIPTION] A person's name.\n"


def test_postprocessor_masks_and_keeps_the_mapping_out_of_llm_and_embed_views(fake):
    node = TextNode(text=TEXT, metadata={"source": "t1"})
    out = ReDefiNERPIINodePostprocessor().postprocess_nodes([NodeWithScore(node=node, score=0.7)])
    new = out[0].node
    assert new.get_content() == "Call [PERSON_5] on [PHONE_19]."
    assert new.metadata["__pii_node_info__"] == {"[PERSON_5]": "Meera Nair", "[PHONE_19]": "020 7946 0155"}
    assert out[0].score == 0.7 and node.get_content() == TEXT   # the input node is not changed
    for mode in (MetadataMode.LLM, MetadataMode.EMBED):
        assert "Meera Nair" not in new.get_content(metadata_mode=mode)


def test_postprocessor_sends_all_nodes_in_one_model_call(fake):
    nodes = [NodeWithScore(node=TextNode(text=TEXT)), NodeWithScore(node=TextNode(text="Nothing here."))]
    out = ReDefiNERPIINodePostprocessor().postprocess_nodes(nodes)
    assert len(fake.calls) == 1 and fake.calls[0]["texts"] == [TEXT, "Nothing here."]
    assert out[1].node.get_content() == "Nothing here."


def test_settings_reach_the_model(fake):
    ReDefiNERPIINodePostprocessor(rulebook=RULEBOOK, threshold=0.4, none_bias=4.0).mask_pii(TEXT)
    assert fake.calls[0] == {"texts": [TEXT], "rulebook": RULEBOOK, "threshold": 0.4, "none_bias": 4.0}


def test_min_confidence(fake):
    text, mapping = ReDefiNERPIINodePostprocessor(min_confidence=0.5).mask_pii(TEXT)
    assert text == "Call [PERSON_5] on 020 7946 0155." and list(mapping) == ["[PERSON_5]"]


def test_masker_in_an_ingestion_pipeline_keeps_nothing_of_the_original(fake):
    nodes = IngestionPipeline(transformations=[ReDefiNERPIIMasker()]).run(documents=[Document(text=TEXT)])
    assert nodes[0].get_content() == "Call [PERSON] on [PHONE]."
    assert "Meera Nair" not in str(nodes[0].metadata)


def test_extractor_in_an_ingestion_pipeline(monkeypatch):
    text = "Ada met Ada and Charles at Acme."
    tagger = FakeTagger({text: [{"start": 0, "end": 3, "text": "Ada", "label": "PERSON", "confidence": 0.9},
                                {"start": 8, "end": 11, "text": "Ada", "label": "PERSON", "confidence": 0.9},
                                {"start": 16, "end": 23, "text": "Charles", "label": "PERSON", "confidence": 0.9},
                                {"start": 27, "end": 31, "text": "Acme", "label": "ORG", "confidence": 0.9}]})
    monkeypatch.setattr(base, "shared_tagger", lambda *a, **k: tagger)
    doc = Document(text=text)
    plain = IngestionPipeline(transformations=[ReDefiNEREntityExtractor(rulebook=RULEBOOK)]).run(documents=[doc])
    assert plain[0].metadata == {"entities": ["Ada", "Charles", "Acme"]}
    labelled = IngestionPipeline(transformations=[
        ReDefiNEREntityExtractor(rulebook=RULEBOOK, label_entities=True, entity_map={"PERSON": "persons"})])
    assert labelled.run(documents=[Document(text=text)])[0].metadata == {"persons": ["Ada", "Charles"], "ORG": ["Acme"]}


def test_a_model_without_a_default_rulebook_needs_one(monkeypatch):
    tagger = FakeTagger({}, default_rulebook=None)
    monkeypatch.setattr(base, "shared_tagger", lambda *a, **k: tagger)
    with pytest.raises(ValueError, match="no default rulebook"):
        ReDefiNERPIIMasker(model="jungroo-ai/redefiner-0.8b")([TextNode(text=TEXT)])


def test_rulebook_from_a_file(fake, tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text(RULEBOOK, encoding="utf-8")
    ReDefiNERPIINodePostprocessor(rulebook=str(path)).mask_pii(TEXT)
    assert fake.calls[0]["rulebook"] == RULEBOOK


def test_a_missing_rulebook_file_is_an_error(fake, tmp_path):
    with pytest.raises(ValueError, match="neither rulebook text"):
        ReDefiNERPIINodePostprocessor(rulebook=str(tmp_path / "missing.txt")).mask_pii(TEXT)


def test_overlapping_spans_keep_the_first(monkeypatch):
    tagger = FakeTagger({TEXT: [span(TEXT, "Meera Nair", "PERSON", 0.9), span(TEXT, "Nair", "SURNAME", 0.8)]})
    monkeypatch.setattr(base, "shared_tagger", lambda *a, **k: tagger)
    assert ReDefiNERPIIMasker()([TextNode(text=TEXT)])[0].get_content() == "Call [PERSON] on 020 7946 0155."


def test_components_serialise(fake):
    data = ReDefiNERPIINodePostprocessor(rulebook=RULEBOOK, none_bias=3.0).to_dict()
    assert data["rulebook"] == RULEBOOK and data["none_bias"] == 3.0
    assert data["class_name"] == "ReDefiNERPIINodePostprocessor"


def test_no_nodes_no_model_call(fake):
    assert ReDefiNERPIINodePostprocessor().postprocess_nodes([]) == []
    assert fake.calls == []
