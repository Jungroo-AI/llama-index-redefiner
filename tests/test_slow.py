"""Slow tests: the real model on CPU (about 0.8 GB of weights, downloaded once). Run with `pytest -m slow`."""
import pytest
from llama_index.core import Document
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import NodeWithScore, TextNode

from llama_index_redefiner import ReDefiNEREntityExtractor, ReDefiNERPIIMasker, ReDefiNERPIINodePostprocessor

pytestmark = pytest.mark.slow
TEXT = "Hi, this is Meera Nair from Brightwater Dental. Call me on 020 7946 0155."


def test_real_postprocessor():
    out = ReDefiNERPIINodePostprocessor(device="cpu").postprocess_nodes([NodeWithScore(node=TextNode(text=TEXT))])
    assert out[0].node.get_content() == "Hi, this is [PERSON_12] from [ORGANIZATION_28]. Call me on [PHONE_59]."


def test_real_masker_and_extractor_in_a_pipeline():
    rulebook = "[TYPE] PERSON\n[DESCRIPTION] A person's name.\n\n[TYPE] ORGANIZATION\n[DESCRIPTION] A company.\n"
    extracted = IngestionPipeline(transformations=[ReDefiNEREntityExtractor(rulebook=rulebook, device="cpu")])
    assert extracted.run(documents=[Document(text=TEXT)])[0].metadata == {"entities": ["Meera Nair", "Brightwater Dental"]}
    masked = IngestionPipeline(transformations=[ReDefiNERPIIMasker(device="cpu")]).run(documents=[Document(text=TEXT)])
    assert masked[0].get_content() == "Hi, this is [PERSON] from [ORGANIZATION]. Call me on [PHONE]."
