"""LlamaIndex components that mask or extract what a plain-English rulebook defines, using ReDefiNER."""

from __future__ import annotations

import asyncio
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.extractors.interface import BaseExtractor
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import BaseNode, MetadataMode, NodeWithScore, QueryBundle, TransformComponent

PII_MODEL = "jungroo-ai/redefiner-pii"
BASE_MODEL = "jungroo-ai/redefiner-0.8b"

_TAGGERS: dict = {}
_LOCK = threading.Lock()


def shared_tagger(model: str, device: str | None = None, max_span_tokens: int | None = None,
                  revision: str | None = None):
    """One loaded model per (model, device, span limit, revision) in a process, shared by every component."""
    key = (str(model), device, max_span_tokens, revision)
    with _LOCK:
        if key not in _TAGGERS:
            from redefiner import Tagger
            _TAGGERS[key] = Tagger.from_pretrained(model, device=device, revision=revision,
                                                   max_span_tokens=max_span_tokens)
        return _TAGGERS[key]


def _read_rulebook(rulebook: str | None) -> str | None:
    if rulebook is None or "\n" in rulebook or "[TYPE]" in rulebook:
        return rulebook
    path = Path(rulebook).expanduser()
    if path.is_file():
        return path.read_text(encoding="utf-8")
    raise ValueError(f"rulebook {rulebook!r} is neither rulebook text (it has no [TYPE] section) nor an existing file")


class _ReDefiNERSettings:
    """The model call shared by the three components (a mixin; each component declares the fields)."""

    def _spans(self, texts: list[str]) -> list[list[dict]]:
        if not texts:
            return []
        if self._rulebook_text is None and self.rulebook is not None:
            self._rulebook_text = _read_rulebook(self.rulebook)
        tagger = shared_tagger(self.model, self.device, self.max_span_tokens, self.revision)
        if self._rulebook_text is None and getattr(tagger, "default_rulebook", None) is None:
            raise ValueError(f"{self.model} has no default rulebook: pass a rulebook, or use a model page that has "
                             f"one, such as {PII_MODEL!r}")
        found = tagger.extract(texts, self._rulebook_text, threshold=self.threshold, none_bias=self.none_bias,
                               batch_size=self.batch_size)
        return [sorted((s for s in spans if s["confidence"] >= self.min_confidence), key=lambda s: s["start"])
                for spans in found]


def _settings(default_model: str) -> dict[str, Any]:
    return {
        "model": Field(default=default_model, description="Hugging Face repo or local folder of the ReDefiNER model."),
        "rulebook": Field(default=None, description="Rulebook text or a path to a rulebook file. None uses the "
                                                    "model's default rulebook (jungroo-ai/redefiner-pii has one)."),
        "min_confidence": Field(default=0.0, ge=0.0, le=1.0, description="Ignore spans below this confidence."),
        "threshold": Field(default=None, description="ReDefiNER span threshold (model default 0.5)."),
        "none_bias": Field(default=None, description="ReDefiNER none_bias: higher finds more borderline spans."),
        "max_span_tokens": Field(default=None, description="Longest span in model tokens (model default)."),
        "device": Field(default=None, description="'cpu', 'cuda' or 'cuda:N'; default: a GPU when available."),
        "revision": Field(default=None, description="Hugging Face revision of the model."),
        "batch_size": Field(default=16, ge=1, description="Texts per model forward pass."),
    }


def _replace(text: str, spans: list[dict], tag) -> str:
    out, pos = [], 0
    for s in spans:
        if s["start"] < pos:   # overlapping spans: the earlier one wins
            continue
        out.append(text[pos:s["start"]])
        out.append(tag(s))
        pos = s["end"]
    out.append(text[pos:])
    return "".join(out)




_PII = _settings(PII_MODEL)


class ReDefiNERPIINodePostprocessor(_ReDefiNERSettings, BaseNodePostprocessor):
    """Masks personal data in retrieved nodes before they reach the LLM, like LlamaIndex's `NERPIINodePostprocessor`.

    Each span becomes `[TYPE_start]`, and the mapping from tags to the original text is kept in
    `node.metadata["__pii_node_info__"]`, excluded from what the LLM and the embedding model see, so an answer can be
    mapped back. By default it uses the PII rulebook of `jungroo-ai/redefiner-pii`; pass `rulebook` to mask by your
    own policy. The model can miss personal data: check it on your own documents, and don't rely on it alone.
    """

    model: str = _PII["model"]
    rulebook: str | None = _PII["rulebook"]
    min_confidence: float = _PII["min_confidence"]
    threshold: float | None = _PII["threshold"]
    none_bias: float | None = _PII["none_bias"]
    max_span_tokens: int | None = _PII["max_span_tokens"]
    device: str | None = _PII["device"]
    revision: str | None = _PII["revision"]
    batch_size: int = _PII["batch_size"]
    pii_node_info_key: str = Field(default="__pii_node_info__",
                                   description="Metadata key for the mapping from tags to the original text.")
    _rulebook_text: str | None = PrivateAttr(default=None)

    @classmethod
    def class_name(cls) -> str:
        return "ReDefiNERPIINodePostprocessor"

    def mask_pii(self, text: str) -> tuple[str, dict[str, str]]:
        """The text with each span replaced by `[TYPE_start]`, and the mapping from tags to the original text."""
        return self._mask(text, self._spans([text])[0])

    @staticmethod
    def _mask(text: str, spans: list[dict]) -> tuple[str, dict[str, str]]:
        mapping: dict[str, str] = {}

        def tag(s: dict) -> str:
            t = f"[{s['label']}_{s['start']}]"
            mapping[t] = s["text"]
            return t

        return _replace(text, spans, tag), mapping

    def _postprocess_nodes(self, nodes: list[NodeWithScore],
                           query_bundle: QueryBundle | None = None) -> list[NodeWithScore]:
        texts = [n.node.get_content(metadata_mode=MetadataMode.NONE) for n in nodes]
        out = []
        for n, text, spans in zip(nodes, texts, self._spans(texts)):
            new_text, mapping = self._mask(text, spans)
            node = deepcopy(n.node)
            for keys in (node.excluded_embed_metadata_keys, node.excluded_llm_metadata_keys):
                if self.pii_node_info_key not in keys:
                    keys.append(self.pii_node_info_key)
            node.metadata[self.pii_node_info_key] = mapping
            node.set_content(new_text)
            out.append(NodeWithScore(node=node, score=n.score))
        return out


_MASK = _settings(PII_MODEL)


class ReDefiNERPIIMasker(_ReDefiNERSettings, TransformComponent):
    """An ingestion step that masks personal data in node text, so it never reaches the embedding model or the store.

    Each span becomes `[TYPE]`. Unlike the postprocessor, nothing of the original text is kept: the masked values are
    not written to the metadata.
    """

    model: str = _MASK["model"]
    rulebook: str | None = _MASK["rulebook"]
    min_confidence: float = _MASK["min_confidence"]
    threshold: float | None = _MASK["threshold"]
    none_bias: float | None = _MASK["none_bias"]
    max_span_tokens: int | None = _MASK["max_span_tokens"]
    device: str | None = _MASK["device"]
    revision: str | None = _MASK["revision"]
    batch_size: int = _MASK["batch_size"]
    _rulebook_text: str | None = PrivateAttr(default=None)

    @classmethod
    def class_name(cls) -> str:
        return "ReDefiNERPIIMasker"

    def __call__(self, nodes: list[BaseNode], **kwargs: Any) -> list[BaseNode]:
        texts = [node.get_content(metadata_mode=MetadataMode.NONE) for node in nodes]
        for node, text, spans in zip(nodes, texts, self._spans(texts)):
            if spans:
                node.set_content(_replace(text, spans, lambda s: f"[{s['label']}]"))
        return list(nodes)


_BASE = _settings(BASE_MODEL)


class ReDefiNEREntityExtractor(_ReDefiNERSettings, BaseExtractor):
    """Adds the entities a rulebook defines to node metadata, like LlamaIndex's `EntityExtractor`.

    By default every distinct entity text goes to `metadata["entities"]`. With `label_entities=True` each type gets its
    own key instead (renamed through `entity_map` if given).
    """

    model: str = _BASE["model"]
    rulebook: str | None = _BASE["rulebook"]
    min_confidence: float = _BASE["min_confidence"]
    threshold: float | None = _BASE["threshold"]
    none_bias: float | None = _BASE["none_bias"]
    max_span_tokens: int | None = _BASE["max_span_tokens"]
    device: str | None = _BASE["device"]
    revision: str | None = _BASE["revision"]
    batch_size: int = _BASE["batch_size"]
    label_entities: bool = Field(default=False, description="One metadata key per entity type.")
    entity_map: dict[str, str] = Field(default_factory=dict, description="Rename entity types to metadata keys.")
    _rulebook_text: str | None = PrivateAttr(default=None)

    @classmethod
    def class_name(cls) -> str:
        return "ReDefiNEREntityExtractor"

    async def aextract(self, nodes: list[BaseNode]) -> list[dict]:
        texts = [node.get_content(metadata_mode=self.metadata_mode) for node in nodes]
        all_spans = await asyncio.to_thread(self._spans, texts)
        metadata_list = []
        for spans in all_spans:
            metadata: dict[str, list[str]] = {}
            for s in spans:
                key = self.entity_map.get(s["label"], s["label"]) if self.label_entities else "entities"
                values = metadata.setdefault(key, [])
                if s["text"] not in values:
                    values.append(s["text"])
            metadata_list.append(metadata)
        return metadata_list
