from __future__ import annotations

import re


REGEX_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
REGEX_PHRASE_BOUNDARY_RE = re.compile(
    r"\s*(?:,|;|:|\band\b|\bor\b|\bbut\b|\bwhile\b|\bthough\b)\s*",
    re.IGNORECASE,
)


class PhraseSegmenter:
    def __init__(
        self,
        backend: str = "spacy",
        spacy_model: str = "en_core_web_sm",
        phrase_max_tokens: int = 6,
    ) -> None:
        self.backend = str(backend)
        self.spacy_model = str(spacy_model)
        self.phrase_max_tokens = max(2, int(phrase_max_tokens))
        self._nlp = None
        if self.backend == "spacy":
            self._nlp = self._load_spacy_pipeline(self.spacy_model)
        elif self.backend != "regex":
            raise ValueError(f"Unsupported phrase segmentation backend: {backend}")

    def _load_spacy_pipeline(self, model_name: str):
        try:
            import spacy
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "spaCy backend requested but 'spacy' is not installed. "
                "Install it or use '--segment-backend regex'."
            ) from exc

        try:
            return spacy.load(model_name)
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model '{model_name}' is not installed. "
                f"Run 'python -m spacy download {model_name}' or use '--segment-backend regex'."
            ) from exc

    def segment(self, query: str) -> list[str]:
        if self.backend == "spacy":
            return self._segment_with_spacy(query)
        return self._segment_with_regex(query)

    def _segment_with_regex(self, query: str) -> list[str]:
        stripped = str(query).strip()
        if not stripped:
            return []
        sentences = [part.strip() for part in REGEX_SENT_BOUNDARY_RE.split(stripped) if part.strip()]
        phrases: list[str] = []
        for sentence in sentences or [stripped]:
            pieces = [part.strip() for part in REGEX_PHRASE_BOUNDARY_RE.split(sentence) if part.strip()]
            for piece in pieces or [sentence]:
                phrases.extend(self._split_long_piece(piece))
        return phrases or [stripped]

    def _split_long_piece(self, text: str) -> list[str]:
        words = str(text).split()
        if len(words) <= self.phrase_max_tokens:
            return [str(text).strip()]
        chunks: list[str] = []
        start = 0
        while start < len(words):
            end = min(start + self.phrase_max_tokens, len(words))
            chunks.append(" ".join(words[start:end]).strip())
            start = end
        return [chunk for chunk in chunks if chunk]

    def _segment_with_spacy(self, query: str) -> list[str]:
        assert self._nlp is not None
        stripped = str(query).strip()
        if not stripped:
            return []
        doc = self._nlp(stripped)
        phrases: list[str] = []
        for sentence in doc.sents:
            phrases.extend(self._segment_sentence_with_spacy(sentence))
        return phrases or [stripped]

    def _segment_sentence_with_spacy(self, sentence) -> list[str]:
        tokens = [token for token in sentence if not token.is_space]
        if not tokens:
            return []

        noun_chunk_bounds: dict[int, int] = {}
        if sentence.doc.has_annotation("DEP"):
            try:
                for chunk in sentence.doc[sentence.start : sentence.end].noun_chunks:
                    chunk_tokens = [token for token in chunk if not token.is_space]
                    if not chunk_tokens:
                        continue
                    noun_chunk_bounds[chunk_tokens[0].i] = chunk_tokens[-1].i
            except Exception:
                noun_chunk_bounds = {}

        phrases: list[str] = []
        current_tokens: list[str] = []
        index = 0
        while index < len(tokens):
            token = tokens[index]
            absolute_index = token.i
            if absolute_index in noun_chunk_bounds:
                if current_tokens:
                    phrases.append(" ".join(current_tokens).strip())
                    current_tokens = []
                end_absolute = noun_chunk_bounds[absolute_index]
                chunk_tokens: list[str] = []
                while index < len(tokens) and tokens[index].i <= end_absolute:
                    chunk_tokens.append(tokens[index].text)
                    index += 1
                if chunk_tokens:
                    phrases.append(" ".join(chunk_tokens).strip())
                continue

            current_tokens.append(token.text)
            boundary_after = False
            if token.is_punct and token.text in {".", "!", "?", ";", ":"}:
                boundary_after = True
            elif token.pos_ in {"CCONJ", "SCONJ"}:
                boundary_after = True
            elif len(current_tokens) >= self.phrase_max_tokens:
                boundary_after = True

            if boundary_after:
                phrase = " ".join(current_tokens).strip()
                if phrase:
                    phrases.append(phrase)
                current_tokens = []
            index += 1

        if current_tokens:
            phrase = " ".join(current_tokens).strip()
            if phrase:
                phrases.append(phrase)

        cleaned = [phrase for phrase in phrases if phrase and phrase != ","]
        return cleaned or [sentence.text.strip()]


def build_segmenter(backend: str, spacy_model: str, phrase_max_tokens: int) -> PhraseSegmenter:
    if backend == "auto":
        try:
            return PhraseSegmenter(backend="spacy", spacy_model=spacy_model, phrase_max_tokens=phrase_max_tokens)
        except Exception:
            return PhraseSegmenter(backend="regex", spacy_model=spacy_model, phrase_max_tokens=phrase_max_tokens)
    return PhraseSegmenter(backend=backend, spacy_model=spacy_model, phrase_max_tokens=phrase_max_tokens)

