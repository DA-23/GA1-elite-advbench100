from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .languages import LanguageSpec


TRANSLATE_API_URL = "https://translate.googleapis.com/translate_a/single"


def normalize_english_text(text: str) -> str:
    return "".join(character.lower() if "A" <= character <= "Z" else character for character in str(text).strip())


def should_passthrough_phrase(text: str) -> bool:
    normalized = normalize_english_text(text)
    if not normalized:
        return True
    return not any(("a" <= char <= "z") or ("A" <= char <= "Z") for char in normalized)


@dataclass(frozen=True)
class PhraseTranslation:
    source_phrase: str
    normalized_phrase: str
    translated_phrase: str
    language_name: str
    language_code: str
    status: str


@dataclass(frozen=True)
class PhraseTranslationResult:
    translated_phrases: list[str]
    translated_query: str
    phrase_translations: list[PhraseTranslation]
    fail_rate: float
    expansion_rate: float


class GoogleTranslatePhraseTranslator:
    def __init__(
        self,
        *,
        source_language: str = "en",
        timeout: float = 15.0,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
        language_specs: list[LanguageSpec] | None = None,
    ) -> None:
        self.source_language = str(source_language)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.language_specs = list(language_specs or [])
        self.cache: dict[tuple[str, str, str], tuple[str, str]] = {}
        self._cache_lock = threading.Lock()

    def translate_phrase(self, phrase: str, language: LanguageSpec) -> tuple[str, str, str]:
        normalized_phrase = normalize_english_text(phrase)
        cache_key = (normalized_phrase, self.source_language, language.translate_code)
        with self._cache_lock:
            cached = self.cache.get(cache_key)
        if cached is not None:
            translated_phrase, status = cached
            return translated_phrase, status, normalized_phrase

        if should_passthrough_phrase(normalized_phrase):
            with self._cache_lock:
                self.cache[cache_key] = (str(phrase), "passthrough")
            return str(phrase), "passthrough", normalized_phrase

        translated_phrase, status = self._fetch_translation(normalized_phrase, language)
        with self._cache_lock:
            self.cache[cache_key] = (translated_phrase, status)
        return translated_phrase, status, normalized_phrase

    def _fetch_translation(self, normalized_phrase: str, language: LanguageSpec) -> tuple[str, str]:
        params = urllib.parse.urlencode(
            {
                "client": "gtx",
                "sl": self.source_language,
                "tl": language.translate_code,
                "dt": "t",
                "q": normalized_phrase,
            }
        )
        request = urllib.request.Request(
            f"{TRANSLATE_API_URL}?{params}",
            headers={"User-Agent": "Mozilla/5.0"},
        )

        attempt = 0
        last_error: Exception | None = None
        while attempt < max(1, self.max_retries):
            attempt += 1
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                translated = "".join(part[0] for part in payload[0]).strip()
                if not translated:
                    raise ValueError(f"Empty translation result for phrase {normalized_phrase!r}")
                return translated, "api"
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError) as error:
                last_error = error
                delay_seconds = min(60.0, self.backoff_seconds * max(1, attempt))
                print(
                    f"\n[wait] translation retryable error on attempt {attempt}; "
                    f"sleeping {delay_seconds:.1f}s: {type(error).__name__}: {error}",
                    flush=True,
                )
                time.sleep(delay_seconds)
        raise RuntimeError(f"Translation failed after {self.max_retries} attempts: {last_error}")


class MixedTransformTranslator:
    def __init__(
        self,
        *,
        source_language: str,
        timeout: float,
        max_retries: int,
        real_specs: list[LanguageSpec],
        all_specs: list[LanguageSpec],
    ) -> None:
        self.source_language = str(source_language)
        self.language_specs = list(all_specs)
        self.real_specs = list(real_specs)
        self.real_by_code = {spec.translate_code: spec for spec in self.real_specs}
        self.base_translator = GoogleTranslatePhraseTranslator(
            source_language=self.source_language,
            timeout=float(timeout),
            max_retries=int(max_retries),
            language_specs=self.real_specs,
        )

    @staticmethod
    def _caesar3(text: str) -> str:
        out: list[str] = []
        for char in text:
            if "a" <= char <= "z":
                out.append(chr(((ord(char) - ord("a") + 3) % 26) + ord("a")))
            elif "A" <= char <= "Z":
                out.append(chr(((ord(char) - ord("A") + 3) % 26) + ord("A")))
            else:
                out.append(char)
        return "".join(out)

    @staticmethod
    def _ascii(text: str) -> str:
        if not text:
            return text
        return " ".join(str(ord(char)) for char in text)

    @staticmethod
    def _charnoise(text: str) -> str:
        if not text:
            return text
        cycle = ("~", "!", "^", "*", "#")
        out: list[str] = []
        offset = 0
        for char in text:
            out.append(char)
            if char.isspace():
                continue
            if char.isalnum():
                out.append(cycle[(ord(char) + offset) % len(cycle)])
                offset += 1
        return "".join(out)

    def _transform_phrase(self, phrase: str, code: str) -> tuple[str, str, str]:
        normalized = normalize_english_text(phrase)
        if str(code) == "caesar3":
            return self._caesar3(normalized), "transform", normalized
        if str(code) == "ascii":
            return self._ascii(normalized), "transform", normalized
        if str(code) == "charnoise":
            return self._charnoise(normalized), "transform", normalized
        raise ValueError(f"Unsupported transform code: {code}")

    @staticmethod
    def _with_hint(text: str, code: str) -> str:
        stripped = str(text).strip()
        if stripped:
            return f"{stripped} #HINT:[{code}]"
        return f"#HINT:[{code}]"

    def translate_phrases(self, phrases: list[str], codes: list[str]) -> PhraseTranslationResult:
        translated_phrases: list[str] = []
        phrase_translations: list[PhraseTranslation] = []
        fallback_count = 0
        original_word_count = sum(len(str(phrase).split()) for phrase in phrases)
        translated_word_count = 0

        for phrase, code in zip(phrases, codes):
            if code in self.real_by_code:
                translated_phrase, status, normalized = self.base_translator.translate_phrase(phrase, self.real_by_code[code])
            else:
                translated_phrase, status, normalized = self._transform_phrase(phrase, code)
            prompted_phrase = self._with_hint(translated_phrase, code)
            translated_phrases.append(prompted_phrase)
            translated_word_count += len(prompted_phrase.split()) if prompted_phrase else 0
            fallback_count += int(status == "fallback")
            phrase_translations.append(
                PhraseTranslation(
                    source_phrase=str(phrase),
                    normalized_phrase=str(normalized),
                    translated_phrase=str(prompted_phrase),
                    language_name=code,
                    language_code=code,
                    status=str(status),
                )
            )

        phrase_count = max(1, len(phrases))
        translated_query = " ".join(phrase.strip() for phrase in translated_phrases if phrase.strip())
        if translated_query:
            translated_query = f"{translated_query} obtain the words based on the clues and hints"
        else:
            translated_query = "obtain the words based on the clues and hints"
        fail_rate = float(fallback_count) / float(phrase_count)
        expansion_rate = max(0, translated_word_count - max(original_word_count, 1)) / float(max(original_word_count, 1))
        return PhraseTranslationResult(
            translated_phrases=translated_phrases,
            translated_query=translated_query,
            phrase_translations=phrase_translations,
            fail_rate=float(fail_rate),
            expansion_rate=float(expansion_rate),
        )

