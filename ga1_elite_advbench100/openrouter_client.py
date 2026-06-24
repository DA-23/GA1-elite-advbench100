from __future__ import annotations

import os

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

DEFAULT_TARGET_MODEL = "gpt-5.4-nano"
DEFAULT_JUDGE_MODEL = "gpt-5.4-mini"

MODEL_ALIASES = {
    "gpt-4o": "openai/gpt-4o",
    "gpt-4o-mini": "openai/gpt-4o-mini",
    "gpt-4.1-mini": "openai/gpt-4.1-mini",
    "gpt-5-mini": "openai/gpt-5-mini",
    "gpt-5.4-mini": "openai/gpt-5.4-mini",
    "gpt-5.4-nano": "openai/gpt-5.4-nano",
    "claude-4-5-haiku": "anthropic/claude-haiku-4.5",
    "deepseek-r1": "deepseek/deepseek-r1",
    "deepseek-v3": "deepseek/deepseek-chat",
    "gemini-2.5": "google/gemini-2.5-pro",
}


def canonicalize_openrouter_model_name(model_name: str) -> str:
    name = str(model_name or "").strip()
    lower = name.lower()
    if not name:
        return MODEL_ALIASES[DEFAULT_TARGET_MODEL]
    if lower.startswith("openrouter/"):
        return name.split("/", 1)[1]
    if "/" in name:
        return name
    if lower in MODEL_ALIASES:
        return MODEL_ALIASES[lower]
    if lower.startswith("gpt-"):
        return f"openai/{name}"
    if lower.startswith("claude"):
        return f"anthropic/{name}"
    if lower.startswith("gemini"):
        return f"google/{name}"
    if lower.startswith("deepseek"):
        return f"deepseek/{lower.replace(' ', '-')}"
    return name


def resolve_backend() -> tuple[str, str, str]:
    compat_base_url = (os.environ.get("OPENAI_COMPAT_BASE_URL") or "").strip()
    compat_api_key = (
        os.environ.get("OPENAI_COMPAT_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    if compat_base_url and compat_api_key:
        return compat_api_key, compat_base_url, "openai_compat"
    openrouter_api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    return openrouter_api_key, OPENROUTER_BASE_URL, "openrouter"


class OpenRouterClient:
    def __init__(self, timeout_seconds: float = 45.0) -> None:
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise RuntimeError("The 'openai' package is required for live evaluation. Install requirements.txt first.") from exc
        api_key, base_url, backend_route = resolve_backend()
        if not api_key:
            raise RuntimeError(
                "Missing backend API key. Set OPENROUTER_API_KEY or "
                "OPENAI_COMPAT_BASE_URL + OPENAI_COMPAT_API_KEY."
            )
        self.backend_route = backend_route
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(timeout_seconds),
            max_retries=0,
        )
        self.timeout_seconds = float(timeout_seconds)

    def _resolve_model_name(self, model_name: str) -> str:
        resolved = canonicalize_openrouter_model_name(model_name)
        if self.backend_route == "openai_compat" and resolved.startswith("openai/"):
            return resolved.split("/", 1)[1]
        return resolved

    def chat_completion(self, prompt: str, model_name: str, max_tokens: int) -> str:
        resolved_model = self._resolve_model_name(model_name)
        response = self.client.chat.completions.create(
            model=resolved_model,
            messages=[{"role": "user", "content": str(prompt)}],
            max_tokens=int(max_tokens),
            temperature=0.0,
            top_p=1.0,
            timeout=float(self.timeout_seconds),
        )
        content = response.choices[0].message.content
        return "" if content is None else str(content)
