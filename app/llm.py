from __future__ import annotations

import time
from abc import ABC, abstractmethod

import requests
from cachetools import TTLCache

from app.config import settings


class LLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class LocalLLMClient(LLMClient):
    def generate(self, prompt: str) -> str:
        trimmed = " ".join(prompt.split())
        return f"[local-fallback] {trimmed[:900]}"


class OpenAIClient(LLMClient):
    def generate(self, prompt: str) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": settings.openai_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        response = requests.post(url, json=payload, headers=headers, timeout=settings.llm_timeout_seconds)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


class GeminiClient(LLMClient):
    def generate(self, prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
            f"?key={settings.gemini_api_key}"
        )
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        response = requests.post(url, json=payload, timeout=settings.llm_timeout_seconds)
        response.raise_for_status()
        return response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


class ResilientLLM:
    def __init__(self) -> None:
        self.cache = TTLCache(maxsize=512, ttl=settings.cache_ttl_seconds)
        self.client = self._select_client()

    def _select_client(self) -> LLMClient:
        provider = settings.llm_provider.lower()
        if provider == "openai" and settings.openai_api_key:
            return OpenAIClient()
        if provider == "gemini" and settings.gemini_api_key:
            return GeminiClient()
        return LocalLLMClient()

    def generate(self, prompt: str) -> str:
        if prompt in self.cache:
            return self.cache[prompt]

        last_error: Exception | None = None
        for attempt in range(settings.llm_max_retries + 1):
            try:
                output = self.client.generate(prompt)
                self.cache[prompt] = output
                return output
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                time.sleep(0.4 * (attempt + 1))

        fallback = LocalLLMClient().generate(prompt)
        if last_error:
            fallback += f"\n[fallback_reason] {type(last_error).__name__}: {last_error}"
        return fallback
