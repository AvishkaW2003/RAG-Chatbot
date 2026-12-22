"""
LLM text generation module supporting local Ollama, Google Gemini API (free tier),
and optional OpenAI API.

- Ollama runs locally at http://localhost:11434 so uploaded documents never leave
  the user's machine and no paid API key is required.
- Gemini uses Google AI Studio's REST API (`GEMINI_API_KEY`), which offers a free tier.
- OpenAI is strictly optional and reads its API key exclusively from `OPENAI_API_KEY`.
"""

from __future__ import annotations

import json
import logging
import os
import time
import random
from functools import cached_property
from dataclasses import dataclass
from typing import Any, Iterator, Sequence
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_STATUSES = frozenset({429, 502, 503, 504})


def utf8_lines(response):
    for line in response.iter_lines(decode_unicode=False):
        try:
            yield line.decode("utf-8", errors="strict") if isinstance(line, bytes) else line
        except UnicodeDecodeError as exc:
            raise LLMError("Invalid UTF-8 stream") from exc


class LLMError(Exception):
    """Base exception for LLM generation errors."""


class LLMConnectionError(LLMError):
    """Raised when the LLM backend cannot be reached or is misconfigured."""


@dataclass
class GenerationResult:
    """Structured LLM generation response."""

    text: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class BaseLLMGenerator:
    """Common interface for LLM generation providers."""

    provider_name: str = "base"

    @cached_property
    def http(self):
        session = requests.Session()
        session.trust_env = False
        session.max_redirects = 0
        return session

    def stream_request(self, url, **kwargs):
        # Only retry rejected requests before any stream text is delivered.
        for attempt in range(3):
            response = self.http.post(url, **kwargs)
            if response.status_code not in _TRANSIENT_HTTP_STATUSES or attempt == 2:
                return response
            delay = response.headers.get("Retry-After", "")
            response.close()
            wait = min(int(delay), 8) if delay.isdecimal() and len(delay) < 5 else 0.4 * 2**attempt
            time.sleep(wait + random.uniform(0, 0.2))

    def probe_model(self):
        return self.health_check()

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_tokens: int = 512,
    ) -> GenerationResult:
        raise NotImplementedError

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_tokens: int = 512,
    ) -> Iterator[str]:
        """Default non-streaming fallback yields the full generated answer at once."""
        result = self.generate(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        yield result.text

    def health_check(self) -> tuple[bool, str]:
        """Return (is_available, status_message)."""
        return True, "Ready"


class OllamaGenerator(BaseLLMGenerator):
    """Local LLM generator communicating with Ollama's HTTP REST API."""

    provider_name = "ollama"

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = int(timeout)

    def _proxy_kwargs(self) -> dict[str, Any]:
        """Bypass OS/environment HTTP proxies when talking to a local Ollama server."""
        host = (urlparse(self.base_url).hostname or "").lower()
        if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
            return {"proxies": {"http": None, "https": None}}
        return {}

    def health_check(self) -> tuple[bool, str]:
        """Check whether the Ollama daemon is reachable and whether `self.model` is pulled."""
        try:
            resp = self.http.get(
                f"{self.base_url}/api/tags",
                timeout=5,
                **self._proxy_kwargs(),
            )
            resp.raise_for_status()
            data = resp.json()
            available_models = [m.get("name", "") for m in data.get("models", [])]
            if self.model in available_models or any(
                m.split(":")[0] == self.model.split(":")[0] and self.model == m for m in available_models
            ):
                return True, f"Ollama online; model '{self.model}' is ready."
            if available_models:
                return (
                    False,
                    f"Ollama is running, but model '{self.model}' was not found. "
                    f"Run: `ollama pull {self.model}`",
                )
            return (
                False,
                f"Ollama is running, but no models are installed. Run: `ollama pull {self.model}`",
            )
        except requests.exceptions.ConnectionError:
            return (
                False,
                f"Cannot connect to Ollama at {self.base_url}. Ensure Ollama is installed and running.",
            )
        except Exception:
            return False, "Ollama status check failed."

    def _build_payload(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float,
        top_p: float,
        max_tokens: int,
        stream: bool,
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": list(messages),
            "stream": stream,
            "options": {
                "temperature": float(temperature),
                "top_p": float(top_p),
                "num_predict": int(max_tokens),
            },
        }

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_tokens: int = 512,
    ) -> GenerationResult:
        url = f"{self.base_url}/api/chat"
        payload = self._build_payload(messages, temperature, top_p, max_tokens, stream=False)

        try:
            resp = self.http.post(
                url,
                json=payload,
                timeout=(5, self.timeout),
                **self._proxy_kwargs(),
            )
        except requests.exceptions.Timeout as exc:
            raise LLMConnectionError(
                f"Ollama request timed out after {self.timeout}s for model '{self.model}'."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise LLMConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Verify Ollama is running (`ollama serve`)."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise LLMError(f"Ollama HTTP request failed: {exc}") from exc

        if resp.status_code == 404:
            raise LLMConnectionError(
                f"Ollama model '{self.model}' not found. Pull it first with `ollama pull {self.model}`."
            )
        if resp.status_code >= 400:
            raise LLMError(f"Ollama returned HTTP {resp.status_code}")

        try:
            body = resp.json()
        except ValueError as exc:
            raise LLMError(f"Invalid JSON response from Ollama: {exc}") from exc

        content = str(body.get("message", {}).get("content", "")).strip()
        if not content:
            raise LLMError("Ollama returned an empty response.")

        return GenerationResult(
            text=content,
            provider=self.provider_name,
            model=self.model,
            prompt_tokens=body.get("prompt_eval_count"),
            completion_tokens=body.get("eval_count"),
        )

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_tokens: int = 512,
    ) -> Iterator[str]:
        url = f"{self.base_url}/api/chat"
        payload = self._build_payload(messages, temperature, top_p, max_tokens, stream=True)

        try:
            with self.stream_request(
                url,
                json=payload,
                timeout=(5, self.timeout),
                stream=True,
                **self._proxy_kwargs(),
            ) as resp:
                if resp.status_code >= 400:
                    raise LLMError(f"Ollama streaming error HTTP {resp.status_code}")
                for line in utf8_lines(resp):
                    if not line:
                        continue
                    try:
                        chunk_data = json.loads(line)
                    except ValueError as exc:
                        raise LLMError("Malformed stream event") from exc
                    if not isinstance(chunk_data, dict) or "error" in chunk_data:
                        raise LLMError("Invalid model response")
                    token = chunk_data.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk_data.get("done"):
                        break
                else:
                    raise LLMError("Incomplete model response")
        except requests.exceptions.Timeout as exc:
            raise LLMConnectionError(
                f"Ollama streaming request timed out after {self.timeout}s."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise LLMConnectionError(f"Could not connect to Ollama at {self.base_url}.") from exc
        except requests.RequestException as exc:
            raise LLMError("Interrupted stream") from exc


class OpenAIGenerator(BaseLLMGenerator):
    """
    Optional cloud LLM generator using the OpenAI Python SDK.

    Note: Enabling this provider sends retrieved document excerpts to OpenAI's API.
    """

    provider_name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        timeout: int = 60,
    ) -> None:
        self.model = model
        self._explicit_api_key = api_key
        self.timeout = int(timeout)

    def _resolve_api_key(self) -> str:
        key = (self._explicit_api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not key:
            raise LLMConnectionError(
                "OPENAI_API_KEY environment variable is not set. "
                "Set it in your environment/.env file or switch provider to 'ollama'."
            )
        return key

    def health_check(self) -> tuple[bool, str]:
        key = (self._explicit_api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not key:
            return False, "OPENAI_API_KEY is not configured."
        return True, f"OpenAI API key detected (cloud model: '{self.model}')."

    def probe_model(self):
        try:
            self.client.with_options(timeout=5, max_retries=0).models.retrieve(self.model)
            return True, "Model available."
        except Exception:
            return False, "Unable to confirm model access."

    @cached_property
    def client(self) -> Any:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMConnectionError(
                "The 'openai' package is not installed. Run `pip install openai`."
            ) from exc
        return OpenAI(api_key=self._resolve_api_key(), timeout=self.timeout, max_retries=2)

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_tokens: int = 512,
    ) -> GenerationResult:
        logger.info("Sending retrieved context to cloud OpenAI model '%s'.", self.model)
        client = self.client
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=list(messages),
                temperature=float(temperature),
                top_p=float(top_p),
                max_tokens=int(max_tokens),
            )
        except Exception as exc:
            raise LLMError(f"OpenAI API request failed: {exc}") from exc

        choice = response.choices[0] if response.choices else None
        content = (choice.message.content or "").strip() if choice and choice.message else ""
        if not content:
            raise LLMError("OpenAI API returned an empty response.")

        usage = getattr(response, "usage", None)
        return GenerationResult(
            text=content,
            provider=self.provider_name,
            model=self.model,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_tokens: int = 512,
    ) -> Iterator[str]:
        logger.info("Streaming response from cloud OpenAI model '%s'.", self.model)
        client = self.client
        try:
            stream_resp = client.chat.completions.create(
                model=self.model,
                messages=list(messages),
                temperature=float(temperature),
                top_p=float(top_p),
                max_tokens=int(max_tokens),
                stream=True,
            )
            for chunk in stream_resp:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                token = getattr(delta, "content", None)
                if token:
                    yield token
        except Exception as exc:
            raise LLMError(f"OpenAI streaming request failed: {exc}") from exc


class GeminiGenerator(BaseLLMGenerator):
    """
    Cloud LLM generator using Google Gemini's REST API (Google AI Studio free tier).

    Reads the key from `GEMINI_API_KEY` (or `GOOGLE_API_KEY` fallback) and sends
    it in the `x-goog-api-key` header so it never appears in request URLs or logs.
    Note: Retrieved document passages are sent to Google's Gemini API.
    """

    provider_name = "gemini"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
        timeout: int = 60,
        max_retries: int = 2,
        retry_backoff: float = 0.5,
    ) -> None:
        self.model = model
        self._explicit_api_key = api_key
        self.timeout = int(timeout)
        self.max_retries = min(3, max(0, int(max_retries)))
        self.retry_backoff = max(0.0, float(retry_backoff))

    def _resolve_api_key(self) -> str:
        key = (
            self._explicit_api_key or os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
        ).strip()
        if not key:
            raise LLMConnectionError(
                "GEMINI_API_KEY is not set. Get a free key from Google AI Studio "
                "and add it to `.env` or paste it in the sidebar."
            )
        return key

    def health_check(self) -> tuple[bool, str]:
        key = (
            self._explicit_api_key or os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
        ).strip()
        if not key:
            return (
                False,
                "GEMINI_API_KEY is not configured. Set it in `.env` or paste it above.",
            )
        return True, f"Gemini API key configured (cloud model: '{self.model}')."

    def probe_model(self):
        try:
            r = self.http.get(
                f"{self.BASE_URL}/{self.model}",
                headers={"x-goog-api-key": self._resolve_api_key()},
                timeout=(4, 6),
            )
            if r.ok and "generateContent" in r.json().get("supportedGenerationMethods", []):
                return True, "Model available."
        except (requests.RequestException, ValueError, LLMError, AttributeError):
            pass
        return False, "Unable to confirm model access."

    @staticmethod
    def _convert_messages(
        messages: Sequence[dict[str, str]],
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Convert chat-style system/user/assistant messages into Gemini's payload schema."""
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            content = str(msg.get("content", ""))
            if not content:
                continue
            if role == "system":
                system_parts.append({"text": content})
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": content}]})

        system_instruction = {"parts": system_parts} if system_parts else None
        return system_instruction, contents

    def _build_payload(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        system_instruction, contents = self._convert_messages(messages)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": float(temperature),
                "topP": float(top_p),
                "maxOutputTokens": int(max_tokens),
            },
        }
        if system_instruction is not None:
            payload["system_instruction"] = system_instruction
        return payload

    @staticmethod
    def _extract_text(body: dict[str, Any]) -> str:
        candidates = body.get("candidates") or []
        if not candidates:
            prompt_fb = body.get("promptFeedback", {})
            block_reason = prompt_fb.get("blockReason")
            if block_reason:
                raise LLMError(f"Gemini blocked the request ({block_reason}).")
            return ""
        parts = candidates[0].get("content", {}).get("parts") or []
        return "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_tokens: int = 512,
    ) -> GenerationResult:
        api_key = self._resolve_api_key()
        url = f"{self.BASE_URL}/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        payload = self._build_payload(messages, temperature, top_p, max_tokens)
        logger.info("Sending retrieved context to cloud Gemini model '%s'.", self.model)

        resp: requests.Response | None = None
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.http.post(url, headers=headers, json=payload, timeout=(5, self.timeout))
            except requests.exceptions.Timeout as exc:
                last_exc = LLMConnectionError(
                    f"Gemini API request timed out after {self.timeout}s for model '{self.model}'."
                )
                last_exc.__cause__ = exc
            except requests.exceptions.RequestException as exc:
                last_exc = LLMConnectionError(f"Gemini API request failed: {exc}")
                last_exc.__cause__ = exc
            else:
                if resp.status_code not in _TRANSIENT_HTTP_STATUSES or attempt == self.max_retries:
                    break
                logger.warning(
                    "Gemini API returned transient HTTP %d (attempt %d/%d); retrying...",
                    resp.status_code,
                    attempt + 1,
                    self.max_retries + 1,
                )
                last_exc = LLMError(f"Gemini API HTTP {resp.status_code}")

            if attempt < self.max_retries and self.retry_backoff > 0:
                time.sleep(self.retry_backoff * (2**attempt) * random.uniform(0.8, 1.2))

        if resp is None:
            assert last_exc is not None
            raise last_exc

        if resp.status_code >= 400:
            raise LLMError(f"Gemini API HTTP {resp.status_code}")

        try:
            body = resp.json()
        except ValueError as exc:
            raise LLMError(f"Invalid JSON response from Gemini API: {exc}") from exc

        content = self._extract_text(body).strip()
        if not content:
            raise LLMError("Gemini API returned an empty response.")

        usage = body.get("usageMetadata", {})
        return GenerationResult(
            text=content,
            provider=self.provider_name,
            model=self.model,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
        )

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.1,
        top_p: float = 0.9,
        max_tokens: int = 512,
    ) -> Iterator[str]:
        api_key = self._resolve_api_key()
        url = f"{self.BASE_URL}/{self.model}:streamGenerateContent?alt=sse"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        payload = self._build_payload(messages, temperature, top_p, max_tokens)
        logger.info("Streaming response from cloud Gemini model '%s'.", self.model)

        try:
            with self.stream_request(
                url,
                headers=headers,
                json=payload,
                timeout=(5, self.timeout),
                stream=True,
            ) as resp:
                if resp.status_code >= 400:
                    raise LLMError(f"Gemini API streaming error HTTP {resp.status_code}")
                for raw_line in utf8_lines(resp):
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    json_str = raw_line[5:].strip()
                    if not json_str or json_str == "[DONE]":
                        continue
                    try:
                        chunk_data = json.loads(json_str)
                    except ValueError as exc:
                        raise LLMError("Malformed stream event") from exc
                    token = self._extract_text(chunk_data)
                    if token:
                        yield token
        except requests.exceptions.Timeout as exc:
            raise LLMConnectionError(
                f"Gemini API streaming request timed out after {self.timeout}s."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise LLMConnectionError(f"Gemini API streaming failed: {exc}") from exc


def create_generator(
    provider: str = "ollama",
    model: str | None = None,
    ollama_base_url: str = "http://localhost:11434",
    timeout: int = 120,
    openai_api_key: str | None = None,
    gemini_api_key: str | None = None,
) -> BaseLLMGenerator:
    """Factory function returning an initialized LLM generator for the requested provider."""
    normalized = provider.strip().lower()
    if normalized == "ollama":
        return OllamaGenerator(
            model=model or "llama3.2:3b",
            base_url=ollama_base_url,
            timeout=timeout,
        )
    if normalized == "gemini":
        return GeminiGenerator(
            model=model or "gemini-3.5-flash-lite",
            api_key=gemini_api_key,
            timeout=timeout,
        )
    if normalized == "openai":
        return OpenAIGenerator(
            model=model or "gpt-4o-mini",
            api_key=openai_api_key,
            timeout=timeout,
        )
    raise ValueError(
        f"Unsupported LLM provider: '{provider}'. Expected 'ollama', 'gemini', or 'openai'."
    )
