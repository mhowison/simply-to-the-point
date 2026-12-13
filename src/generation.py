"""Model-agnostic API call infrastructure.

Backends: BedrockBackend, OMLXBackend.
Common interface: generate(messages, temperature, top_p, max_tokens) -> Response.
"""

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from config import TEMPERATURE, TOP_P, MAX_TOKENS, MAX_REGENERATIONS


@dataclass
class Response:
    text: str
    model_id: str
    finish_reason: str
    usage: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    is_valid: bool = True
    invalid_reason: str = ""


class Backend(ABC):
    @abstractmethod
    def generate(
        self,
        messages: list[dict] | str,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        max_tokens: int = MAX_TOKENS,
    ) -> Response:
        ...

    @property
    @abstractmethod
    def model_id(self) -> str:
        ...


class BedrockBackend(Backend):
    """Amazon Bedrock API backend."""

    def __init__(self, model_id: str):
        self._model_id = model_id
        self._client = None

    @property
    def model_id(self) -> str:
        return self._model_id

    def _get_client(self):
        if self._client is None:
            import boto3
            self._client = boto3.client("bedrock-runtime")
        return self._client

    def generate(
        self,
        messages: list[dict] | str,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        max_tokens: int = MAX_TOKENS,
    ) -> Response:
        client = self._get_client()
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        body = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }

        start = time.perf_counter()
        api_response = client.invoke_model(
            modelId=self._model_id,
            body=json.dumps(body),
            contentType="application/json",
        )
        latency = (time.perf_counter() - start) * 1000

        result = json.loads(api_response["body"].read())
        text = result.get("content", [{}])[0].get("text", "")
        finish_reason = result.get("stop_reason", "")
        usage = result.get("usage", {})

        resp = Response(
            text=text,
            model_id=self._model_id,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency,
        )
        _validate_response(resp, max_tokens)
        return resp


class OMLXBackend(Backend):
    """oMLX local inference server backend."""

    def __init__(self, endpoint: str, model_id: str):
        self._endpoint = endpoint.rstrip("/")
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def generate(
        self,
        messages: list[dict] | str,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        max_tokens: int = MAX_TOKENS,
    ) -> Response:
        import httpx

        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        body = {
            "model": self._model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }

        start = time.perf_counter()
        r = httpx.post(
            f"{self._endpoint}/v1/chat/completions",
            json=body,
            timeout=300.0,
        )
        latency = (time.perf_counter() - start) * 1000
        r.raise_for_status()
        result = r.json()

        choice = result.get("choices", [{}])[0]
        text = choice.get("message", {}).get("content", "")
        finish_reason = choice.get("finish_reason", "")
        usage = result.get("usage", {})

        resp = Response(
            text=text,
            model_id=self._model_id,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency,
        )
        _validate_response(resp, max_tokens)
        return resp


def _validate_response(resp: Response, max_tokens: int) -> None:
    """Check for empty, refusal, truncation, non-English."""
    text = resp.text.strip()

    if not text:
        resp.is_valid = False
        resp.invalid_reason = "empty"
        return

    # Refusal detection
    refusal_phrases = [
        "I cannot", "I can't", "I'm unable", "I am unable",
        "I'm not able", "I am not able", "I must decline",
        "I apologize, but I cannot",
    ]
    lower = text.lower()
    if any(lower.startswith(p.lower()) for p in refusal_phrases):
        if len(text) < 200:  # Short refusals only
            resp.is_valid = False
            resp.invalid_reason = "refusal"
            return

    # Truncation: check if finish reason indicates token limit
    if resp.finish_reason in ("length", "max_tokens"):
        resp.is_valid = False
        resp.invalid_reason = "truncated"
        return

    # Non-English: basic heuristic — check if most characters are ASCII
    ascii_count = sum(1 for c in text if ord(c) < 128)
    if len(text) > 50 and ascii_count / len(text) < 0.7:
        resp.is_valid = False
        resp.invalid_reason = "non_english"
        return


def generate_with_retry(
    backend: Backend,
    messages: list[dict] | str,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
    max_tokens: int = MAX_TOKENS,
    max_retries: int = MAX_REGENERATIONS,
) -> list[Response]:
    """Generate with up to max_retries regenerations for invalid outputs.

    Returns list of all attempts (including invalid ones for logging).
    """
    attempts = []
    for _ in range(1 + max_retries):
        resp = backend.generate(messages, temperature, top_p, max_tokens)
        attempts.append(resp)
        if resp.is_valid:
            break
    return attempts


class RequestLogger:
    """JSONL logger for every request/response."""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        item_id: str,
        domain: str,
        condition: str,
        model_id: str,
        sample_index: int,
        attempt_index: int,
        messages: list[dict] | str,
        response: Response,
    ) -> None:
        record = {
            "timestamp": time.time(),
            "item_id": item_id,
            "domain": domain,
            "condition": condition,
            "model_id": model_id,
            "sample_index": sample_index,
            "attempt_index": attempt_index,
            "messages": messages if isinstance(messages, list) else [{"role": "user", "content": messages}],
            "response_text": response.text,
            "finish_reason": response.finish_reason,
            "usage": response.usage,
            "latency_ms": response.latency_ms,
            "is_valid": response.is_valid,
            "invalid_reason": response.invalid_reason,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
