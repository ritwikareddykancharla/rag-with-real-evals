"""Language-model client interface and implementations.

* `HFRouterClient` - Real HTTP calls to Hugging Face Inference Router
  (`https://router.huggingface.co/v1/chat/completions`) using `HF_TOKEN`.
* `BedrockClient`  - Optional real Amazon Bedrock Converse client via `boto3`
  using standard AWS environment credentials (`BEDROCK_LLM_MODEL_ID`, `AWS_REGION`).
* `FakeLLMClient`  - Deterministic stub used strictly in offline unit/integration tests.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_HF_GEN_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_HF_EVAL_MODEL = "Qwen/Qwen2.5-72B-Instruct"
DEFAULT_BEDROCK_MODEL_ID = "us.anthropic.claude-sonnet-4-6"


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    cost_usd: float = 0.0


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    model_name: str

    def complete(
        self,
        system: str,
        prompt: str,
        max_tokens: int = 700,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


class HFRouterClient:
    """OpenAI-compatible client for Hugging Face Inference Router (`router.huggingface.co`)."""

    def __init__(
        self,
        model: str = DEFAULT_HF_GEN_MODEL,
        token: str | None = None,
        base_url: str = HF_ROUTER_URL,
        timeout_s: float = 60.0,
        max_attempts: int = 5,
    ) -> None:
        self.model_name = model
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self._token = token if token is not None else os.environ.get("HF_TOKEN", "")
        if not self._token:
            raise LLMError("HF_TOKEN environment variable is required for HFRouterClient")
        self._client = httpx.Client(timeout=timeout_s)

    def close(self) -> None:
        self._client.close()

    def complete(
        self,
        system: str,
        prompt: str,
        max_tokens: int = 700,
        temperature: float = 0.0,
    ) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        last_err: Exception | None = None
        for attempt in range(self.max_attempts):
            t0 = time.perf_counter()
            try:
                resp = self._client.post(self.base_url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_err = exc
                time.sleep(min(10.0, 0.75 * (2**attempt)) + random.random() * 0.3)
                continue

            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                retry_after = resp.headers.get("retry-after")
                wait = float(retry_after) if (retry_after and retry_after.isdigit()) else min(12.0, 1.0 * (2**attempt))
                time.sleep(wait + random.random() * 0.4)
                continue

            if resp.status_code >= 400:
                raise LLMError(f"HF Router HTTP {resp.status_code}: {resp.text[:400]}")

            data = resp.json()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            choice = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            cost = float(usage.get("cost") or 0.0)
            return LLMResponse(
                text=(choice or "").strip(),
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                latency_ms=round(latency_ms, 2),
                model=self.model_name,
                cost_usd=cost,
            )

        raise LLMError(f"HF Router request failed after {self.max_attempts} attempts: {last_err}")


class BedrockClient:
    """Optional Amazon Bedrock Converse wrapper using standard AWS environment credentials."""

    def __init__(
        self,
        model_id: str | None = None,
        region: str | None = None,
        max_attempts: int = 5,
    ) -> None:
        import boto3
        from botocore.config import Config

        self.model_name = model_id or os.getenv("BEDROCK_LLM_MODEL_ID", DEFAULT_BEDROCK_MODEL_ID)
        self.max_attempts = max_attempts
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region or os.getenv("AWS_REGION", "us-west-2"),
            config=Config(retries={"max_attempts": 1, "mode": "standard"}, read_timeout=60, connect_timeout=15),
        )

    def complete(
        self,
        system: str,
        prompt: str,
        max_tokens: int = 700,
        temperature: float = 0.0,
    ) -> LLMResponse:
        from botocore.exceptions import BotoCoreError, ClientError

        retryable = {
            "ThrottlingException",
            "TooManyRequestsException",
            "ServiceUnavailableException",
            "ModelTimeoutException",
            "InternalServerException",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_attempts):
            t0 = time.perf_counter()
            try:
                resp = self._client.converse(
                    modelId=self.model_name,
                    system=[{"text": system}],
                    messages=[{"role": "user", "content": [{"text": prompt}]}],
                    inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
                )
            except ClientError as exc:
                last_err = exc
                if exc.response.get("Error", {}).get("Code", "") not in retryable:
                    raise LLMError(str(exc)) from exc
                time.sleep(min(8.0, 0.5 * (2**attempt)) + random.random() * 0.25)
                continue
            except BotoCoreError as exc:
                last_err = exc
                time.sleep(min(8.0, 0.5 * (2**attempt)))
                continue

            usage = resp.get("usage", {})
            text = "\n".join(b["text"] for b in resp["output"]["message"]["content"] if "text" in b).strip()
            return LLMResponse(
                text=text,
                prompt_tokens=int(usage.get("inputTokens", 0)),
                completion_tokens=int(usage.get("outputTokens", 0)),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model=self.model_name,
            )

        raise LLMError(f"Bedrock call failed after {self.max_attempts} attempts: {last_err}")


class FakeLLMClient:
    """Deterministic stub used strictly in offline unit/integration tests."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.model_name = "fake-test-llm"
        self._responses = list(responses) if responses else []
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        system: str,
        prompt: str,
        max_tokens: int = 700,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append({"system": system, "prompt": prompt, "max_tokens": max_tokens})
        if self._responses:
            text = self._responses.pop(0)
        elif "DECOMPOSE_AND_RELEVANCY" in prompt:
            text = json.dumps(
                {
                    "claims": ["Ledger Core listens on port 9443."],
                    "reverse_questions": ["Which port does ledger-core listen on?"],
                    "answer_relevancy_score": 0.92,
                }
            )
        elif "VERIFY_CLAIMS_AND_CONTEXTS" in prompt:
            text = json.dumps(
                {
                    "claim_verdicts": [
                        {
                            "claim": "Ledger Core listens on port 9443.",
                            "supported": True,
                            "evidence_chunk_id": "1",
                            "reason": "Explicitly stated in chunk 1.",
                        }
                    ],
                    "chunk_verdicts": [
                        {"rank": 1, "relevant": True, "reason": "Contains port 9443 configuration."}
                    ],
                }
            )
        else:
            text = "Based on the provided context, Ledger Core listens on port 9443 [1]."
        return LLMResponse(
            text=text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            latency_ms=1.0,
            model=self.model_name,
        )


def make_llm_from_env(role: str = "generator") -> LLMClient:
    """Instantiate configured LLM client from environment variables."""
    provider = os.getenv("RAG_LLM_PROVIDER", "hf").lower()
    if provider == "bedrock":
        return BedrockClient()
    if provider == "fake":
        return FakeLLMClient()
    model = (
        os.getenv("RAG_EVAL_MODEL", DEFAULT_HF_EVAL_MODEL)
        if role == "evaluator"
        else os.getenv("RAG_GEN_MODEL", DEFAULT_HF_GEN_MODEL)
    )
    return HFRouterClient(model=model)
