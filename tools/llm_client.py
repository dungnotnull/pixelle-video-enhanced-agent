"""
Unified LLM client: Claude (primary) → OpenAI (fallback) → Ollama (offline).
Supports streaming, automatic retry with exponential backoff, and cost tracking.
"""

from __future__ import annotations

import os
import time
import logging
_logger = logging.getLogger(__name__)
from typing import Optional, Generator

COST_PER_1K = {
    "claude-opus-4-8":      {"input": 0.015, "output": 0.075},
    "claude-sonnet-4-6":    {"input": 0.003, "output": 0.015},
    "claude-haiku-4-5-20251001": {"input": 0.00025, "output": 0.00125},
    "gpt-4o":               {"input": 0.005, "output": 0.015},
    "gpt-4o-mini":          {"input": 0.00015, "output": 0.0006},
    "llama3":               {"input": 0.0,   "output": 0.0},
    "mistral":              {"input": 0.0,   "output": 0.0},
}

PROVIDER_PRIORITY = ["claude", "openai", "ollama"]

PROVIDER_GUIDANCE = {
    "claude":  "Long-context reasoning, multi-paper synthesis, improvement proposals",
    "openai":  "Multimodal frame analysis, structured JSON output",
    "ollama":  "Privacy mode, offline, high-volume batch preprocessing",
}


class LLMResponse:
    def __init__(self, content: str, provider: str, model: str,
                 prompt_tokens: int = 0, completion_tokens: int = 0, cost_usd: float = 0.0):
        self.content = content
        self.provider = provider
        self.model = model
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.cost_usd = cost_usd


class AllProvidersExhausted(Exception):
    pass


class UnifiedLLMClient:
    def __init__(self, memory_manager=None):
        self._memory = memory_manager
        self._privacy_mode = os.getenv("PRIVACY_MODE", "false").lower() == "true"

    def complete(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.3,
        task: str = "general",
    ) -> str:
        response = self._complete_with_response(prompt, system, max_tokens, temperature, task)
        return response.content

    def _complete_with_response(
        self,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        task: str,
    ) -> LLMResponse:
        providers = self._build_provider_chain()
        last_error = None

        for provider in providers:
            try:
                response = self._call_with_retry(provider, prompt, system, max_tokens, temperature)
                if self._memory:
                    try:
                        self._memory.log_llm_cost(
                            provider=provider,
                            model=response.model,
                            task=task,
                            prompt_tokens=response.prompt_tokens,
                            completion_tokens=response.completion_tokens,
                            cost_usd=response.cost_usd,
                        )
                    except Exception:
                        _logger.debug("LLM cost logging failed; continuing without cost tracking.")
                return response
            except Exception as e:
                last_error = e
                continue

        raise AllProvidersExhausted(f"All LLM providers failed. Last error: {last_error}")

    def stream(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> Generator[str, None, None]:
        providers = self._build_provider_chain()
        for provider in providers:
            try:
                if provider == "claude":
                    yield from self._stream_claude(prompt, system, max_tokens, temperature)
                    return
                elif provider == "openai":
                    yield from self._stream_openai(prompt, system, max_tokens, temperature)
                    return
                elif provider == "ollama":
                    yield from self._stream_ollama(prompt, system, max_tokens, temperature)
                    return
            except Exception:
                continue
        raise AllProvidersExhausted("Streaming failed on all providers")

    def complete_sync(self, prompt: str, system: str = "", max_tokens: int = 1024, task: str = "general") -> str:
        return self.complete(prompt=prompt, system=system, max_tokens=max_tokens, task=task)

    def _build_provider_chain(self) -> list:
        if self._privacy_mode:
            return ["ollama"]

        chain = []
        if os.getenv("ANTHROPIC_API_KEY"):
            chain.append("claude")
        if os.getenv("OPENAI_API_KEY"):
            chain.append("openai")
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        chain.append("ollama")
        return chain if chain else ["ollama"]

    def _call_with_retry(
        self,
        provider: str,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
        max_retries: int = 3,
    ) -> LLMResponse:
        delays = [1, 2, 4]
        for attempt in range(max_retries):
            try:
                if provider == "claude":
                    return self._call_claude(prompt, system, max_tokens, temperature)
                elif provider == "openai":
                    return self._call_openai(prompt, system, max_tokens, temperature)
                elif provider == "ollama":
                    return self._call_ollama(prompt, system, max_tokens, temperature)
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(delays[attempt])
                else:
                    raise e
        raise RuntimeError(f"Provider {provider} failed after {max_retries} retries")

    def _call_claude(self, prompt: str, system: str, max_tokens: int, temperature: float) -> LLMResponse:
        import anthropic
        model = os.getenv("CLAUDE_MODEL", "claude-opus-4-8")
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        messages = [{"role": "user", "content": prompt}]
        kwargs = {}
        if system:
            kwargs["system"] = system
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=messages,
            **kwargs,
        )
        content = response.content[0].text if response.content else ""
        pt = response.usage.input_tokens
        ct = response.usage.output_tokens
        cost = self._calculate_cost(model, pt, ct)
        return LLMResponse(content=content, provider="claude", model=model,
                           prompt_tokens=pt, completion_tokens=ct, cost_usd=cost)

    def _call_openai(self, prompt: str, system: str, max_tokens: int, temperature: float) -> LLMResponse:
        import openai
        model = os.getenv("OPENAI_MODEL", "gpt-4o")
        client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        content = response.choices[0].message.content or ""
        pt = response.usage.prompt_tokens
        ct = response.usage.completion_tokens
        cost = self._calculate_cost(model, pt, ct)
        return LLMResponse(content=content, provider="openai", model=model,
                           prompt_tokens=pt, completion_tokens=ct, cost_usd=cost)

    def _call_ollama(self, prompt: str, system: str, max_tokens: int, temperature: float) -> LLMResponse:
        import urllib.request
        import json
        model = os.getenv("OLLAMA_MODEL", "llama3")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        payload = {
            "model": model,
            "prompt": f"{system}\n\n{prompt}" if system else prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": temperature},
        }
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode())
        content = data.get("response", "")
        return LLMResponse(content=content, provider="ollama", model=model,
                           prompt_tokens=0, completion_tokens=0, cost_usd=0.0)

    def _stream_claude(self, prompt: str, system: str, max_tokens: int, temperature: float):
        import anthropic
        model = os.getenv("CLAUDE_MODEL", "claude-opus-4-8")
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        kwargs = {}
        if system:
            kwargs["system"] = system
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        ) as stream:
            for text in stream.text_stream:
                yield text

    def _stream_openai(self, prompt: str, system: str, max_tokens: int, temperature: float):
        import openai
        model = os.getenv("OPENAI_MODEL", "gpt-4o")
        client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        stream = client.chat.completions.create(
            model=model, messages=messages, max_tokens=max_tokens,
            temperature=temperature, stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    def _stream_ollama(self, prompt: str, system: str, max_tokens: int, temperature: float):
        import urllib.request
        import json
        model = os.getenv("OLLAMA_MODEL", "llama3")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        payload = {
            "model": model,
            "prompt": f"{system}\n\n{prompt}" if system else prompt,
            "stream": True,
            "options": {"num_predict": max_tokens, "temperature": temperature},
        }
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            for line in resp:
                try:
                    chunk = json.loads(line.decode())
                    if chunk.get("response"):
                        yield chunk["response"]
                except json.JSONDecodeError:
                    _logger.debug("Skipping malformed JSON chunk in Ollama stream.")

    def _calculate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        rates = COST_PER_1K.get(model, COST_PER_1K.get("gpt-4o-mini", {"input": 0.0, "output": 0.0}))
        return (prompt_tokens / 1000 * rates["input"]) + (completion_tokens / 1000 * rates["output"])