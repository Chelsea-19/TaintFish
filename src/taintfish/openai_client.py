"""Zero-dependency OpenAI-compatible HTTP client."""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

from taintfish.types import (
    Message,
    ModelResponse,
    ProviderError,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


def _auth_header(api_key: str) -> str:
    return api_key if api_key.lower().startswith("bearer ") else f"Bearer {api_key}"


class OpenAICompatibleChatModel:
    """Async ChatModel backed by any OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        chat_url: str | None = None,
        extra_headers: dict[str, str] | None = None,
        temperature: float | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.chat_url = chat_url or os.environ.get("OPENAI_CHAT_URL", "").strip()
        if not self.chat_url:
            resolved_base = (
                base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            ).rstrip("/")
            self.chat_url = f"{resolved_base}/chat/completions"
        self.extra_headers: dict[str, str] = {}
        env_headers = os.environ.get("OPENAI_EXTRA_HEADERS_JSON", "").strip()
        if env_headers:
            parsed_hdrs = json.loads(env_headers)
            if isinstance(parsed_hdrs, dict):
                self.extra_headers.update({str(k): str(v) for k, v in parsed_hdrs.items()})
        if extra_headers:
            self.extra_headers.update(extra_headers)
        self.temperature = temperature
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for live mode.")

    def _serialize_messages(self, messages: Sequence[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            item: dict[str, Any] = {"role": m.role, "content": m.content}
            if m.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in m.tool_calls
                ]
            if m.tool_call_id:
                item["tool_call_id"] = m.tool_call_id
            if m.name:
                item["name"] = m.name
            out.append(item)
        return out

    def _serialize_tools(self, tools: Sequence[ToolDefinition]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    def _sync_call(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        timeout_s: float,
    ) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._serialize_messages(messages),
            "stream": False,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if tools:
            payload["tools"] = self._serialize_tools(tools)
            payload["tool_choice"] = "auto"

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": _auth_header(self.api_key),
            **self.extra_headers,
        }
        req = urllib.request.Request(
            self.chat_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            retry_s = float(retry_after) if retry_after and retry_after.isdigit() else None
            raise ProviderError(
                code=f"HTTP_{exc.code}",
                message=f"Provider returned HTTP {exc.code}",
                retryable=exc.code == 429 or exc.code >= 500,
                retry_after_s=retry_s,
            ) from exc
        except urllib.error.URLError as exc:
            raise ProviderError("NETWORK_ERROR", str(exc), retryable=True) from exc
        except TimeoutError as exc:
            raise ProviderError("TIMEOUT", "Request timed out.", retryable=True) from exc

        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        if (
            not content
            and isinstance(msg.get("reasoning_content"), str)
            and not msg.get("tool_calls")
        ):
            content = msg["reasoning_content"]
        parsed_calls: list[ToolCall] = []
        for raw_tc in msg.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            parsed_calls.append(
                ToolCall(
                    id=str(raw_tc.get("id") or f"call_{len(parsed_calls)}"),
                    name=str(fn.get("name") or ""),
                    arguments=args if isinstance(args, dict) else {},
                )
            )
        raw_usage = body.get("usage")
        if isinstance(raw_usage, dict) and (
            "prompt_tokens" in raw_usage or "completion_tokens" in raw_usage
        ):
            usage = TokenUsage.measured(
                int(raw_usage.get("prompt_tokens") or 0),
                int(raw_usage.get("completion_tokens") or 0),
                api_calls=1,
            )
        else:
            usage = TokenUsage.unknown(api_calls=1)
        return ModelResponse(content=content, tool_calls=tuple(parsed_calls), usage=usage)

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        timeout_s: float,
    ) -> ModelResponse:
        return await asyncio.to_thread(self._sync_call, messages, tools, timeout_s)
