"""HTTP: one JSON call, and one call of a model behind an OpenAI-compatible address."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

from ragbench.store import Stop

TIMEOUT = 900.0


class CallFailed(Exception):
    """What went wrong, without the address: this text goes into the run's files."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def call(method: str, url: str, *, headers: dict[str, str] | None = None,
         params: dict[str, Any] | None = None, body: Any = None) -> Any:
    try:
        r = httpx.request(method, url, headers=headers, params=params, json=body, timeout=TIMEOUT)
    except httpx.HTTPError as exc:
        raise CallFailed(type(exc).__name__) from None
    if r.status_code in (401, 403):
        raise Stop(f"the server refuses the sign-in (HTTP {r.status_code}): check the key")
    if not r.is_success:
        raise CallFailed(f"HTTP {r.status_code}", r.status_code)
    try:
        return r.json()
    except ValueError:
        raise CallFailed("the reply is not JSON") from None


@dataclass(frozen=True)
class Model:
    """A chat model. `url` ends before `/chat/completions`, as in `http://host:8001/v1`."""

    url: str
    name: str
    key: str | None = None

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float = 0.0,
             schema: tuple[str, dict] | None = None, whole: bool = False) -> str:
        """The reply's text. `whole`: a reply that did not end by itself is an error, as whatever
        ended it (the token limit, a filter) may have cut it short."""
        body: dict[str, Any] = {"model": self.name, "messages": messages,
                                "temperature": temperature, "max_tokens": max_tokens}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": schema[0], "schema": schema[1]}}
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else None
        reply = call("POST", self.url.rstrip("/") + "/chat/completions", headers=headers, body=body)
        try:
            choice = reply["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise CallFailed("the model's reply has no answer in it") from None
        if whole and choice.get("finish_reason") != "stop":
            raise CallFailed("the reply did not end normally")
        return text or ""

    def json(self, messages: list[dict[str, str]], *, name: str, schema: dict, max_tokens: int,
             whole: bool = False) -> Any:
        text = self.chat(messages, max_tokens=max_tokens, schema=(name, schema), whole=whole)
        try:
            return json.loads(text)
        except ValueError:
            raise CallFailed("the model's reply is not JSON") from None
