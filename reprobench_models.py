"""Exchange structured model replies through a local file or Chat Completions."""

from dataclasses import dataclass
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import tomllib
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


@dataclass(frozen=True)
class ModelReply:
    text: str
    source: str
    model: str | None = None
    usage: dict[str, int] | None = None


@dataclass(frozen=True)
class ChatProvider:
    name: str
    base_url: str
    model: str
    key_env: str
    timeout: int

    def __post_init__(self):
        if not self.model.strip() or not self.model.isprintable() or not 1 <= self.timeout <= 300:
            raise ValueError("Supply a model and a timeout of 1 to 300 seconds.")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.key_env):
            raise ValueError("Use an environment variable name for the API credential.")
        url = urlsplit(self.base_url)
        if (url.scheme not in ("https", "http") or not url.hostname or url.username is not None
                or url.password is not None or "?" in self.base_url or "#" in self.base_url
                or not self.base_url.isascii() or not self.base_url.isprintable() or " " in self.base_url):
            raise ValueError("Use an HTTP or HTTPS API base URL without credentials, a query, or a fragment.")
        if url.path.rstrip("/").endswith("/chat/completions"):
            raise ValueError("Supply the API base URL without /chat/completions.")
        if url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("Use HTTPS for hosted model endpoints. HTTP is supported on loopback for local models and tests.")
        try:
            url.port
        except ValueError as error:
            raise ValueError("Invalid port in the API base URL.") from error

    def prepare(self, request: dict) -> Request:
        key = os.environ.get(self.key_env)
        if not key or not key.isascii() or not key.isprintable() or key != key.strip():
            raise ValueError(f"Set the model credential in {self.key_env}.")
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Use the supplied evidence and instructions. Return one JSON object."},
                {"role": "user", "content": json.dumps(request)},
            ],
            "response_format": {"type": "json_object"},
        }).encode()
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        return Request(self.base_url.rstrip("/") + "/chat/completions", data=payload, headers=headers, method="POST")


def load_provider(path: Path, name: str, timeout: int) -> ChatProvider:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Provider names may contain letters, digits, underscores, and hyphens.")
    try:
        profiles = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as error:
        raise ValueError("Invalid provider configuration. Supply a TOML file.") from error
    if name not in profiles:
        raise ValueError(f"Provider {name!r} is missing from the configuration.")
    profile = profiles[name]
    fields = {"api_base", "model", "api_key_env"}
    if not isinstance(profile, dict) or profile.keys() != fields or not all(
        isinstance(value, str) and value.strip() for value in profile.values()
    ):
        raise ValueError("Each provider requires exactly api_base, model, and api_key_env as text.")
    return ChatProvider(name, profile["api_base"], profile["model"], profile["api_key_env"], timeout)


class ModelRequestError(ValueError):
    """An attempted model request failed at the transport or response boundary."""

    def __init__(self, message: str, *, retryable: bool = False, usage: dict[str, int] | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.usage = usage


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def relay_reply(_request: dict, *, path: Path, source: str) -> ModelReply:
    return ModelReply(path.read_bytes().decode("utf-8"), source)


def chat_reply(request: dict, *, base_url: str, model: str, key_env: str, timeout: int) -> ModelReply:
    provider = ChatProvider("custom", base_url, model, key_env, timeout)
    return send_chat_request(provider.prepare(request), provider)


def send_chat_request(call: Request, provider: ChatProvider) -> ModelReply:
    loopback = urlsplit(provider.base_url).hostname in ("localhost", "127.0.0.1", "::1")
    opener = build_opener(RejectRedirects(), ProxyHandler({}) if loopback else ProxyHandler())
    try:
        with opener.open(call, timeout=provider.timeout) as response:
            if response.status != 200:
                raise ModelRequestError(f"Model endpoint returned HTTP {response.status}.")
            content = response.read()
    except HTTPError as error:
        error.close()
        raise ModelRequestError(
            f"Model endpoint returned HTTP {error.code}.", retryable=error.code in (408, 500, 502, 503, 504),
        ) from error
    except (OSError, HTTPException) as error:
        reason = error.reason if isinstance(error, URLError) else error
        if isinstance(reason, TimeoutError):
            raise ModelRequestError("The model request timed out.", retryable=True) from error
        raise ModelRequestError("Could not complete the model request.") from error

    try:
        data = json.loads(content)
    except ValueError as error:
        raise ModelRequestError("The model endpoint returned an invalid Chat Completions response.") from error
    usage = data.get("usage") if isinstance(data, dict) else None
    counts = {}
    if isinstance(usage, dict):
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(field)
            if type(value) is int and value >= 0:
                counts[field] = value
    try:
        message = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ModelRequestError("The model endpoint returned an invalid Chat Completions response.", usage=counts) from error
    if not isinstance(message, str) or not message.strip():
        raise ModelRequestError("The model endpoint returned an empty reply.", usage=counts)
    credential = call.get_header("Authorization").removeprefix("Bearer ")
    if credential in message:
        raise ModelRequestError("The model endpoint echoed its credential. The response was discarded.", usage=counts)
    return ModelReply(message, "chat-completions", provider.model, counts or None)
