"""Exchange structured model replies through a local file or Chat Completions."""

from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from http.client import HTTPException
import json
from math import ceil
from multiprocessing import get_context, parent_process
from multiprocessing.connection import Connection
import os
from pathlib import Path
import re
from threading import Thread
from time import monotonic, time
import tomllib
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


MAX_RESPONSE_BYTES = 1024 * 1024
INVALID_RESPONSE = "The model endpoint returned an invalid Chat Completions response."
TIMEOUT_ERRORS = {
    "request": "The model request timed out.",
    "ttft": "The model timed out waiting for first content.",
    "idle": "The model stream timed out waiting for more content.",
}


@dataclass(frozen=True)
class ModelReply:
    text: str
    source: str
    model: str | None = None
    usage: dict[str, int] | None = None
    ttft_seconds: float | None = None


@dataclass(frozen=True)
class StreamTimeouts:
    ttft: int = 10
    idle: int = 5

    def __post_init__(self):
        if not (1 <= self.ttft <= 300 and 1 <= self.idle <= 300):
            raise ValueError("Stream timeouts must be between 1 and 300 seconds.")


@dataclass(frozen=True)
class ChatProvider:
    name: str
    base_url: str
    model: str
    key_env: str
    timeout: int
    stream: StreamTimeouts | None = None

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
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Use the supplied evidence and instructions. Return one JSON object."},
                {"role": "user", "content": json.dumps(request)},
            ],
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        if self.stream:
            payload.update(stream=True, stream_options={"include_usage": True})
            headers["Accept"] = "text/event-stream"
        return Request(self.base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(),
                       headers=headers, method="POST")


def load_provider(path: Path, name: str, timeout: int, stream: StreamTimeouts | None = None) -> ChatProvider:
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
    return ChatProvider(name, profile["api_base"], profile["model"], profile["api_key_env"], timeout, stream)


class ModelRequestError(ValueError):
    """An attempted model request failed at the transport or response boundary."""

    def __init__(self, message: str, *, retryable: bool = False, usage: dict[str, int] | None = None,
                 ttft_seconds: float | None = None, timeout_phase: str | None = None,
                 http_status: int | None = None, retry_after_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.usage = usage
        self.ttft_seconds = ttft_seconds
        self.timeout_phase = timeout_phase
        self.http_status = http_status
        self.retry_after_seconds = retry_after_seconds


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def relay_reply(_request: dict, *, path: Path, source: str) -> ModelReply:
    return ModelReply(path.read_bytes().decode("utf-8"), source)


def chat_reply(request: dict, *, base_url: str, model: str, key_env: str, timeout: int) -> ModelReply:
    provider = ChatProvider("custom", base_url, model, key_env, timeout)
    return send_chat_request(provider.prepare(request), provider)


def send_chat_request(call: Request, provider: ChatProvider) -> ModelReply:
    # A socket timeout restarts on each read. Isolate blocking DNS, headers and
    # body reads so the caller can stop the entire exchange at one deadline.
    context = get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    worker = context.Process(target=_fetch_chat, args=(call, provider, writer))
    started = monotonic()
    deadline = started + provider.timeout
    phase, expires = "request", deadline
    if provider.stream and provider.stream.ttft < provider.timeout:
        phase, expires = "ttft", started + provider.stream.ttft
    ttft = None
    usage = None
    parts = []
    with reader, writer:
        worker.start()
        writer.close()
        try:
            while True:
                remaining = expires - monotonic()
                event = reader.recv() if remaining > 0 and reader.poll(remaining) else None
                now = monotonic()
                if event is None or now >= expires:
                    raise ModelRequestError(TIMEOUT_ERRORS[phase], retryable=True, usage=usage,
                                            ttft_seconds=ttft, timeout_phase=phase)
                kind, value = event
                if kind in ("done", "error", "http_error"):
                    worker.join(timeout=expires - now)
                if kind == "done":
                    break
                if kind == "http_error":
                    status, delay = value
                    raise ModelRequestError(
                        f"Model endpoint returned HTTP {status}.", retryable=status in (408, 500, 502, 503, 504),
                        http_status=status, retry_after_seconds=delay,
                    )
                if kind == "error":
                    message, retryable = value
                    raise ModelRequestError(message, retryable=retryable, usage=usage, ttft_seconds=ttft)
                if kind == "timeout":
                    raise ModelRequestError(TIMEOUT_ERRORS["request"], retryable=True, usage=usage,
                                            ttft_seconds=ttft, timeout_phase="request")
                if kind == "usage":
                    usage = value
                    continue
                parts.append(value)
                if provider.stream and value.strip():
                    if ttft is None:
                        ttft = now - started
                    phase, expires = "request", deadline
                    if now + provider.stream.idle < deadline:
                        phase, expires = "idle", now + provider.stream.idle
        except EOFError as error:
            raise ModelRequestError("The model request worker stopped unexpectedly.", usage=usage,
                                    ttft_seconds=ttft) from error
        finally:
            if worker.is_alive():
                worker.kill()
            worker.join()
            worker.close()

    message = "".join(parts)
    if not message.strip():
        raise ModelRequestError("The model endpoint returned an empty reply.", usage=usage)
    credential = call.get_header("Authorization").removeprefix("Bearer ")
    if credential in message:
        raise ModelRequestError("The model endpoint echoed its credential. The response was discarded.",
                                usage=usage, ttft_seconds=ttft)
    return ModelReply(message, "chat-completions", provider.model, usage, ttft)


def _fetch_chat(call: Request, provider: ChatProvider, output: Connection) -> None:
    # The parent normally enforces the deadline. If it dies mid-read, close
    # the connection as well, even when a provider keeps sending heartbeats.
    def watch_worker():
        parent_process().join()
        os._exit(1)

    Thread(target=watch_worker, daemon=True).start()
    loopback = urlsplit(provider.base_url).hostname in ("localhost", "127.0.0.1", "::1")
    opener = build_opener(RejectRedirects(), ProxyHandler({}) if loopback else ProxyHandler())
    try:
        with opener.open(call, timeout=provider.timeout) as response:
            if response.status != 200:
                raise ModelRequestError(f"Model endpoint returned HTTP {response.status}.")
            if provider.stream:
                if response.headers.get_content_type() != "text/event-stream":
                    raise ModelRequestError("Expected a Chat Completions event stream.")
                _read_stream(response, output)
            else:
                content = response.read(MAX_RESPONSE_BYTES + 1)
                if len(content) > MAX_RESPONSE_BYTES:
                    raise ModelRequestError("The model response exceeded 1 MiB.")
                if response.length:
                    raise ModelRequestError("The model response ended early.")
                data = _parse_packet(content, output)
                choice = data["choices"][0]
                if choice.get("finish_reason") not in (None, "stop"):
                    raise ModelRequestError("The model did not finish the reply normally.")
                message = choice["message"]["content"]
                if not isinstance(message, str):
                    raise ModelRequestError(INVALID_RESPONSE)
                output.send(("content", message))
        output.send(("done", None))
    except HTTPError as error:
        error.close()
        delay = retry_after(error.headers.get("Retry-After")) if error.code in (429, 503) else None
        output.send(("http_error", (error.code, delay)))
    except ModelRequestError as error:
        output.send(("error", (str(error), error.retryable)))
    except (OSError, HTTPException) as error:
        reason = error.reason if isinstance(error, URLError) else error
        if isinstance(reason, TimeoutError):
            output.send(("timeout", None))
        else:
            output.send(("error", ("Could not complete the model request.", isinstance(reason, ConnectionError))))
    except (ValueError, KeyError, IndexError, TypeError, RecursionError):
        output.send(("error", (INVALID_RESPONSE, False)))


def retry_after(value: str | None) -> int | None:
    """Accept delta seconds and HTTP dates without persisting raw response headers."""
    if not value:
        return None
    value = value.strip()
    if value.isascii() and value.isdigit():
        seconds = value.lstrip("0") or "0"
        return min(int(seconds), 86400) if len(seconds) <= 5 else 86400
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            return None
        return max(0, min(ceil(date.timestamp() - time()), 86400))
    except (ValueError, TypeError, OverflowError):
        return None


def _parse_packet(content: bytes, output: Connection) -> dict:
    data = json.loads(content.decode("utf-8"))
    if not isinstance(data, dict) or "error" in data:
        raise ModelRequestError(INVALID_RESPONSE)
    usage = data.get("usage")
    if isinstance(usage, dict):
        counts = {key: value for key, value in usage.items()
                  if key in ("prompt_tokens", "completion_tokens", "total_tokens")
                  and type(value) is int and value >= 0}
        if counts:
            output.send(("usage", counts))
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) > 1 or (choices and not isinstance(choices[0], dict)):
        raise ModelRequestError(INVALID_RESPONSE)
    return data


def _read_stream(response, output: Connection) -> None:
    remaining = MAX_RESPONSE_BYTES
    fields = []
    stopped = False
    while line := response.readline(remaining + 1):
        remaining -= len(line)
        if remaining < 0:
            raise ModelRequestError("The model response exceeded 1 MiB.")
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            fields.append(line[5:].removeprefix(b" "))
        if line or not fields:
            continue
        payload = b"\n".join(fields)
        fields.clear()
        if payload.strip() == b"[DONE]":
            if not stopped:
                raise ModelRequestError("The model stream ended without a normal stop.")
            return
        data = _parse_packet(payload, output)
        if not data["choices"] and "usage" in data:
            continue
        choice = data["choices"][0]
        delta = choice.get("delta")
        if (stopped or choice.get("index", 0) != 0 or not isinstance(delta, dict)
                or delta.get("role", "assistant") != "assistant" or delta.get("tool_calls")
                or delta.get("function_call") or delta.get("refusal")):
            raise ModelRequestError(INVALID_RESPONSE)
        content = delta.get("content")
        if content is not None:
            if not isinstance(content, str):
                raise ModelRequestError(INVALID_RESPONSE)
            if content:
                output.send(("content", content))
        if choice.get("finish_reason") is not None:
            if choice["finish_reason"] != "stop":
                raise ModelRequestError("The model did not finish the reply normally.")
            stopped = True
    raise ModelRequestError("The model stream ended before [DONE].")
