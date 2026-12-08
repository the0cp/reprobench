"""Exchange structured model replies through a local file or Chat Completions."""

from dataclasses import dataclass
from http.client import HTTPException
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


@dataclass(frozen=True)
class ModelReply:
    text: str
    source: str
    model: str | None = None


class ModelRequestError(ValueError):
    """An attempted model request failed at the transport or response boundary."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def relay_reply(_request: dict, *, path: Path, source: str) -> ModelReply:
    return ModelReply(path.read_bytes().decode("utf-8"), source)


def chat_reply(request: dict, *, base_url: str, model: str, key_env: str, timeout: int) -> ModelReply:
    url = urlsplit(base_url)
    if url.scheme not in ("https", "http") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Use an HTTP or HTTPS API base URL without credentials, a query, or a fragment.")
    loopback = url.hostname in ("localhost", "127.0.0.1", "::1")
    if url.scheme == "http" and not loopback:
        raise ValueError("Use HTTPS for hosted model endpoints. HTTP is supported on loopback for local models and tests.")
    key = os.environ.get(key_env)
    if not key:
        raise ValueError(f"Set the model credential in {key_env}.")

    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "Use the supplied evidence and instructions. Return one JSON object."},
            {"role": "user", "content": json.dumps(request)},
        ],
        "response_format": {"type": "json_object"},
    }).encode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    call = Request(url.geturl().rstrip("/") + "/chat/completions", data=payload, headers=headers, method="POST")
    opener = build_opener(RejectRedirects(), ProxyHandler({}) if loopback else ProxyHandler())
    try:
        with opener.open(call, timeout=timeout) as response:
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
        message = json.loads(content)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ModelRequestError("The model endpoint returned an invalid Chat Completions response.") from error
    if not isinstance(message, str) or not message.strip():
        raise ModelRequestError("The model endpoint returned an empty reply.")
    return ModelReply(message, "chat-completions", model)
