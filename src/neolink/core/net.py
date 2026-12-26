"""The only way out to the network: two hosts, reading only, one request at a time, answers kept on disk."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import ssl
import time
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import certifi

ALLOWED = {"ssd-api.jpl.nasa.gov": "/", "data.minorplanetcenter.net": "/api/"}
PAUSE = 2.0  # seconds between requests


class Offline(RuntimeError):
    """The answer is not on disk and the network may not be used, or the service refused."""


def cache_dir() -> Path:
    return Path(os.environ.get("NEOLINK_CACHE", Path.home() / ".cache" / "neolink"))


def get(url: str, params: dict | None = None, body=None, max_age_h: float = 24 * 30, timeout: float = 120) -> dict | list:
    """JSON answer of a GET request (some MPC interfaces take a JSON body with GET)."""
    part = urlsplit(url)
    if part.scheme != "https" or not part.path.startswith(ALLOWED.get(part.hostname or "", "\0")):
        raise PermissionError(f"{part.hostname}{part.path} is not on the list of allowed services")
    path = part.path + ("?" + urlencode(params, safe=",:") if params else "")
    text = None if body is None else json.dumps(body)
    key = hashlib.sha256(f"{part.hostname}{path}\n{text}".encode()).hexdigest()[:32]
    store = cache_dir() / f"{key}.json"
    if store.exists() and time.time() - store.stat().st_mtime < max_age_h * 3600:
        return json.loads(store.read_text())
    if os.environ.get("NEOLINK_OFFLINE"):
        raise Offline("NEOLINK_OFFLINE is set and the answer is not in the cache")
    cache_dir().mkdir(parents=True, exist_ok=True)
    with _turn():
        c = http.client.HTTPSConnection(
            part.hostname, timeout=timeout, context=ssl.create_default_context(cafile=certifi.where())
        )
        head = {"User-Agent": "generic-client", "Accept": "application/json"}
        if text is not None:
            head["Content-Type"] = "application/json"
        try:
            c.request("GET", path, body=text, headers=head)
            r = c.getresponse()
            data = r.read()
        except OSError as err:
            raise Offline(f"{part.hostname} did not answer: {err}") from err
        finally:
            c.close()
    if r.status != 200:  # a refusal is final: no other address, no other name, no second try
        raise Refused(f"{part.hostname} answered {r.status}: {data[:200].decode(errors='replace')}")
    out = json.loads(data)
    tmp = store.with_suffix(f".{os.getpid()}")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, store)
    return out


class Refused(Offline):
    """The service answered and said no. That is final: no second try, no other address."""


class _turn:
    """One request at a time on this computer, with a pause after each."""

    def __enter__(self):
        import fcntl

        self.f = open(cache_dir() / "turn", "a+")  # noqa: SIM115
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *_):
        time.sleep(PAUSE)
        self.f.close()
