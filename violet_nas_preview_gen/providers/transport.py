"""Generic HTTP/WebSocket proxy resolution and transport helpers.

Kept strictly inside ``providers/`` with zero imports from domain, data, or CLI modules.
"""

from __future__ import annotations

import os
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import websocket

DEFAULT_TV_WS_ENDPOINT = "wss://data.tradingview.com/socket.io/websocket"


def _has_pysocks() -> bool:
    try:
        import socks  # noqa: F401

        return True
    except ImportError:
        return False


def _normalize_proxy_url(raw: str, *, default_scheme: str = "http") -> str:
    val = raw.strip()
    if "://" not in val:
        return f"{default_scheme}://{val}"
    return val


def resolve_proxy_config(
    target_url: str = DEFAULT_TV_WS_ENDPOINT,
    explicit_proxy: str | None = None,
) -> tuple[str | None, str]:
    """Resolve effective HTTP/SOCKS proxy URL and source for WebSocket/HTTP calls.

    Priority: explicit argument / ``VIOLET_NAS_PROXY`` -> environment vars -> OS system proxy.
    """
    raw_explicit = (
        str(explicit_proxy).strip()
        if explicit_proxy is not None and str(explicit_proxy).strip()
        else os.environ.get("VIOLET_NAS_PROXY", "").strip()
    )
    if raw_explicit:
        if raw_explicit.lower() in {"direct", "none", "off", "false", "0"}:
            return None, "direct_override"
        return _normalize_proxy_url(raw_explicit), "explicit"

    parsed_target = urllib.parse.urlparse(target_url)
    scheme = (parsed_target.scheme or "wss").lower()
    hostname = parsed_target.hostname or ""
    is_secure = scheme in {"wss", "https"}

    if hostname and urllib.request.proxy_bypass_environment(hostname):
        return None, "no_proxy"

    env_keys = (
        ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
        if is_secure
        else ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
    )
    candidates: list[str] = []
    for key in env_keys:
        val = os.environ.get(key, "").strip()
        if val:
            candidates.append(_normalize_proxy_url(val))
    if candidates:
        if not _has_pysocks():
            for cand in candidates:
                cand_scheme = (urllib.parse.urlparse(cand).scheme or "http").lower()
                if cand_scheme in {"http", "https"}:
                    return cand, "env"
            try:
                sys_proxies = urllib.request.getproxies()
            except Exception:
                sys_proxies = {}
            for key in (("https", "http") if is_secure else ("http", "https")):
                sys_val = str(sys_proxies.get(key) or "").strip()
                if sys_val:
                    norm_sys = _normalize_proxy_url(sys_val)
                    sys_scheme = (urllib.parse.urlparse(norm_sys).scheme or "http").lower()
                    if sys_scheme in {"http", "https"}:
                        return norm_sys, "env"
        return candidates[0], "env"

    if hostname:
        try:
            bypassed = bool(urllib.request.proxy_bypass(hostname))
        except Exception:
            bypassed = False
        if bypassed:
            return None, "no_proxy"

    try:
        sys_proxies = urllib.request.getproxies()
    except Exception:
        sys_proxies = {}

    sys_keys = ("https", "http", "all") if is_secure else ("http", "https", "all")
    for key in sys_keys:
        val = str(sys_proxies.get(key) or "").strip()
        if val:
            return _normalize_proxy_url(val), "system"

    socks_val = str(sys_proxies.get("socks") or "").strip()
    if socks_val:
        if "://" in socks_val:
            sp = urllib.parse.urlparse(socks_val)
            if sp.scheme.lower().startswith("socks"):
                return socks_val, "system"
            rest = socks_val.split("://", 1)[1]
            return f"socks5://{rest}", "system"
        return _normalize_proxy_url(socks_val, default_scheme="socks5"), "system"

    return None, "none"


def websocket_proxy_kwargs(proxy_url: str | None, source: str = "none") -> dict[str, Any]:
    """Translate resolved proxy URL into ``websocket.create_connection`` keyword arguments."""
    if proxy_url is None:
        return {"no_proxy": ["*"]} if source in {"direct_override", "no_proxy", "none"} else {}

    parsed = urllib.parse.urlparse(proxy_url)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname
    port = parsed.port
    if port is None:
        if scheme == "https":
            port = 443
        elif scheme.startswith("socks"):
            port = 1080
        else:
            port = 80
    if not host or not port:
        raise ValueError(f"Invalid proxy URL: {proxy_url!r}")

    auth = (
        (urllib.parse.unquote(parsed.username), urllib.parse.unquote(parsed.password or ""))
        if parsed.username
        else None
    )
    if scheme in {"http", "https"}:
        kwargs: dict[str, Any] = {
            "proxy_type": "http",
            "http_proxy_host": host,
            "http_proxy_port": int(port),
        }
        if auth is not None:
            kwargs["http_proxy_auth"] = auth
        return kwargs
    if scheme in {"socks4", "socks4a", "socks5", "socks5h"}:
        if not _has_pysocks():
            raise RuntimeError(
                f"SOCKS proxy {proxy_url!r} requires PySocks or an HTTP proxy endpoint "
                f"(e.g. set VIOLET_NAS_PROXY=http://{host}:{port})"
            )
        kwargs = {
            "proxy_type": scheme,
            "http_proxy_host": host,
            "http_proxy_port": int(port),
        }
        if auth is not None:
            kwargs["http_proxy_auth"] = auth
        return kwargs
    raise ValueError(f"Unsupported proxy scheme in {proxy_url!r}")


def open_tradingview_websocket(
    url: str = DEFAULT_TV_WS_ENDPOINT,
    *,
    origin: str = "https://www.tradingview.com",
    timeout: float = 20,
    proxy: str | None = None,
):
    """Open a TradingView WebSocket with automatic proxy resolution and stale-system-proxy fallback."""
    proxy_url, source = resolve_proxy_config(url, explicit_proxy=proxy)
    kw = websocket_proxy_kwargs(proxy_url, source)
    try:
        return websocket.create_connection(url, origin=origin, timeout=timeout, **kw)
    except (OSError, websocket.WebSocketException):
        if source == "system" and proxy_url is not None:
            return websocket.create_connection(url, origin=origin, timeout=timeout, no_proxy=["*"])
        raise


def urlopen_with_proxy(req: Any, *, timeout: float = 15.0, proxy: str | None = None):
    """Open an HTTP(S) request using resolved proxy config with single fallback on stale system proxy."""
    target_url = req.full_url if hasattr(req, "full_url") else str(req)
    proxy_url, source = resolve_proxy_config(target_url, explicit_proxy=proxy)
    if source in {"direct_override", "no_proxy"}:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    if proxy_url is not None and (urllib.parse.urlparse(proxy_url).scheme or "http").lower() in {"http", "https"}:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
        try:
            return opener.open(req, timeout=timeout)
        except (urllib.error.URLError, OSError):
            if source == "system":
                direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                return direct_opener.open(req, timeout=timeout)
            raise
    return urllib.request.urlopen(req, timeout=timeout)


__all__ = [
    "DEFAULT_TV_WS_ENDPOINT",
    "_has_pysocks",
    "_normalize_proxy_url",
    "open_tradingview_websocket",
    "resolve_proxy_config",
    "urlopen_with_proxy",
    "websocket_proxy_kwargs",
]
