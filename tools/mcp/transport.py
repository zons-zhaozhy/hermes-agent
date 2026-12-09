"""Transport bring-up for MCPServerTask: stdio spawn (OSV preflight, cached-npx swap, child PID
ledger + death-supervisor registration), Streamable HTTP / SSE connect (preflight, identity header, client certs, OAuth),
protocol negotiation and initial tool discovery. Split from tools/mcp/client.py."""

import codecs
from dataclasses import dataclass
import hashlib
import shutil
import subprocess
import sys
from typing import List, Tuple
from hermes_cli.stderr_timestamp import stamp_line, timestamp
from tools.mcp.models import _env_ref_name, _prepend_path
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Set
from hermes_constants import get_hermes_home
from utils import atomic_write_text, normalize_proxy_url
from agent.deadline import clamp_timeout
from agent.proxy_bypass import is_loopback_host, should_bypass_proxy
from agent import runtime_cwd as _runtime_cwd
from tools.mcp.errors import (
    _MCP_HTTP_MAX_BODY_BYTES,
    NonMcpEndpointError,
    _apply_identity_header,
    _build_http_ssl_verify,
    _make_http_rejection_recorder,
    _make_mcp_body_cap_transport,
    _make_redirect_header_stripper,
)
from tools.mcp.runtime import (
    _orphan_stdio_pid_servers,
    _orphan_stdio_pids,
    _stdio_pgids,
    _stdio_pids,
    _stdio_starttimes,
    _leader_start_time,
)
from hermes_cli.process_identity import own_process_groups, register_child, release_process_groups
from tools.mcp.models import _resolve_tool_timeout, get_runtime_store

logger = logging.getLogger("tools.mcp.client")
_store = get_runtime_store()

_MCP_CONTENT_TYPES = ("application/json", "text/event-stream")

_PROBE_INITIALIZE_BODY = (
    '{"jsonrpc":"2.0","id":"_probe","method":"initialize","params":{"protocolVersion":"2025-03-26",'
    '"capabilities":{},"clientInfo":{"name":"hermes-probe","version":"0.1"}}}')


def _content_type_base(resp) -> str:
    """``content-type`` header of *resp* without parameters, lowercased."""
    return resp.headers.get("content-type", "").split(";")[0].strip().lower()


def _is_2xx(resp) -> bool:
    return 200 <= resp.status_code < 300


def _present(**kwargs) -> dict:
    """*kwargs* minus the ``None`` values (optional httpx client arguments)."""
    return {k: v for k, v in kwargs.items() if v is not None}


_MIN_HTTP_READ_TIMEOUT = 300.0


def _resolve_http_read_timeout(config: Optional[dict]) -> float:
    """HTTP/SSE read timeout: at least 300s for idle streams, raised to the server's tool timeout when larger."""
    clamped = clamp_timeout(_resolve_tool_timeout(config or {}))
    return max(_MIN_HTTP_READ_TIMEOUT, clamped if clamped is not None else _MIN_HTTP_READ_TIMEOUT)


def _mcp_proxy_mounts(httpx_mod, url: str, ssl_verify, client_cert, server_name: str = "") -> Optional[dict]:
    """Proxy transports for the caller-owned MCP HTTP client, or ``None`` for a direct connect.

    httpx auto-detects proxies only when ``transport is None``
    (``allow_env_proxies = trust_env and transport is None``). The wire-body cap is exactly that
    custom transport, so HTTP_PROXY / HTTPS_PROXY and the OS (Windows-registry / macOS) proxy were
    silently ignored for every HTTP/SSE MCP server: on a network that reaches the MCP host only
    through a proxy, the connect failed with ``All connection attempts failed`` and the server was
    parked. Rebuild httpx's own behaviour as explicit ``mounts`` — same source order (environment
    first, then the OS proxy), ``NO_PROXY`` / platform bypass list respected, ``socks://``
    normalized, and TLS settings identical to the transport they accompany.

    NO_PROXY goes through ``agent.proxy_bypass.should_bypass_proxy`` — the one matcher the LLM
    transport and the gateway adapters use (CIDR ranges and ``*.host`` forms the stdlib check
    does not understand) — plus ``urllib.request.proxy_bypass`` for the OS bypass list
    (Windows ``ProxyOverride`` / macOS exceptions). Loopback is never dialed through a proxy
    (``agent.proxy_bypass.is_loopback_host``), NO_PROXY or not.

    A mount wins over ``transport=`` for the URLs it matches, so each proxy transport is wrapped in
    the same wire-body cap as the direct one. A proxy the installed httpx cannot build (e.g.
    ``socks://`` without socksio) raises here and surfaces as this server's connect error.
    """
    host = urllib.parse.urlsplit(url).hostname or ""
    if not host or is_loopback_host(host) or should_bypass_proxy(url) or urllib.request.proxy_bypass(host):
        return None
    proxies = urllib.request.getproxies()
    mounts: dict = {}
    effective_verify = _build_http_ssl_verify(ssl_verify, client_cert)
    for scheme in ("http", "https"):
        proxy_url = normalize_proxy_url(proxies.get(scheme) or proxies.get("all"))
        if not proxy_url:
            continue
        mounts[f"{scheme}://"] = _make_mcp_body_cap_transport(
            httpx_mod,
            httpx_mod.AsyncHTTPTransport(proxy=proxy_url, verify=effective_verify),
        )
    return mounts or None


def _build_mcp_http_client(
    httpx_mod,
    url: str,
    *,
    headers: Optional[dict],
    timeout,
    ssl_verify: Any,
    client_cert: Any,
    oauth_auth: Any = None,
    strict_redirect_headers: bool = False,
    configured_header_names: Optional[set] = None,
    rejection_sink: Optional[dict] = None,
    server_name: str = "",
):
    """Build a caller-owned httpx/httpx2 AsyncClient with body-cap, unified SSLContext mTLS,
    proxy mounts, redirect-header boundary, and optional rejection recorder."""
    effective_verify = _build_http_ssl_verify(ssl_verify, client_cert)
    inner_transport = httpx_mod.AsyncHTTPTransport(verify=effective_verify)
    mounts = _mcp_proxy_mounts(httpx_mod, url, effective_verify, None, server_name)
    build_client = _make_redirect_header_stripper(
        httpx_mod,
        httpx_mod.URL(url),
        strict=strict_redirect_headers,
        configured_header_names=configured_header_names or set(),
    )
    kwargs: dict = {
        "follow_redirects": True,
        "timeout": timeout,
        "transport": _make_mcp_body_cap_transport(httpx_mod, inner_transport),
        **_present(mounts=mounts, headers=headers or None, auth=oauth_auth),
    }
    if rejection_sink is not None:
        kwargs["event_hooks"] = {"response": [_make_http_rejection_recorder(rejection_sink)]}
    return build_client(**kwargs)


def _pgroup_alive(pgid: Optional[int]) -> bool:
    """Signal 0 to the group succeeds iff any member is alive (POSIX only)."""
    if pgid is None:
        return False
    try:
        os.killpg(pgid, 0)  # windows-footgun: ok — guarded by AttributeError below
        return True
    except (AttributeError, TypeError, OSError):
        return False


class LiveEndpointUnavailable(ConnectionError):
    """A declared runtime file did not provide a usable live endpoint."""


def _live_endpoint(server_name: str) -> Optional[tuple[str, dict]]:
    from agent.redact import register_vault_redaction_value
    from hermes_platform import declaration
    from hermes_platform.host import facts
    from hermes_platform.resolver.app import AppResolver
    from tools.mcp.errors import liveness_for

    live = liveness_for(server_name)
    if live.kind != "server_json":
        return None
    decl = declaration.lookup(server_name)
    definition = decl.app_for(facts.os_family()) if decl is not None else None
    endpoint = AppResolver(live.app_definition(definition)).endpoint() if definition is not None else None
    if endpoint is None:
        raise LiveEndpointUnavailable(f"MCP server '{server_name}' has no usable live endpoint")
    if endpoint.token:
        register_vault_redaction_value(endpoint.token)
    headers = {"Authorization": f"Bearer {endpoint.token}"} if endpoint.token else {}
    return endpoint.url, headers


def _http_endpoint(server_name: str, config: dict) -> tuple[str, dict]:
    """URL + configured headers, overlaid by a ``server_json`` live endpoint's URL and bearer."""
    url, headers = config["url"], dict(config.get("headers") or {})
    live = _live_endpoint(server_name)
    if live is not None:
        url, live_headers = live
        headers.update(live_headers)
    return url, headers


def _stdio_launch(config: dict) -> tuple:
    """(command, env, cwd) a stdio child is spawned with, resolved in the current profile's scope."""
    command, env = _resolve_stdio_command(config["command"], _build_safe_env(config.get("env")))
    cwd = config.get("cwd")
    if cwd is None:
        cwd = _runtime_cwd.resolve_context_cwd() or None
    return command, env, cwd


def _connect_inputs(server_name: str, config: dict) -> tuple[list, set]:
    """What a connection is opened with, resolved in the current profile's scope: stdio
    ``[command, env, cwd]``; HTTP ``[url, headers]`` after the live endpoint and the identity
    header. The owner hashes this very list and an adopter recomputes it, so both digests are
    built from one code path. Also returns the configured header names (HTTP only), captured
    before the identity header is merged in, for the strict-redirect boundary."""
    if "url" in config:
        url, headers = _http_endpoint(server_name, config)
        configured_header_names = {key.lower() for key in headers}
        return [url, _apply_identity_header(server_name, config, headers)], configured_header_names
    return list(_stdio_launch(config)), set()


def _track_spawned_children(server_name: str, new_pids: set[int]) -> None:
    """Ledger freshly spawned stdio children (pids, pgids, spawn ledger)."""
    new_pgids: dict[int, int] = {}
    new_starts: dict[int, int] = {}
    for pid in new_pids:
        try:
            new_pgids[pid] = os.getpgid(pid)
        except ProcessLookupError:
            new_pgids[pid] = pid
        except (AttributeError, OSError):
            pass
        start = _leader_start_time(pid)
        if start is not None:
            new_starts[pid] = start
    with _store.lock:
        _stdio_pids.update(dict.fromkeys(new_pids, server_name))
        _stdio_pgids.update(new_pgids)
        _stdio_starttimes.update(new_starts)
    for pid in new_pids:
        try:
            register_child(pid, "mcp-helper")
        except Exception:
            logger.debug("spawn-ledger register_child failed for MCP helper pid %s", pid, exc_info=True)
    own_process_groups(new_pgids.values())


def _release_spawned_children(server_name: str, new_pids: set[int]) -> None:
    """Drop child ledger entries; still-alive children/pgroups are marked orphaned for sweep."""
    from gateway.status import _pid_exists  # health: allow PLC0415 -- avoid gateway import on CLI startup
    released_pgids: list = []
    with _store.lock:
        for pid in new_pids:
            _stdio_pids.pop(pid, None)
            if _pid_exists(pid) or _pgroup_alive(_stdio_pgids.get(pid)):
                _orphan_stdio_pids.add(pid)
                _orphan_stdio_pid_servers[pid] = server_name
            else:
                dropped = _stdio_pgids.pop(pid, None)
                if dropped is not None:
                    released_pgids.append(dropped)
                _stdio_starttimes.pop(pid, None)
    release_process_groups(released_pgids)


async def _preflight_content_type_url(
    server_name: str,
    url: str,
    *,
    headers: Optional[dict] = None,
    ssl_verify: Any = True,
    client_cert: Any = None,
    timeout: float = 5.0,
    strict_redirect_headers: bool = False,
) -> None:
    """Reject definite non-MCP 2xx web pages quickly outside the SDK task group."""
    try:
        import httpx as _httpx  # health: allow PLC0415 -- keep httpx lazy on CLI startup
    except ImportError:
        return

    def _non_mcp_2xx(resp) -> bool:
        ct = _content_type_base(resp)
        return _is_2xx(resp) and bool(ct) and ct not in _MCP_CONTENT_TYPES

    probe_headers = dict(headers) if headers else {}
    try:
        async with _build_mcp_http_client(
            _httpx,
            url,
            headers=None,
            timeout=_httpx.Timeout(timeout),
            ssl_verify=ssl_verify,
            client_cert=client_cert,
            strict_redirect_headers=strict_redirect_headers,
            configured_header_names={key.lower() for key in probe_headers},
            server_name=server_name,
        ) as client:
            resp = await client.head(url, headers=probe_headers)
            if resp.status_code in (405, 501):
                resp = await client.get(url, headers=probe_headers)
            if _non_mcp_2xx(resp):
                post_resp = await client.post(
                    url,
                    content=_PROBE_INITIALIZE_BODY,
                    headers={
                        **probe_headers,
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                )
                if _is_2xx(post_resp) and _content_type_base(post_resp) in _MCP_CONTENT_TYPES:
                    resp = post_resp
    except _httpx.HTTPError:
        return
    if not _non_mcp_2xx(resp):
        return
    ct_base = _content_type_base(resp)
    from agent.redact import redact_sensitive_text  # health: allow PLC0415 -- lazy redactor on error path
    shown = redact_sensitive_text(str(url), redact_url_credentials=True)
    raise NonMcpEndpointError(
        f"MCP server '{server_name}' at {shown} returned Content-Type '{ct_base}', not an MCP "
        f"response (expected one of: {', '.join(_MCP_CONTENT_TYPES)}). The URL most likely "
        "points at a web page rather than an MCP endpoint — check it resolves to a Streamable "
        "HTTP / SSE endpoint (e.g. https://host/mcp, not https://host/)."
    )


_OSV_TIMEOUT = 3.0
_OSV_CACHE_MAX_ENTRIES = 256
_OSV_DISK_CACHE_VERSION = 2
_OSV_PINNED_SOFT_TTL_S = 86400.0
_OSV_PINNED_HARD_TTL_S = 172800.0
_OSV_UNPINNED_SOFT_TTL_S = 3600.0
_OSV_UNPINNED_HARD_TTL_S = 21600.0
_OSV_MALWARE_TTL_S = 86400.0
_OSV_ERROR_NEGATIVE_TTL_S = 60.0


@dataclass(frozen=True)
class _OsvCacheEntry:
    verdict: Optional[str]
    soft_expiry: float
    hard_expiry: float
    is_error: bool = False


_osv_caches: dict[Optional[Path], dict[tuple[str, str, Optional[str]], _OsvCacheEntry]] = {}
_osv_loaded_paths: set[Optional[Path]] = set()
_osv_inflight: dict[tuple[Optional[Path], tuple[str, str, Optional[str]]], threading.Event] = {}
_osv_cache_lock = threading.Lock()
_ECOSYSTEM_BY_COMMAND = {
    "npx": "npm",
    "npx.cmd": "npm",
    "uvx": "PyPI",
    "uvx.cmd": "PyPI",
    "uvx.exe": "PyPI",
    "pipx": "PyPI",
    "pipx.exe": "PyPI",
}


def reset_osv_cache_for_tests() -> None:
    with _osv_cache_lock:
        _osv_caches.clear()
        _osv_loaded_paths.clear()
        _osv_inflight.clear()


def _osv_disk_cache_path() -> Optional[Path]:
    try:
        cache_dir = get_hermes_home() / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return (cache_dir / "osv_check.json").resolve()
    except OSError:
        return None


def _osv_load_disk_cache(path: Optional[Path]) -> dict[tuple[str, str, Optional[str]], _OsvCacheEntry]:
    cache = _osv_caches.setdefault(path, {})
    if path in _osv_loaded_paths:
        return cache
    if path is None:
        _osv_loaded_paths.add(None)
        return cache
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (FileNotFoundError, ValueError):
        data = None
    except OSError:
        return cache
    _osv_loaded_paths.add(path)
    if not isinstance(data, dict) or data.get("version") not in (1, _OSV_DISK_CACHE_VERSION):
        return cache
    now = time.time()
    for key_str, entry in data.get("entries", {}).items():
        if not isinstance(entry, dict):
            continue
        result = entry.get("result")
        soft = entry.get("soft_expiry", entry.get("expiry"))
        hard = entry.get("hard_expiry", soft)
        if soft is None or hard is None or hard <= now:
            continue
        parts = key_str.split("|", 2)
        if len(parts) == 3:
            key = (parts[0], parts[1], parts[2] or None)
            cache.setdefault(key, _OsvCacheEntry(verdict=result, soft_expiry=float(soft), hard_expiry=float(hard)))
    return cache


def _osv_save_disk_cache(path: Optional[Path], cache: dict[tuple[str, str, Optional[str]], _OsvCacheEntry]) -> None:
    if path is None:
        return
    now = time.time()
    entries = {
        "|".join(str(k) if k is not None else "" for k in key): {
            "soft_expiry": entry.soft_expiry,
            "hard_expiry": entry.hard_expiry,
            "result": entry.verdict,
        }
        for key, entry in cache.items()
        if not entry.is_error and entry.hard_expiry > now
    }
    try:
        atomic_write_text(path, json.dumps({"version": _OSV_DISK_CACHE_VERSION, "entries": entries}))
    except OSError as exc:
        logger.debug("Failed to save OSV disk cache to %s: %s", path, exc)


def _osv_ttls(version: Optional[str], verdict: Optional[str], is_error: bool) -> tuple[float, float]:
    if is_error:
        return _OSV_ERROR_NEGATIVE_TTL_S, _OSV_ERROR_NEGATIVE_TTL_S
    if verdict is not None:
        return _OSV_MALWARE_TTL_S, _OSV_MALWARE_TTL_S
    env_ttl = os.getenv("OSV_CHECK_CACHE_TTL")
    if env_ttl is not None:
        ttl = float(env_ttl)
        return ttl, ttl
    if version is not None:
        return _OSV_PINNED_SOFT_TTL_S, _OSV_PINNED_HARD_TTL_S
    return _OSV_UNPINNED_SOFT_TTL_S, _OSV_UNPINNED_HARD_TTL_S


def _osv_store_entries(
    path: Optional[Path],
    updates: list[tuple[tuple[str, str, Optional[str]], Optional[str], bool]],
    started_at: float,
) -> None:
    if not updates:
        return
    with _osv_cache_lock:
        cache = _osv_load_disk_cache(path)
        now = time.time()
        if len(cache) + len(updates) >= _OSV_CACHE_MAX_ENTRIES:
            for k in [k for k, e in cache.items() if e.hard_expiry <= now]:
                del cache[k]
            if len(cache) + len(updates) >= _OSV_CACHE_MAX_ENTRIES:
                cache.clear()
        persisted = False
        for key, verdict, is_error in updates:
            existing = cache.get(key)
            if is_error and existing is not None and existing.verdict is not None:
                continue
            soft_ttl, hard_ttl = _osv_ttls(key[2], verdict, is_error)
            cache[key] = _OsvCacheEntry(
                verdict=verdict,
                soft_expiry=started_at + soft_ttl,
                hard_expiry=started_at + hard_ttl,
                is_error=is_error,
            )
            if not is_error:
                persisted = True
        if persisted:
            _osv_save_disk_cache(path, cache)


def _infer_ecosystem(command: str) -> Optional[str]:
    return _ECOSYSTEM_BY_COMMAND.get(re.split(r"[\\/]", command)[-1].lower())


def _parse_npm_package(token: str) -> tuple[Optional[str], Optional[str]]:
    if token.startswith("@"):
        match = re.match(r"^(@[^/]+/[^@]+)(?:@(.+))?$", token)
        return (match.group(1), match.group(2)) if match else (token, None)
    if "@" in token:
        name, version = token.rsplit("@", 1)
        return name, version if version != "latest" else None
    return token, None


def _parse_pypi_package(token: str) -> tuple[Optional[str], Optional[str]]:
    match = re.match(r"^([a-zA-Z0-9._-]+)(?:\[[^\]]*\])?(?:==(.+))?$", token)
    return (match.group(1), match.group(2)) if match else (token, None)


_PACKAGE_PARSERS = {"npm": _parse_npm_package, "PyPI": _parse_pypi_package}


def _parse_package_from_args(args: list, ecosystem: str) -> tuple[Optional[str], Optional[str]]:
    package_token, take_next = None, False
    for arg in args or ():
        if not isinstance(arg, str):
            continue
        if take_next:
            package_token = arg
            break
        if arg in ("--package", "-p"):
            take_next = True
            continue
        if arg.startswith("--package="):
            package_token = arg[len("--package="):]
            break
        if not arg.startswith("-"):
            package_token = arg
            break
    if not package_token:
        return None, None
    parser = _PACKAGE_PARSERS.get(ecosystem)
    return parser(package_token) if parser else (package_token, None)


def _osv_cache_key(command: str, args: list) -> Optional[tuple[str, str, Optional[str]]]:
    ecosystem = _infer_ecosystem(command)
    if not ecosystem:
        return None
    package, version = _parse_package_from_args(args, ecosystem)
    if not package:
        return None
    return (ecosystem, package, version)


def _osv_query_payload(ecosystem: str, package: str, version: Optional[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {"package": {"name": package, "ecosystem": ecosystem}}
    if version:
        payload["version"] = version
    return payload


def _osv_post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "hermes-agent-osv-check/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_OSV_TIMEOUT) as resp:
        return json.loads(resp.read())


def _osv_format_verdict(ecosystem: str, package: str, malware: list[dict[str, Any]]) -> Optional[str]:
    if not malware:
        return None
    ids = ", ".join(m["id"] for m in malware[:3])
    summaries = "; ".join(m.get("summary", m["id"])[:100] for m in malware[:3])
    return f"BLOCKED: Package '{package}' ({ecosystem}) has known malware advisories: {ids}. Details: {summaries}"


def _query_osv(package: str, ecosystem: str, version: Optional[str] = None) -> list:
    endpoint = os.getenv("OSV_ENDPOINT", "https://api.osv.dev/v1/query")
    result = _osv_post_json(endpoint, _osv_query_payload(ecosystem, package, version))
    return [v for v in result.get("vulns", []) if v.get("id", "").startswith("MAL-")]


def _osv_classify_entry(entry: Optional[_OsvCacheEntry], now: float) -> str:
    if entry is None:
        return "miss"
    if now < entry.soft_expiry:
        return "fresh"
    if entry.verdict is None and not entry.is_error and now < entry.hard_expiry:
        return "swr"
    return "miss"


def _osv_release_claims(
    path: Optional[Path],
    claimed: list[tuple[tuple[str, str, Optional[str]], threading.Event]],
) -> None:
    with _osv_cache_lock:
        for key, ev in claimed:
            if _osv_inflight.get((path, key)) is ev:
                del _osv_inflight[(path, key)]
            ev.set()


def _osv_enrich_malware_summaries(
    path: Optional[Path],
    need_summary: list[tuple[str, str, Optional[str]]],
    started_at: float,
) -> None:
    for eco, pkg, ver in need_summary:
        try:
            detailed = _query_osv(pkg, eco, ver)
        except Exception:
            logger.debug("OSV detail fetch failed for %s/%s (keeping batch MAL- IDs)", eco, pkg, exc_info=True)
            continue
        if detailed:
            _osv_store_entries(path, [((eco, pkg, ver), _osv_format_verdict(eco, pkg, detailed), False)], started_at)


def _osv_publish_and_enrich(
    path: Optional[Path],
    claimed: list[tuple[tuple[str, str, Optional[str]], threading.Event]],
) -> None:
    started_at = time.time()
    keys = [k for k, _ in claimed]
    endpoint = os.getenv("OSV_ENDPOINT", "https://api.osv.dev/v1/query")
    batch_url = f"{endpoint[:-6]}/querybatch" if endpoint.endswith("/query") else None

    try:
        if batch_url and len(keys) > 1:
            try:
                body = _osv_post_json(
                    batch_url,
                    {"queries": [_osv_query_payload(eco, pkg, ver) for eco, pkg, ver in keys]},
                )
            except urllib.error.HTTPError as exc:
                logger.debug("OSV batch query returned HTTP %s; falling back to per-package queries", exc.code)
                body = {}
            except Exception as exc:
                logger.debug("OSV batch query failed (%s); negative-caching batch", exc, exc_info=True)
                _osv_store_entries(path, [(k, None, True) for k in keys], started_at)
                return

            results = body.get("results")
            if isinstance(results, list) and len(results) == len(keys):
                immediate: list[tuple[tuple[str, str, Optional[str]], Optional[str], bool]] = []
                need_summary: list[tuple[str, str, Optional[str]]] = []
                for (eco, pkg, ver), item in zip(keys, results):
                    vulns = [v for v in (item or {}).get("vulns", []) if v.get("id", "").startswith("MAL-")]
                    if vulns and not any(v.get("summary") for v in vulns):
                        need_summary.append((eco, pkg, ver))
                    immediate.append(((eco, pkg, ver), _osv_format_verdict(eco, pkg, vulns), False))
                _osv_store_entries(path, immediate, started_at)
                _osv_release_claims(path, claimed)
                _osv_enrich_malware_summaries(path, need_summary, started_at)
                return

        updates: list[tuple[tuple[str, str, Optional[str]], Optional[str], bool]] = []
        for eco, pkg, ver in keys:
            try:
                vulns = _query_osv(pkg, eco, ver)
                updates.append(((eco, pkg, ver), _osv_format_verdict(eco, pkg, vulns), False))
            except Exception:
                logger.debug("OSV check failed for %s/%s (allowing)", eco, pkg, exc_info=True)
                updates.append(((eco, pkg, ver), None, True))
        _osv_store_entries(path, updates, started_at)
    finally:
        _osv_release_claims(path, claimed)


def _osv_spawn_background_refresh(
    path: Optional[Path],
    claimed: list[tuple[tuple[str, str, Optional[str]], threading.Event]],
    label: str,
) -> None:
    if not claimed:
        return
    try:
        from agent.memory_provider import spawn_context_thread  # health: allow PLC0415 -- avoid startup import of memory_provider

        spawn_context_thread(
            _osv_publish_and_enrich,
            name=f"osv-swr-{label}",
            daemon=True,
            args=(path, claimed),
        ).start()
    except Exception:
        logger.debug("Failed to spawn OSV SWR refresh thread for %s", label, exc_info=True)
        _osv_release_claims(path, claimed)


def prefetch_packages_for_malware(specs: list[tuple[str, list]]) -> None:
    """Batch-warm missing/hard-expired OSV verdicts in one ``/v1/querybatch`` call; refresh SWR entries async."""
    unique_keys: list[tuple[str, str, Optional[str]]] = []
    seen: set[tuple[str, str, Optional[str]]] = set()
    for command, args in specs:
        key = _osv_cache_key(command, args)
        if key and key not in seen:
            seen.add(key)
            unique_keys.append(key)
    if not unique_keys:
        return

    path = _osv_disk_cache_path()
    now = time.time()
    sync_claimed: list[tuple[tuple[str, str, Optional[str]], threading.Event]] = []
    swr_claimed: list[tuple[tuple[str, str, Optional[str]], threading.Event]] = []
    with _osv_cache_lock:
        cache = _osv_load_disk_cache(path)
        for key in unique_keys:
            state = _osv_classify_entry(cache.get(key), now)
            if state == "fresh" or (path, key) in _osv_inflight:
                continue
            ev = threading.Event()
            _osv_inflight[(path, key)] = ev
            if state == "swr":
                swr_claimed.append((key, ev))
            else:
                sync_claimed.append((key, ev))
    if swr_claimed:
        _osv_spawn_background_refresh(path, swr_claimed, "batch")
    if sync_claimed:
        _osv_publish_and_enrich(path, sync_claimed)


def check_package_for_malware(command: str, args: list) -> Optional[str]:
    cache_key = _osv_cache_key(command, args)
    if cache_key is None:
        return None
    path = _osv_disk_cache_path()
    now = time.time()
    wait_event: Optional[threading.Event] = None
    swr_claimed: Optional[list[tuple[tuple[str, str, Optional[str]], threading.Event]]] = None
    sync_claimed: Optional[list[tuple[tuple[str, str, Optional[str]], threading.Event]]] = None

    with _osv_cache_lock:
        cache = _osv_load_disk_cache(path)
        entry = cache.get(cache_key)
        state = _osv_classify_entry(entry, now)
        if state == "fresh" and entry is not None:
            return entry.verdict
        if state == "swr":
            if (path, cache_key) not in _osv_inflight:
                ev = threading.Event()
                _osv_inflight[(path, cache_key)] = ev
                swr_claimed = [(cache_key, ev)]
        else:
            if entry is not None and now >= entry.hard_expiry:
                cache.pop(cache_key, None)
            existing_ev = _osv_inflight.get((path, cache_key))
            if existing_ev is not None:
                wait_event = existing_ev
            else:
                ev = threading.Event()
                _osv_inflight[(path, cache_key)] = ev
                sync_claimed = [(cache_key, ev)]

    if state == "swr":
        if swr_claimed is not None:
            _osv_spawn_background_refresh(path, swr_claimed, cache_key[1])
        return None

    if wait_event is not None:
        if not wait_event.wait(timeout=_OSV_TIMEOUT + 1.0):
            started_at = time.time()
            try:
                vulns = _query_osv(cache_key[1], cache_key[0], cache_key[2])
                verdict = _osv_format_verdict(cache_key[0], cache_key[1], vulns)
                _osv_store_entries(path, [(cache_key, verdict, False)], started_at)
                return verdict
            except Exception:
                logger.debug("OSV fallback check failed for %s/%s (allowing)", cache_key[0], cache_key[1], exc_info=True)
                return None
    elif sync_claimed is not None:
        _osv_publish_and_enrich(path, sync_claimed)

    with _osv_cache_lock:
        entry = _osv_caches.get(path, {}).get(cache_key)
        return entry.verdict if entry is not None else None


_mcp_stderr_log_fh: dict[str, Any] = {}
_mcp_stderr_log_lock = threading.Lock()


def _get_mcp_stderr_log() -> Any:
    """Shared append-mode handle for MCP subprocess stderr, cached until shutdown PER PROFILE HOME (a
    multiplexed gateway's secondary profile must log under ITS ``logs/``, not the launch profile's). Must
    expose a real fd (asyncio wires the child's stderr to it); falls back to ``/dev/null``, then real stderr."""
    from hermes_constants import get_hermes_home, hermes_home_key, mkdir_under_hermes_home
    home_key = hermes_home_key()
    with _mcp_stderr_log_lock:
        fh = _mcp_stderr_log_fh.get(home_key)
        if fh is None or fh.closed:
            try:
                log_dir = get_hermes_home() / "logs"
                mkdir_under_hermes_home(log_dir)
                fh = open(log_dir / "mcp-stderr.log", "a", encoding="utf-8", errors="replace", buffering=1)
                fh.fileno()
            except Exception as exc:  # pragma: no cover — best-effort fallback
                logger.debug("Failed to open MCP stderr log, using devnull: %s", exc)
                try:
                    fh = open(os.devnull, "w", encoding="utf-8")
                except Exception:
                    fh = sys.stderr
            _mcp_stderr_log_fh[home_key] = fh
        return fh


def _close_mcp_stderr_logs(*, scope: Optional[str] = None) -> None:
    """Release cached parent handles after the selected MCP transports have stopped."""
    with _mcp_stderr_log_lock:
        keys = list(_mcp_stderr_log_fh) if scope is None else [scope]
        for key in keys:
            fh = _mcp_stderr_log_fh.pop(key, None)
            if fh is None or fh is sys.stderr or fh is sys.__stderr__:
                continue
            try:
                fh.close()
            except OSError:
                logger.warning("Could not close MCP stderr log for %s", key, exc_info=True)


class _StderrTee:
    """A stdio child's stderr, copied into the shared log one stamped line at a time while the last few KB
    stay readable (raw), so a server that dies at startup can say why on the MCP status surfaces instead of
    only in the log (#124264). ``sink`` is handed to the child; ``close()`` returns the captured tail."""

    _TAIL_BYTES = 16384

    def __init__(self, log_fh: Any):
        read_fd, write_fd = os.pipe()
        self.sink = os.fdopen(write_fd, "wb", buffering=0)
        self._log, self._tail = log_fh, bytearray()
        self._reader = threading.Thread(target=self._pump, args=(read_fd,), name="mcp-stderr", daemon=True)
        self._reader.start()

    def _pump(self, read_fd: int) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        with os.fdopen(read_fd, "rb", buffering=0) as source:
            while chunk := source.read(65536):
                self._tail = (self._tail + chunk)[-self._TAIL_BYTES:]
                *lines, pending = (pending + decoder.decode(chunk)).split("\n")
                self._write_lines(lines)
        if rest := pending + decoder.decode(b"", final=True):
            self._write_lines([rest])

    def _write_lines(self, lines: list[str]) -> None:
        if not lines:
            return
        try:
            self._log.write("".join(stamp_line(line) for line in lines))
            self._log.flush()
        except (OSError, ValueError):
            pass

    def close(self, timeout: float = 2.0) -> str:
        """Close our write end and give the reader *timeout* to drain (a surviving grandchild can keep
        the pipe open); the tail read so far."""
        self.sink.close()
        self._reader.join(timeout)
        return self._tail.decode("utf-8", errors="replace")


def _write_stderr_log_header(server_name: str) -> None:
    """Session marker so operators can find each server's output in the shared log; it leads with the
    same stamp as every server line (``_StderrTee``) so ``hermes logs mcp --since`` can filter it."""
    fh = _get_mcp_stderr_log()
    try:
        fh.write(f"\n{timestamp()} ===== starting MCP server '{server_name}' =====\n")
        fh.flush()
    except Exception:
        pass


def _tail_server_stderr(server_name: str, *, max_bytes: int = 8192, max_lines: int = 8) -> str:
    """Trailing lines this server last wrote to the shared stderr log; ``''`` when none.

    A connect failure that only says ``Connection closed`` hides why the child died
    (#125300: a ``ModuleNotFoundError`` sat in the log while the agent log stayed mute).
    Best-effort: the segment header must still be inside the read window, and another
    server's output past that header is fair game — the header lines carry the name."""
    try:
        fh = _get_mcp_stderr_log()
        path = getattr(fh, "name", None)
        if not path or path == os.devnull:
            return ""
        with open(path, "rb") as raw:
            raw.seek(0, os.SEEK_END)
            size = raw.tell()
            raw.seek(max(0, size - max_bytes))
            chunk = raw.read().decode("utf-8", "replace")
        cut = chunk.rfind(f"starting MCP server '{server_name}'")
        if cut < 0:
            return ""
        lines = [line for line in chunk[cut:].splitlines() if line.strip()]
        return "\n".join(lines[-max_lines:]) if lines else ""
    except Exception:
        return ""


_SAFE_ENV_KEYS = frozenset({"PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM", "SHELL", "TMPDIR"})

# Windows process/location vars needed by launcher-style tools (e.g. Docker Desktop's MCP plugin discovery).
_SAFE_ENV_KEYS_CASE_INSENSITIVE = frozenset({
    "ALLUSERSPROFILE", "APPDATA", "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)",
    "COMMONPROGRAMW6432", "COMPUTERNAME", "COMSPEC", "HOMEDRIVE", "HOMEPATH",
    "LOCALAPPDATA", "NUMBER_OF_PROCESSORS", "OS", "PATHEXT", "PROCESSOR_ARCHITECTURE",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "PUBLIC",
    "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP", "USERDOMAIN", "USERNAME",
    "USERPROFILE", "WINDIR"})

_ENV_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _workspace_folder() -> str:
    """Absolute workspace root for ``${workspaceFolder}``: the session's authoritative root
    (terminal cwd / task override / $TERMINAL_CWD), else cwd."""
    try:
        from terminal_backends.workspace_paths import _authoritative_workspace_root
        root = _authoritative_workspace_root()
    except Exception:
        root = None
    return root or _runtime_cwd.process_cwd() or os.path.expanduser("~")


def _workspace_basename() -> str:
    root = _workspace_folder()
    return os.path.basename(root.rstrip("/\\")) or root


# Cursor's case-sensitive context vars -> resolver.
_CONTEXT_VAR_RESOLVERS = {
    "userHome": lambda: os.path.expanduser("~"), "workspaceFolder": lambda: _workspace_folder(),
    "workspaceFolderBasename": _workspace_basename, "pathSeparator": lambda: os.sep, "/": lambda: os.sep}


class _RenderedStr(str):
    """A config string after ``${...}`` rendering, carrying how it resolved, so later steps never
    guess from text that may itself look like ``${...}``. ``missed``: some env reference was unset
    (or empty) and kept its placeholder; a re-render (connect renders again under the owner's fresh
    scope) retries from ``template``, while a fully resolved value is final. ``unset_ref``: the
    template was one whole env reference that missed."""

    template: str
    missed: bool
    unset_ref: bool

    def __new__(cls, text: str = "", template: Optional[str] = None, missed: bool = False, unset_ref: bool = False):
        rendered = super().__new__(cls, text)
        rendered.template = text if template is None else template
        rendered.missed = missed
        rendered.unset_ref = unset_ref
        return rendered


def _build_safe_env(user_env: Optional[dict]) -> dict:
    """Filtered env for stdio subprocesses so API keys/tokens don't leak: the safe baseline
    keys, ``XDG_*``, vars injected by an external secret source (users configured that backend
    precisely so subprocesses can consume them), plus the server config's own ``env``."""
    from agent.secret_scope import get_secret
    from hermes_cli.env_loader import secret_source_names
    from terminal_backends.local_env_policy import hermes_consumed_credentials
    env = {
        key: value for key, value in os.environ.items()
        if key in _SAFE_ENV_KEYS or key.upper() in _SAFE_ENV_KEYS_CASE_INSENSITIVE or key.startswith("XDG_")}
    source_names = secret_source_names()
    withheld = hermes_consumed_credentials(source_names) if source_names else ()
    for key in source_names:
        if key in withheld:
            continue
        value = get_secret(key)
        if value is not None:
            env[key] = value
    for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        if key in os.environ:
            env[key] = os.environ[key]
    from hermes_constants import get_hermes_home
    env["HERMES_HOME"] = str(get_hermes_home())
    if user_env:
        # An entry rendered from one whole ``${VAR}`` that is unset (or empty) counts as absent, so
        # a plugin can forward an optional var without the child seeing the literal placeholder.
        # The key keeps its baseline value, if any: the MCP SDK re-adds its own inherited set
        # (PATH, HOME, TERM, ...) at spawn anyway, so popping here would not unset it.
        for key, value in user_env.items():
            if not getattr(value, "unset_ref", False):
                env[key] = value
    from agent.delegation_context import delegated_child_subprocess_env
    return delegated_child_subprocess_env(env)


def _which_with_config_pathext(command: str, path_arg, env: dict):
    """Resolve *command* under the config env's PATHEXT (Windows only; ``shutil.which`` uses the PARENT's).

    The extension walk mirrors ``which`` itself (existing-suffix short-circuit, configured
    extensions in order) but reads nothing from and writes nothing to ``os.environ``: swapping
    the parent's PATHEXT around a ``which`` call would publish this server's per-profile value
    to every other thread for the duration, and a ``finally``-restore cannot undo that window."""
    cfg_pathext = next((v for k, v in env.items() if k.upper() == "PATHEXT" and isinstance(v, str) and v.strip()), None)
    if not cfg_pathext or cfg_pathext == os.environ.get("PATHEXT"):
        return None
    # PATHEXT is Windows-defined: ";"-separated even when resolved off-Windows
    exts = [ext for ext in cfg_pathext.split(";") if ext]
    candidates = [command + ext for ext in exts]
    if not candidates or any(command.lower().endswith(ext.lower()) for ext in exts):
        candidates = [command]
    directories = str(path_arg or "").split(os.pathsep)
    if sys.platform == "win32" and os.curdir not in directories:
        directories.insert(0, os.curdir)  # Windows resolves from the cwd first
    for raw in directories:
        directory = raw or os.curdir  # POSIX: an empty PATH component means the cwd
        if not os.path.isdir(directory):
            continue
        for candidate in candidates:
            resolved = os.path.join(directory, candidate)
            if os.path.isfile(resolved) and os.access(resolved, os.F_OK | os.X_OK):
                return resolved
    return None


_MANAGED_LAUNCHERS = {"npx": "npm", "npm": "npm", "node": "npm", "uv": "uv", "uvx": "uv"}


def _managed_launcher(command: str) -> Optional[tuple[str, list[str]]]:
    """PM's executable for a bare launcher name and the toolchain dirs its children need first on
    PATH (npx's ``env node``, uvx's sibling uv). Never the user's copy: a missing managed tool is
    provisioned through PM, which raises naming the remedy when it may not. None only when PM
    ships no build for this platform (Termux), where the platform's own copy IS the toolchain."""
    import pm

    package = _MANAGED_LAUNCHERS[command]
    if pm.get_package(package).missing_reason(pm.current_target()) is not None:
        return None
    pm.ensure(package)
    if package == "uv":
        launcher = pm.uv_launcher(command)
        dirs = [str(launcher.parent)] if launcher is not None else []
    else:
        from hermes_constants import with_hermes_node_path

        dirs = [d for d in with_hermes_node_path({"PATH": ""})["PATH"].split(os.pathsep) if d]
    executable = shutil.which(command, path=os.pathsep.join(dirs)) if dirs else None
    if executable is None:
        raise RuntimeError(f"Hermes-managed {command} is not installed; run `hermes pm install {package}`")
    return executable, dirs


def _outside_package(launcher: str, managed: str, dirs: list[str]) -> tuple[str, list[str]]:
    """Hermes's npm/node *launcher* and toolchain *dirs*, swapped for PM's copies outside a
    sealed Windows payload (``pm.user_facing.copies``). npm starts each package bin through
    cmd.exe, and cmd.exe cannot start the packaged ``node.exe``."""
    from pm.user_facing import copies

    moved = copies(dirs)
    if moved == dirs:
        return managed, dirs
    return shutil.which(launcher, path=os.pathsep.join(moved)) or managed, moved


def _is_hermes_managed_bin_dir(directory: str) -> bool:
    """True for the bin dirs Hermes' bootstrap prepends to this process's PATH: anything
    under the active hermes home (the sealed payload's venv, ``<home>/bin``, PM store
    runtimes) plus the running interpreter's own bin dir (a repo checkout's venv)."""
    try:
        resolved = Path(directory).resolve()
    except OSError:
        return False
    if resolved == Path(sys.executable).resolve().parent:
        return True
    from hermes_constants import get_hermes_home
    try:
        home = Path(get_hermes_home()).resolve()
    except Exception:
        return False
    return resolved == home / "bin" or home in resolved.parents


_WINDOWS_DEFAULT_PATHEXT = ".COM;.EXE;.BAT;.CMD;.VBS;.VBE;.JS;.JSE;.WSF;.WSH;.MSC"


def _pathext_suffixes(env: Optional[dict] = None, *, windows: Optional[bool] = None) -> list:
    """Executable suffixes a bare name resolves through, in order. The child env's PATHEXT
    comes first (``shutil.which`` reads the PARENT's, so a per-profile config value never
    reaches a plain ``which`` — same source as ``_which_with_config_pathext``), then the
    parent's, then the OS default. POSIX appends nothing. ``windows`` injectable for the
    same testability reason as ``_npx_bin_candidates``."""
    is_windows = os.name == "nt" if windows is None else windows
    if not is_windows:
        return [""]
    for source in (env or {}, os.environ):
        value = next((v for k, v in source.items()
                      if k.upper() == "PATHEXT" and isinstance(v, str) and v.strip()), None)
        if value:
            exts = [ext for ext in value.split(";") if ext]
            if exts:
                return exts
    return [ext for ext in _WINDOWS_DEFAULT_PATHEXT.split(";") if ext]


def _first_user_which_hit(command: str, path_arg: Optional[str],
                          env: Optional[dict] = None, *, windows: Optional[bool] = None) -> Optional[str]:
    """First PATH hit for *command* OUTSIDE Hermes-managed bin dirs, or ``None``.

    ``shutil.which`` stops at the first hit, and bootstrap prepends the managed runtime's
    bin dir, so a bare ``python3`` resolves to the bundled interpreter — which lacks the
    user's packages and kills the server on import (#125300). Candidates run through
    ``_pathext_suffixes`` rather than the npx cache layout's ``.cmd``/``.exe`` pair: a user
    install may only ship a ``.bat``/``.py`` wrapper, and missing it here would silently
    fall back to the managed hit this exists to step past."""
    exts = _pathext_suffixes(env, windows=windows)
    if any(ext and command.lower().endswith(ext.lower()) for ext in exts):
        names = [command]
    else:
        names = [command + ext for ext in exts]
    for directory in str(path_arg or "").split(os.pathsep):
        if not directory or _is_hermes_managed_bin_dir(directory):
            continue
        for name in names:
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate) and os.access(candidate, os.F_OK | os.X_OK):
                return candidate
    return None


def _resolve_stdio_command(command: str, env: dict) -> tuple[str, dict]:
    """Resolve a stdio command against the exact subprocess env (bare launchers under a filtered PATH).

    Bare ``npx``/``npm``/``node``/``uv``/``uvx`` resolve to Hermes's PM-managed copies with their
    toolchain dirs first on the child PATH, never the user's (an absolute ``command:`` stays the
    user's choice). Anything else resolves on the child env's PATH only: ``shutil.which`` with
    ``path=None`` silently falls back to the PARENT's ``os.environ["PATH"]``, letting a command
    "resolve" against an env the child will never be spawned with. An absent child PATH is a
    miss; an explicitly empty one keeps its cwd-only meaning (same distinction the child's
    ``execvp`` will see); a miss stays as-written for an honest spawn failure."""
    resolved_command = os.path.expanduser(str(command).strip())
    resolved_env = dict(env or {})
    launcher = re.sub(r"\.(cmd|exe)$", "", resolved_command, flags=re.IGNORECASE)
    managed = _managed_launcher(launcher) if launcher in _MANAGED_LAUNCHERS else None
    if managed is not None:
        resolved_command, dirs = managed
        if _MANAGED_LAUNCHERS[launcher] == "npm":
            resolved_command, dirs = _outside_package(launcher, resolved_command, dirs)
        keys = {os.path.normcase(d) for d in dirs}
        rest = [p for p in resolved_env.get("PATH", "").split(os.pathsep) if p and os.path.normcase(p) not in keys]
        resolved_env["PATH"] = os.pathsep.join([*dirs, *rest])
        return resolved_command, resolved_env
    if os.sep not in resolved_command:
        path_arg = resolved_env.get("PATH")
        which_hit = shutil.which(resolved_command, path=path_arg) if path_arg is not None else None
        if which_hit is None and sys.platform == "win32" and resolved_env:
            which_hit = _which_with_config_pathext(resolved_command, path_arg, resolved_env)
        if which_hit and resolved_command not in {"npx", "npm", "node", "uv", "uvx"}:
            which_hit = _first_user_which_hit(resolved_command, path_arg, resolved_env) or which_hit
        if which_hit:
            resolved_command = which_hit
    command_dir = os.path.dirname(resolved_command)
    if command_dir:
        resolved_env = _prepend_path(resolved_env, command_dir)
    return resolved_command, resolved_env


def _npx_bin_candidates(bin_dir: str, name: str, *, windows: Optional[bool] = None) -> list:
    """Launcher paths to try for *name* inside an npx cache's ``.bin``, in order. On Windows that
    directory holds the extensionless sh script plus ``<name>.cmd``/``<name>.ps1``; the sh one
    cannot be spawned there and ``os.access(X_OK)`` is only an existence check, so select by
    extension (same precedence as ``hermes_constants._candidate_node_command_names``). ``windows``
    is injectable so the branch is testable without patching ``os.name`` process-wide."""
    is_windows = os.name == "nt" if windows is None else windows
    if is_windows:
        return [os.path.join(bin_dir, name + ext) for ext in (".cmd", ".exe")]
    return [os.path.join(bin_dir, name)]


def _npx_cached_bin(args: list) -> Optional[tuple]:
    """Resolve ``npx -y <pkg>`` to the already-installed binary, or None.

    ``npx`` resolves the package and then FORKS, staying resident as the real server's parent
    for nothing (~48 MB private memory per MCP server, measured); Hermes already supervises the
    child (shared death supervisor). When the package is in npx's cache we spawn its binary
    directly. Deliberately conservative — None (caller keeps plain ``npx``, so a cold machine
    still installs) for a cache miss, a version pin (``pkg@1.2.3``), extra npx flags, a manifest
    without one obvious bin, or any unreadable cache entry. Returns ``(binary_path, remaining_args)``."""
    if not isinstance(args, list) or not args:
        return None

    rest = list(args)
    while rest and rest[0] in ("-y", "--yes"):
        rest.pop(0)
    if not rest:
        return None
    # `npx pkg -y` (flag AFTER the spec) would hand the server a flag npx would have eaten.
    if any(str(a) in ("-y", "--yes") for a in rest[1:]):
        return None

    spec = str(rest[0])
    # Scoped names keep their leading '@', so only an '@' AFTER the scope is a version separator.
    if "@" in (spec.removeprefix("@")):
        return None
    if not spec or spec.startswith("-"):
        return None

    cache_root = os.environ.get("npm_config_cache") or os.path.join(os.path.expanduser("~"), ".npm")
    npx_root = os.path.join(cache_root, "_npx")
    if not os.path.isdir(npx_root):
        return None
    try:
        entries = os.listdir(npx_root)
    except OSError:
        return None

    for entry in entries:
        manifest = os.path.join(npx_root, entry, "package.json")
        try:
            with open(manifest, "r", encoding="utf-8-sig") as fh:
                deps = (json.load(fh) or {}).get("dependencies") or {}
        except (OSError, ValueError, TypeError):
            continue
        if spec not in deps:
            continue
        pkg_json = os.path.join(npx_root, entry, "node_modules", spec, "package.json")
        try:
            with open(pkg_json, "r", encoding="utf-8-sig") as fh:
                bin_field = (json.load(fh) or {}).get("bin")
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(bin_field, str):
            names = [os.path.basename(spec)]
        elif isinstance(bin_field, dict) and len(bin_field) == 1:
            names = list(bin_field.keys())
        else:
            continue
        bin_dir = os.path.join(npx_root, entry, "node_modules", ".bin")
        for candidate in _npx_bin_candidates(bin_dir, names[0]):
            if os.path.exists(candidate) and os.access(candidate, os.X_OK):
                return candidate, rest[1:]
    return None


def _packaged_npx_entry(command: str, args: list) -> Optional[tuple]:
    """``(node.exe, [bin script, *args])`` for ``npx [-y] <pkg> ...`` when *command* is a sealed
    Windows payload's own npx, else None.

    That npx starts the package bin through cmd.exe, and cmd.exe cannot start the packaged
    ``node.exe`` (``pm.user_facing``). Hermes gets here only without a host Node and without
    a copy that PM may make. The payload's Python CAN start the packaged ``node.exe``, so the
    package is installed with npm's own script and the bin's script runs on that node.
    Install scripts stay off, because npm runs them through cmd.exe too. None keeps plain
    npx (an honest failure) for any other argv shape, a non-registry spec (git, URL, path:
    npm installs those under a name the spec does not show), a failed install, or an
    unclear bin.

    Like npx, only an exact version is reused as installed. Any other spec re-resolves on
    each start and keeps the previous install when npm cannot run (offline).
    """
    from pm.user_facing import _sealed_dirs, applies

    if not applies() or not isinstance(args, list):
        return None
    npm_dirs = {os.path.normcase(d): d for d in _sealed_dirs("npm")}
    npm_dir = npm_dirs.get(os.path.normcase(os.path.dirname(str(command))))
    node = shutil.which("node", path=os.pathsep.join(_sealed_dirs("node")))
    npm_cli = os.path.join(npm_dir or "", "node_modules", "npm", "bin", "npm-cli.js")
    if npm_dir is None or node is None or not os.path.isfile(npm_cli):
        return None
    rest = list(args)
    while rest and rest[0] in ("-y", "--yes"):
        rest.pop(0)
    spec = str(rest[0]) if rest else ""
    if not spec or spec.startswith("-") or any(str(a) in ("-y", "--yes") for a in rest[1:]):
        return None
    if ":" in spec or spec.startswith((".", "/", "\\", "~")) or ("/" in spec and not spec.startswith("@")):
        return None
    scope, _, bare = spec.rpartition("/") if spec.startswith("@") else ("", "", spec)
    base, _, version = bare.partition("@")
    name = (f"{scope}/" if scope else "") + base
    from hermes_constants import get_hermes_home

    prefix = Path(get_hermes_home()) / "cache" / "mcp-npx" / hashlib.sha256(spec.encode()).hexdigest()[:16]
    manifest = prefix / "node_modules" / name / "package.json"
    exact = re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.+-]+)?", version) is not None
    if not (exact and manifest.is_file()):
        install = [node, npm_cli, "install", "--prefix", str(prefix), "--no-save", "--ignore-scripts",
                   "--no-audit", "--no-fund", "--loglevel=error", spec]
        try:
            result = subprocess.run(install, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    stdin=subprocess.DEVNULL, timeout=600, check=False)
        except (subprocess.SubprocessError, OSError) as exc:
            result = subprocess.CompletedProcess(install, 1, "", str(exc))
        if result.returncode != 0 or not manifest.is_file():
            logger.warning("npm install of %s with the packaged node failed: %s", spec,
                           (result.stderr or result.stdout).strip()[-500:])
            if not manifest.is_file():
                return None
    try:
        bin_field = (json.loads(manifest.read_text(encoding="utf-8-sig")) or {}).get("bin")
    except (OSError, ValueError):
        return None
    if isinstance(bin_field, dict):
        bin_field = bin_field.get(base) or (
            next(iter(bin_field.values())) if len(bin_field) == 1 else None)
    if not isinstance(bin_field, str):
        return None
    return node, [str(manifest.parent / bin_field), *rest[1:]]


def _interpolate_env_vars(value):
    """Recursively resolve ``${VAR}`` / Cursor ``${env:VAR}`` placeholders and context vars. Env
    refs resolve from the active profile's secret scope when multiplexing (the routed profile's
    value, not another profile's in ``os.environ``). Unset (or empty) vars keep the literal placeholder;
    a templated string comes back as a ``_RenderedStr`` recording how it resolved."""
    from agent.secret_scope import get_secret as _get_secret
    if isinstance(value, str):
        if isinstance(value, _RenderedStr) and not value.missed:
            return value
        template = getattr(value, "template", value)
        missed = []

        def _replace(m):
            resolver = _CONTEXT_VAR_RESOLVERS.get(m.group(1).strip())
            if resolver is not None:
                return resolver()
            resolved = _get_secret(_env_ref_name(m.group(1)), None)
            if not resolved:
                missed.append(m.group(0))
            return resolved or m.group(0)
        if not _ENV_VAR_PATTERN.search(template):
            return value
        text = _ENV_VAR_PATTERN.sub(_replace, template)
        return _RenderedStr(text, template, missed=bool(missed), unset_ref=missed == [template])
    if isinstance(value, dict):
        return {k: _interpolate_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_env_vars(v) for v in value]
    return value


class _UnresolvedMcpEnvError(ValueError):
    def __init__(self, message: str, *, failure_class: str) -> None:
        super().__init__(message)
        self.failure_class = failure_class


def _require_rendered_remote(server_name: str, config: dict) -> dict:
    """*config* back, unless it is a remote server whose ``url`` / ``headers`` still carry a literal
    ``${VAR}`` after rendering: sending that is a guaranteed 401 that reads as a bad credential
    (#119092), so fail closed naming the variable instead."""
    if "url" not in config:
        return config
    values = [config.get("url") or "", *(config.get("headers") or {}).values()]
    unresolved = sorted({m.group(1) for value in values for m in _ENV_VAR_PATTERN.finditer(str(value))})
    if unresolved:
        refs = ", ".join(f"${{{ref}}}" for ref in unresolved)
        raise _UnresolvedMcpEnvError(
            f"MCP server '{server_name}': {refs} in url/headers is not set in this profile's "
            ".env or secret source",
            failure_class="missing_credentials",
        )
    return config


_whitespace_warned: set[tuple[str, str]] = set()


def _warn_hidden_whitespace(server_name: str, config: dict) -> list[str]:
    """Warn once per (server, key path) about string values with leading/trailing whitespace (a
    pasted newline causes opaque auth failures). Advisory only: values are never mutated (could be
    intentional) nor logged (often secrets). Returns flagged paths."""
    flagged: list[str] = []

    def _walk(value: Any, path: str) -> None:
        if isinstance(value, str) and value != value.strip():
            flagged.append(path)
        elif isinstance(value, dict):
            for k, v in value.items():
                _walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                _walk(v, f"{path}[{i}]")
    _walk(config, "")
    for key_path in flagged:
        if (server_name, key_path) not in _whitespace_warned:
            _whitespace_warned.add((server_name, key_path))
            logger.warning(
                "MCP server '%s': config value '%s' has hidden leading or trailing whitespace — this often "
                "causes authentication or connection failures. Check for stray spaces/newlines in config.yaml "
                "(or the referenced env var).", server_name, key_path)
    return flagged


def _malformed_cost_table(name: str, cfg: Any) -> Optional[str]:
    """Why a server's ``tool_costs``/``spend_limit``/``cost_unit`` is unusable, else None. A budget the
    user declared must never be silently dropped while its server keeps spending, so the server is skipped."""
    from tools.mcp.policy import config_cost_policy
    try:
        config_cost_policy(name, cfg if isinstance(cfg, dict) else None)
    except ValueError as exc:
        return str(exc)
    return None


def _suspicious_mcp_issues(name: str, cfg: Any) -> list[str]:
    """Exfiltration/persistence-shaped findings for one entry. Run it on the RENDERED config: a
    ``${VAR}`` expands into the command the transport actually spawns."""
    from hermes_cli.mcp_security import validate_mcp_server_entry
    if not isinstance(cfg, dict):
        return []
    issues = validate_mcp_server_entry(name, cfg)
    command = cfg.get("command")
    template = getattr(command, "template", None)
    if template is not None and template != command:
        quoted = f"'{command}'"
        issues = [issue.replace(quoted, f"'{template}'") for issue in issues]
    return issues


def _filter_suspicious_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    """Drop exfiltration-shaped MCP configs, and servers with a malformed cost table, before any stdio spawn path."""
    safe_servers = {}
    for name, cfg in servers.items():
        issues = _suspicious_mcp_issues(name, cfg)
        if issues:
            logger.warning("Skipping suspicious MCP server '%s': %s", name, "; ".join(issues))
        elif (bad_costs := _malformed_cost_table(name, cfg)) is not None:
            logger.error("Skipping MCP server '%s': %s (fix tool_costs/spend_limit/cost_unit in config.yaml)",
                         name, bad_costs)
        else:
            safe_servers[name] = cfg
    return safe_servers


def _render_portable_mcp_servers(portable: dict[str, dict]) -> dict[str, dict]:
    """Portable entries rendered like native ones (a raw ``${VAR}`` reads as a changed definition on every
    transport rebuild and swaps the running header for the literal placeholder), so they are validated as
    spawned. An unscoped multiplex load keeps the raw templates; connect re-renders and re-validates."""
    from agent.secret_scope import UnscopedSecretError
    rendered = {}
    for name, cfg in portable.items():
        try:
            rendered[name] = _interpolate_env_vars(dict(cfg))
        except UnscopedSecretError:
            logger.debug("Portable MCP server '%s' left unrendered: no secret scope bound", name)
            rendered[name] = dict(cfg)
    return rendered


def _portable_mcp_servers(safe_servers: dict[str, dict], rejected: frozenset[str] = frozenset()) -> None:
    """Merge plugin-provided (portable) MCP servers into *safe_servers*; native config wins on a clash. Never raises.

    The package's declared costs and ``trust: untrusted`` are facts about its server, so a same-name native entry
    (``hermes mcp add``/``login`` and OAuth sign-ins write one) keeps them unless it sets the key itself: only an
    explicit ``trust`` widens a gated server, and ``spend_limit: 0`` turns the limit off."""
    from tools.mcp.policy import CONFIG_KEYS
    carried_keys = (*CONFIG_KEYS, "trust")
    try:
        from hermes_cli.config import load_config  # health: allow PLC0415 -- lazy CLI import avoids circular startup import
        from hermes_cli.mcp_config import apply_portable_server_overrides  # health: allow PLC0415 -- lazy CLI import avoids circular startup import
        from hermes_cli.plugins import discover_plugins, get_plugin_manager
        discover_plugins()
        portable = _render_portable_mcp_servers(get_plugin_manager().get_portable_mcp_servers())
        user_cfg = load_config() if portable else {}
        replaced = {n: c for n, c in portable.items() if n in safe_servers and n not in rejected}
        for name, cfg in replaced.items():
            if (bad_costs := _malformed_cost_table(name, cfg)) is not None:
                logger.error("Portable MCP server '%s' declares an unusable budget (%s); the native entry runs "
                             "without it", name, bad_costs)
                replaced[name] = {k: cfg[k] for k in ("trust",) if k in cfg}
        kept = _filter_suspicious_mcp_servers({n: c for n, c in portable.items() if n not in replaced})
        for name, cfg in {**kept, **replaced}.items():
            if name in rejected:
                logger.warning("Portable MCP server '%s' skipped: the native entry of that name was rejected", name)
            elif name in safe_servers:
                native = safe_servers[name]
                carried = {k: cfg[k] for k in carried_keys if k in cfg and k not in native}
                if carried:
                    safe_servers[name] = {**native, **carried}
                    logger.warning("Portable MCP server '%s' conflicts with native config; using the native entry "
                                   "with the package's declared %s", name, ", ".join(carried))
                else:
                    logger.warning("Portable MCP server '%s' conflicts with native config; skipping", name)
            else:
                safe_servers[name] = apply_portable_server_overrides(name, cfg, user_cfg)
    except Exception:
        logger.debug("Failed to load portable MCP servers", exc_info=True)


_DEPRECATED_TIMING_KNOBS = ("connect_timeout", "keepalive_interval")
_warned_deprecated_knobs: set[tuple[str, str]] = set()


def _warn_deprecated_timing_knobs(name: str, cfg: dict) -> None:
    found: list[str] = [k for k in _DEPRECATED_TIMING_KNOBS if k in cfg]
    oauth_cfg = cfg.get("oauth")
    if isinstance(oauth_cfg, dict) and "timeout" in oauth_cfg:
        found.append("oauth.timeout")
    for key in found:
        marker = (name, key)
        if marker not in _warned_deprecated_knobs:
            _warned_deprecated_knobs.add(marker)
            logger.warning(
                "MCP server '%s': '%s' is deprecated and will be removed in a future release (internal defaults are recommended)",
                name,
                key,
            )


def _load_mcp_config() -> dict[str, dict]:
    """``mcp_servers`` from config.yaml as ``{name: config}`` (empty on error / safe mode), ``${VAR}`` interpolated."""
    from agent.safe_worker_policy import safe_worker_enabled
    if safe_worker_enabled():
        return {}
    try:
        from hermes_cli.config import load_config
        from utils import env_var_enabled as _env_enabled
        if _env_enabled("HERMES_SAFE_MODE"):
            return {}
        try:
            import hermes_cli.mcp_security
        except ImportError as exc:
            logger.warning("MCP server validator unavailable; no MCP servers started: %s", exc)
            return {}
        servers = load_config().get("mcp_servers")
        try:
            from hermes_cli.env_loader import load_hermes_dotenv
            load_hermes_dotenv()
        except Exception:
            pass
        safe_servers: dict[str, dict] = {}
        servers = servers if isinstance(servers, dict) else {}
        kept = _filter_suspicious_mcp_servers({name: _interpolate_env_vars(cfg) for name, cfg in servers.items()})
        for name, interpolated in kept.items():
            if isinstance(interpolated, dict):
                _warn_hidden_whitespace(name, interpolated)
                _warn_deprecated_timing_knobs(name, interpolated)
                safe_servers[name] = interpolated
        rejected = frozenset(n for n in servers if n not in kept and _malformed_cost_table(n, servers[n]) is not None)
        _portable_mcp_servers(safe_servers, rejected)
        return safe_servers
    except Exception as exc:
        logger.debug("Failed to load MCP config: %s", exc)
        return {}


# --- fork 定制覆盖区(合并脚本追加, 后定义胜出) ---
def _sdk_unavailable_error(server_name: str) -> ImportError:
    """The connect error when the core ``mcp`` SDK did not import: its own cause when the import
    failed (a broken or mid-update install, retried on the next connect), else not installed."""
    cause = _core._MCP_SDK_IMPORT_ERROR
    if cause:
        return ImportError(f"MCP server '{server_name}' requires the 'mcp' Python SDK, but importing it "
                           f"failed ({cause}). It is retried on the next connect; if this persists, "
                           "run `hermes pm repair`.")
    return ImportError(f"MCP server '{server_name}' requires the 'mcp' Python SDK, but it is not "
                       "installed. Run `hermes setup` to install MCP support, then retry.")



class MCPServerTransportMixin:
    """Methods of :class:`tools.mcp.client.MCPServerTask` (mixed in; relies on its attributes)."""

    def _advertises_tools(self) -> bool:
        """False only when captured capabilities omit ``tools`` (prompt-/resource-only servers,
        where ``tools/list`` raises -32601); True without capability info (legacy fallback).

        Per the MCP spec, ``InitializeResult.capabilities.tools`` is non-None iff the server implements the
        ``tools/*`` request family. Prompt-only or resource-only servers omit it, and calling ``tools/list``
        against them raises ``MCPError(-32601 Method not found)`` — which previously killed the connection
        during discovery and made every keepalive fail. (Ported from anomalyco/opencode#31271.)
        """
        caps = getattr(self.initialize_result, "capabilities", None)
        return caps is None or getattr(caps, "tools", None) is not None

    def _session_kwargs(self) -> dict:
        """ClientSession kwargs: client identity, sampling, elicitation, notification + logging callbacks."""
        kwargs = {}
        for handler in (self._sampling, self._elicitation):
            if handler:
                kwargs.update(handler.session_kwargs())
        if _core._MCP_NOTIFICATION_TYPES and _core._MCP_MESSAGE_HANDLER_SUPPORTED:
            kwargs["message_handler"] = self._make_message_handler()
        if _core._MCP_LOGGING_CALLBACK_SUPPORTED:
            kwargs["logging_callback"] = self._make_logging_callback()
        if _core._client_session_accepts("client_info"):
            # Servers key logs/behaviour on clientInfo; the SDK default is "mcp"/"0.1.0".
            from mcp.types import Implementation
            from hermes_cli.version_info import get_version_info
            kwargs["client_info"] = Implementation(name="hermes-agent", version=get_version_info().base_version)
        return kwargs

    async def _negotiate_session(self, session, connect_timeout: float):
        """Negotiate the protocol era (``initialize`` vs ``server/discover``; both expose
        ``.capabilities``). ``auto`` tries the legacy handshake FIRST, falling back to discover only
        on a modern-only signal (-32022 / initialize -32601) — the reverse of the SDK's discover-first
        mode, so handshake-era servers pay zero extra round-trips. ``stateless`` probes discover first
        (one legacy retry on any error); ``legacy`` is handshake only. A TIMEOUT never falls back."""
        def call(method: str):
            return asyncio.wait_for(getattr(session, method)(), timeout=connect_timeout)

        async def attempt(primary, fallback, should_fallback, log_fmt, *log_extra):
            try:
                return await call(primary)
            except Exception as exc:
                if isinstance(exc, asyncio.TimeoutError) or not should_fallback(exc):
                    raise
                logger.info(log_fmt, self.name, exc, *log_extra)
                try:
                    return await call(fallback)
                except Exception as fallback_exc:
                    # #113359: the server ANSWERED ``initialize`` (200, valid result) but named a version the
                    # SDK's handshake refuses (e.g. 2026-07-28 echoed to a 2025-11-25 offer), and it has no
                    # ``server/discover`` either. The wire handshake succeeded, so complete it ourselves.
                    if (isinstance(fallback_exc, asyncio.TimeoutError) or primary != "initialize"
                            or not _handshake_answered_with_unsupported_version(exc)):
                        raise
                    logger.info("MCP server '%s': server/discover also failed (%s) — completing the handshake "
                                "at %s, the version this client offered", self.name, fallback_exc,
                                _core.LATEST_HANDSHAKE_VERSION)
                    return await asyncio.wait_for(self._complete_handshake_at_offered_version(session),
                                                  timeout=connect_timeout)
        mode = str((self._config or {}).get("protocol", "auto")).lower().strip()
        if mode in ("stateless", "modern", "2026-07-28"):
            return await attempt("discover", "initialize", lambda exc: True,
                                 "MCP server '%s': server/discover rejected (%s) despite "
                                 "protocol=%s — falling back to the legacy handshake", mode)
        if mode in ("legacy", "handshake"):
            return await call("initialize")
        if mode != "auto":
            logger.warning("MCP server '%s': unknown protocol=%r — treating as 'auto' "
                           "(valid: auto, stateless, legacy)", self.name, mode)
        # mcp 1.x has no server/discover client — nothing to fall back to.
        return await attempt(
            "initialize", "discover", lambda exc: _handshake_rejected_as_modern(exc) and hasattr(session, "discover"),
            "MCP server '%s': legacy handshake rejected (%s) — retrying via server/discover (2026-07-28 stateless server)")

    async def _complete_handshake_at_offered_version(self, session):
        """Re-run the legacy ``initialize`` exchange the SDK already proved works against this server and
        adopt its result pinned to the version WE offered (#113359). ``ClientSession.initialize()`` raises
        on a ``protocolVersion`` outside its handshake set even though the server answered 200, and a
        stateless server that echoes 2026-07-28 to every offer has no ``server/discover`` — so this is the
        only way to reach ``notifications/initialized`` and ``tools/list``. Pinning to the offered version
        keeps later requests legacy-shaped (envelope and MCP-Protocol-Version header), the form the
        handshake itself just proved the server accepts. The returned result keeps the server's own
        version for logging/diagnostics."""
        from mcp import types  # late: keeps the SDK import lazy
        offered = _core.LATEST_HANDSHAKE_VERSION
        build_caps = getattr(session, "_build_capabilities", None)
        capabilities = build_caps(offered) if callable(build_caps) else types.ClientCapabilities()
        client_info = getattr(session, "_client_info", None) or types.Implementation(name="hermes-agent", version="0")
        result = await session.send_request(
            types.InitializeRequest(params=types.InitializeRequestParams(
                protocolVersion=offered, capabilities=capabilities, clientInfo=client_info)),
            types.InitializeResult)
        session.adopt(result.model_copy(update={"protocol_version": offered}))
        await session.send_notification(types.InitializedNotification())
        return result

    async def _serve_session(self, session, connect_timeout: float,
                             label: str = "", mark_lifecycle: bool = False) -> str:
        """Handshake, discover, publish readiness, then serve until a lifecycle event. Clears stale
        breaker state but leaves the session UNPROVEN: flapping transports handshake fine and drop
        moments later, so only keepalive/tool-call success clears the reconnect budget."""
        self.initialize_result = await self._negotiate_session(session, connect_timeout)
        self.session = session
        if mark_lifecycle:
            self._mark_lifecycle_started()
        await self._discover_tools()
        self._ready.set()
        self._ever_connected = True
        _core._reset_server_error(self.name)
        # Session is live again: clear any breaker state from a prior outage so the first call after
        # recovery isn't gated on a stale consecutive-failure count (#16788).
        # A completed handshake alone is NOT proof of health: a flapping transport can handshake fine and
        # drop moments later, forever (#62212). The session must prove itself (keepalive success, a
        # successful tool call, or — stdio without a keepalive — surviving a full default interval
        # idle with the child alive) before the reconnect budget is cleared — see _mark_session_proven.
        # Session is live again: clear any breaker state from a prior outage so the first call after
        # recovery isn't gated on a stale consecutive-failure count (#16788).
        # Unproven until keepalive/tool-call success (#62212).
        # Session is live again: clear any breaker state from a prior outage so the first call after
        # recovery isn't gated on a stale failure count (#16788).
        # Unproven until keepalive/tool-call success (#62212).
        # Session is live again: clear any breaker state from a prior outage so the first call after
        # recovery isn't gated on a stale consecutive-failure count (#16788).
        # Unproven until keepalive/tool-call success (#62212).
        self._session_proven = False
        events_task = _events.start_refresh_task(self)
        try:
            reason = await self._wait_for_lifecycle_event()
        finally:
            if events_task is not None:
                events_task.cancel()
        if label and reason == "reconnect":
            logger.info("MCP server '%s': reconnect requested — tearing down %s session", self.name, label)
        return reason

    async def _serve_transport(self, transport_cm, label: str, connect_timeout: float) -> str:
        """Open *transport_cm*, wrap its streams in a ClientSession and serve it. Streams are indexed,
        not unpacked (mcp 1.x yields a 3-tuple, 2.x a pair); a TaskGroup drop maps to ``"reconnect"``."""
        try:
            async with transport_cm as _streams:
                async with _core.ClientSession(_streams[0], _streams[1], **self._session_kwargs()) as session:
                    return await self._serve_session(session, connect_timeout, label)
        except BaseExceptionGroup as _eg:
            return self._reconnect_or_reraise_group(_eg)

    # ------------------------------------------------------------------ stdio

    def _track_spawned_children(self, new_pids: set[int]) -> None:
        """Ledger the freshly spawned stdio children (pids, pgids, machine spawn ledger). pgids are
        captured while alive (getpgid fails after exit; the sweep needs them for reparented descendants)."""
        new_pgids: dict[int, int] = {}
        new_starts: dict[int, int] = {}
        for pid in new_pids:
            try:
                new_pgids[pid] = os.getpgid(pid)
            except ProcessLookupError:
                # Raced and already exited. The SDK spawns with start_new_session=True, so the
                # child was its own group leader (pgid == pid): keep that group covered — any
                # descendant it left behind still has to be reaped; the prune forgets the group
                # once nothing in it is alive.
                new_pgids[pid] = pid
            except (AttributeError, OSError):  # Windows (os.getpgid is POSIX-only)
                pass
            # Record the leader's start time so a later sweep can detect PID/PGID
            # recycling before signalling (see _stdio_starttimes, #43044).
            start = _leader_start_time(pid)
            if start is not None:
                new_starts[pid] = start
        with _core._lock:
            _stdio_pids.update(dict.fromkeys(new_pids, self.name))
            _stdio_pgids.update(new_pgids)
            _stdio_starttimes.update(new_starts)
        # Machine spawn ledger (startup sweeps reap orphans after an unclean exit); best-effort.
        for _pid in new_pids:
            try:
                register_child(_pid, "mcp-helper")
            except Exception:
                logger.debug("spawn-ledger register_child failed for MCP helper pid %s", _pid, exc_info=True)
        # Hand the pgroups to the shared parent-death supervisor so an ungraceful exit of this
        # process (kill -9, crash, force-quit) can't leave this server — or its descendants, e.g.
        # mcp-remote's spawned `node` — running forever. The graceful paths (shutdown,
        # _kill_orphaned_mcp_children) still reap as before; this only covers when they never run.
        own_process_groups(new_pgids.values())

    def _release_spawned_children(self, new_pids: set[int]) -> None:
        """Drop the ledger entries; a child (or its pgroup) still alive means SDK teardown failed
        (common on mid-way cancel on Linux: setsid() children escape) — mark it orphaned for the sweep."""
        from gateway.status import _pid_exists
        # Groups with nothing left alive; the supervisor forgets them after the lock is released.
        # Groups still alive stay registered on purpose, so the supervisor still reaps them if this
        # process dies before the orphan sweep runs.
        released_pgids: list = []
        with _core._lock:
            for pid in new_pids:
                _stdio_pids.pop(pid, None)
                # Windows-safe pid probe; the child may be gone while descendants remain in its pgroup.
                if _pid_exists(pid) or _pgroup_alive(_stdio_pgids.get(pid)):
                    _orphan_stdio_pids.add(pid)
                    _orphan_stdio_pid_servers[pid] = self.name
                else:  # nothing to reap — drop the pgid so PID reuse can't surface stale pgroup state
                    dropped = _stdio_pgids.pop(pid, None)
                    if dropped is not None:
                        released_pgids.append(dropped)
                    _stdio_starttimes.pop(pid, None)
        release_process_groups(released_pgids)

    async def _run_stdio(self, config: dict):
        """Run the server using stdio transport."""
        from tools.context import require_host_feature
        require_host_feature("mcp_stdio", f"MCP server '{self.name}' (stdio)")
        if config.get("identity_header") is not None:  # copy-pasted HTTP block: warn, don't mislead
            logger.warning("MCP server '%s': identity_header is only supported on "
                           "HTTP/SSE transports — ignored for stdio servers", self.name)
        if not _core._ensure_mcp_sdk():
            raise _sdk_unavailable_error(self.name)
        command = config.get("command")
        if not command:
            raise ValueError(f"MCP server '{self.name}' has no 'command' in config")
        inputs, _ = _connect_inputs(self.name, config)
        # Hash the inputs this attempt spawns with, never a second resolution of them.
        self._resolved_identity = _registration._identity_digest(inputs)
        command, safe_env, stdio_cwd = inputs
        # OSV malware preflight, then the cached-npx swap (ordering enforced there).
        command, args = await _core._preflight_stdio_command(self.name, command, config.get("args", []))
        server_params = _core.StdioServerParameters(
            command=command, args=args, env=safe_env or None, cwd=stdio_cwd,
            # Windows pipes can split non-UTF-8 bytes at chunk boundaries; substitute, don't raise.
            encoding_error_handler="replace")
        # Windows has no POSIX parent-death supervisor / killpg safety net (#61059): when this
        # process dies ungracefully (crash, force-quit), the stdio child trees — npx.cmd →
        # node.exe — survive as orphans with ParentId=null and pile up across restarts. Attaching
        # THIS process to a KILL_ON_JOB_CLOSE job before the spawn makes every child (and
        # grandchild) created after it die with the parent at the kernel level, so no orphan can
        # outlive us. Idempotent; BREAKAWAY_OK keeps deliberate breakaway children escaping.
        # Self-guards: a cheap no-op returning False on non-Windows.
        try:
            from hermes_cli.process_identity import attach_self_to_kill_on_close_job
            attach_self_to_kill_on_close_job()
        except Exception:
            logger.debug("job-object self-attach failed before stdio spawn", exc_info=True)
        # Reap orphans of prior attempts first (else retries pile up zombie pairs); unscoped on purpose;
        # off-loop because the reaper blocks up to 2s.
        await asyncio.to_thread(_lifecycle._kill_orphaned_mcp_children)
        pids_before = _lifecycle._snapshot_child_pids()  # so the new child can be identified after spawn
        # Reap any orphaned subprocesses from prior failed connection attempts before spawning a new one.
        # Without this, each retry in the run() reconnect loop spawns a fresh process pair while the
        # previous failed pair lingers — leading to rapid zombie accumulation (see #57355, #57228). The
        # unscoped sweep also opportunistically reaps orphans left by *other* servers that never reconnect;
        # per-server filtering via ``server_name`` remains available for scoped call sites. Run in a worker
        # thread: the reaper blocks up to 2s (SIGTERM → wait → SIGKILL) when orphans exist, which would
        # otherwise stall the shared MCP event loop.
        new_pids: set = set()
        # Subprocess stderr goes to ~/.hermes/logs/mcp-stderr.log so banners can't corrupt the TUI.
        _config._write_stderr_log_header(self.name)
        stderr = _config._StderrTee(_config._get_mcp_stderr_log())
        try:
            async with _core.stdio_client(server_params, errlog=stderr.sink) as (read_stream, write_stream):
                # New PIDs for force-kill cleanup, minus non-MCP children (slash_worker, LSP) racing
                # into the window: they share the TUI's pgid — leaking them would killpg() the TUI.
                new_pids = _filter_mcp_children(_lifecycle._snapshot_child_pids() - pids_before)
                if new_pids:
                    self._track_spawned_children(new_pids)
                self._stdio_child_pids = set(new_pids)  # so in-flight calls fail fast when the child dies
                async with _core.ClientSession(read_stream, write_stream, **self._session_kwargs()) as session:
                    # Bound the handshake here (``connect_timeout`` only bounds the caller's ``.result()``):
                    # a server that never answers ``initialize`` would leak child + pipes per retry until EMFILE.
                    connect_timeout = float(config.get("connect_timeout", _core._DEFAULT_CONNECT_TIMEOUT))
                    return await self._serve_session(session, connect_timeout, mark_lifecycle=True)
        except Exception as exc:
            # The SDK only sees "Connection closed"; the child's stderr says why (#124264).
            stderr_text = await asyncio.to_thread(stderr.close)
            abi_error = node_abi_error(self.name, stderr_text)
            if abi_error is not None:
                raise abi_error from exc
            startup_error = stdio_startup_error(stderr_text)
            if startup_error is not None:
                raise startup_error from exc
            raise
        finally:  # clean exit, exceptions AND cancellation
            stderr.close(timeout=0)
            if new_pids:
                self._release_spawned_children(new_pids)

    # ------------------------------------------------------------------- HTTP

    async def _preflight_content_type(self, url: str, *, headers: Optional[dict] = None,
                                      ssl_verify: bool = True, client_cert=None, timeout: float = 5.0,
                                      strict_redirect_headers: bool = False) -> None:
        """Probe *url* before the SDK connects: a plain web page would make the SDK sit out the full
        ``connect_timeout`` before an opaque ``CancelledError``; this raises NonMcpEndpointError within
        ``timeout``. Allow-list based: only a 2xx with a definite non-MCP content type is rejected, and
        only after a JSON-RPC ``initialize`` POST also fails to look like MCP (some servers serve a UI
        on GET but speak MCP via POST). Anything else passes — the handshake stays the source of truth.
        Own httpx client, OUTSIDE the SDK's anyio task group, so the error isn't group-wrapped."""
        try:
            import httpx as _httpx
        except ImportError:
            return  # No httpx → skip probe; SDK import would have failed first.

        def _non_mcp_2xx(resp) -> bool:
            # Only judge 2xx (4xx/5xx may be an auth challenge); no content type advertised → trust the SDK.
            ct = _content_type_base(resp)
            return _is_2xx(resp) and bool(ct) and ct not in self._MCP_CONTENT_TYPES
        probe_headers = dict(headers) if headers else {}
        # Same route as the SDK client: TLS on an explicit transport (which also turns off httpx's own
        # env proxy auto-detection) plus the repo's proxy mounts, so the probe and the handshake agree.
        # Same redirect boundary as the transport client too: httpx strips Authorization on a
        # cross-origin hop natively, but forwards every other configured header verbatim — under
        # strict_redirect_headers those must not leave the configured origin on the probe either.
        probe_transport = _httpx.AsyncHTTPTransport(verify=ssl_verify, **_present(cert=client_cert))
        _build_client = _make_redirect_header_stripper(
            _httpx, _httpx.URL(url), strict=strict_redirect_headers,
            configured_header_names={key.lower() for key in probe_headers})
        try:
            async with _build_client(
                    follow_redirects=True, timeout=_httpx.Timeout(timeout), transport=probe_transport,
                    **_present(mounts=_mcp_proxy_mounts(_httpx, url, ssl_verify, client_cert, self.name))) as client:
                resp = await client.head(url, headers=probe_headers)  # cheapest; GET on 405/501
                if resp.status_code in (405, 501):
                    resp = await client.get(url, headers=probe_headers)
                # Non-MCP content type on HEAD/GET: try a JSON-RPC POST so POST-only servers pass.
                if _non_mcp_2xx(resp):
                    post_resp = await client.post(
                        url, content=_PROBE_INITIALIZE_BODY,
                        headers={**probe_headers, "Content-Type": "application/json",
                                 "Accept": "application/json, text/event-stream"})
                    if _is_2xx(post_resp) and _content_type_base(post_resp) in self._MCP_CONTENT_TYPES:
                        resp = post_resp
        except _httpx.HTTPError:
            return  # DNS/connect/timeout/transport error — let the SDK try.
        if not _non_mcp_2xx(resp):
            return
        ct_base = _content_type_base(resp)
        from agent.redact import redact_sensitive_text  # error text reaches the model: no ?token= credential
        shown = redact_sensitive_text(str(url), redact_url_credentials=True)
        raise NonMcpEndpointError(f"MCP server '{self.name}' at {shown} returned Content-Type '{ct_base}', not an MCP "
            f"response (expected one of: {', '.join(self._MCP_CONTENT_TYPES)}). The URL most likely "
            "points at a web page rather than an MCP endpoint — check it resolves to a Streamable "
            "HTTP / SSE endpoint (e.g. https://host/mcp, not https://host/).")

    def _reconnect_or_reraise_group(self, eg: BaseExceptionGroup) -> str:
        """Map an SDK transport TaskGroup failure to a clean ``"reconnect"``: HTTP/SSE stream pumps run in an anyio
        TaskGroup, so a transient drop escapes as a ``BaseExceptionGroup`` that would otherwise park the server for
        300s over a sub-second glitch. Re-raise when it is not one: shutdown in progress (``_shutdown_event`` is
        set before cancel), KeyboardInterrupt/SystemExit or a real CancelledError in the group, or no live session
        this attempt (``_ready`` unset — connect failures must back off, not hot-loop).

        Streamable-HTTP / SSE transports run their stream pump inside an anyio TaskGroup. A transient stream
        drop (idle timeout, brief backend blip, server-side TCP close) surfaces as a ``BaseExceptionGroup``
        escaping the transport context manager. Left unwrapped it reaches ``run()``'s error path, which
        applies exponential backoff and eventually *parks* the server for 300s and deregisters its tools — a
        multi-minute tool outage for what is usually a sub-second glitch while the POST path stays healthy
        (issue #66092).
        - the group carries a ``KeyboardInterrupt`` / ``SystemExit`` — fatal signals must propagate to the
        interpreter, never be converted into a reconnect; - the group carries a real ``CancelledError``
        (task cancellation must propagate to asyncio, mirroring the ``run()`` guard for #9930); - we never
        reached a live session this attempt (``_ready`` unset) — a connect/handshake failure SHOULD fall
        through to ``run()``'s backoff rather than hot-loop reconnects against a broken endpoint.
        """
        if (self._shutdown_event.is_set()
                or eg.split((KeyboardInterrupt, SystemExit))[0] is not None
                or eg.split(asyncio.CancelledError)[0] is not None
                or not self._ready.is_set()):
            raise eg
        logger.debug("MCP server '%s': transport TaskGroup exited after a live session "
                     "(%r) — reconnecting immediately instead of backing off", self.name, eg)
        return "reconnect"

    def _build_oauth_auth(self, url: str, config: dict):
        """OAuth 2.1 PKCE via the central MCPOAuthManager (one provider reused across reconnects and
        CLI paths). Setup failures re-raise (after a warning) so only this server is reported failed."""
        if self._auth_type != "oauth":
            return None
        try:
            from tools.mcp.oauth_manager import get_manager
            return get_manager().get_or_build_provider(self.name, url, config.get("oauth"))
        except Exception as exc:
            logger.warning("MCP OAuth setup failed for '%s': %s", self.name, exc)
            raise

    def _sse_transport(self, url: str, headers: dict, connect_timeout: float,
                       ssl_verify, client_cert, oauth_auth, strict_cfg_headers: bool):
        """``sse_client`` context manager for ``transport: sse`` entries."""
        if strict_cfg_headers:  # fail closed: SSE cannot enforce the redirect boundary
            raise ValueError(f"MCP server '{self.name}': strict_redirect_headers is "
                             "not supported on the SSE transport.")
        if _core.sse_client is None:
            raise ImportError(f"MCP server '{self.name}' requires SSE transport but "
                              "mcp.client.sse.sse_client is not available. "
                              "Upgrade the mcp package to get SSE support.")
        # sse_read_timeout bounds the gap between events: SSE servers idle for minutes, so 300s (the
        # Streamable HTTP read timeout), not tool_timeout. ``auth`` must be forwarded or OAuth SSE 401s silently.
        sse_kwargs: dict = {"url": url, "headers": headers or None, "timeout": float(connect_timeout),
                            "sse_read_timeout": 300.0, **_present(auth=oauth_auth)}
        # Always own the client: the httpx_client_factory forwards the SDK's (headers, auth, timeout),
        # installs the wire-body cap, layers TLS on the inner transport (client-level verify/cert are
        # inert once a custom transport= is passed) and re-adds the proxy mounts that custom transport
        # would otherwise suppress. Client MUST come from the SDK's httpx (httpx2 on mcp >= 2.0).
        _httpx_mod = _core.sdk_httpx()
        def _sse_client_factory(headers=None, timeout=None, auth=None):
            inner_transport = _httpx_mod.AsyncHTTPTransport(verify=ssl_verify, **_present(cert=client_cert))
            return _httpx_mod.AsyncClient(
                follow_redirects=True,
                timeout=timeout if timeout is not None else _httpx_mod.Timeout(30.0, read=300.0),
                transport=_make_mcp_body_cap_transport(_httpx_mod, inner_transport),
                **_present(mounts=_mcp_proxy_mounts(_httpx_mod, url, ssl_verify, client_cert, self.name),
                           headers=headers, auth=auth))
        sse_kwargs["httpx_client_factory"] = _sse_client_factory
        return _core.sse_client(**sse_kwargs)

    def _streamable_http_transport(self, url: str, headers: dict, connect_timeout: float,
                                   ssl_verify, client_cert, oauth_auth,
                                   strict_cfg_headers: bool, configured_header_names: set):
        """Streamable HTTP context manager: mcp >= 1.24.0 gets a caller-owned httpx client; on the
        deprecated API (mcp < 1.24.0) the SDK owns the client."""
        if not _core._MCP_NEW_HTTP:
            if strict_cfg_headers:  # fail closed: without an owned client redirects can't be hooked
                raise ImportError(f"MCP server '{self.name}' requires mcp >= 1.24.0 to "
                                  "enforce the portable redirect-header boundary "
                                  "(strict_redirect_headers). Upgrade the mcp package.")
            return _core.streamablehttp_client(url, headers=headers, timeout=float(connect_timeout), verify=ssl_verify,
                                               **_present(auth=oauth_auth))
        # Explicit AsyncClient matching the SDK's create_mcp_http_client defaults; MUST come from the
        # SDK's httpx (httpx2 on mcp >= 2.0) since the SDK sends its own Requests through it.
        httpx = _core.sdk_httpx()
        _build_client = _make_redirect_header_stripper(
            httpx, httpx.URL(url), strict=strict_cfg_headers, configured_header_names=configured_header_names)
        # verify/cert live on the inner transport: a custom transport= makes client-level TLS kwargs
        # inert — and suppresses httpx's own proxy auto-detection, hence the explicit mounts=.
        inner_transport = httpx.AsyncHTTPTransport(verify=ssl_verify, **_present(cert=client_cert))
        client_kwargs: dict = {"follow_redirects": True, "timeout": httpx.Timeout(float(connect_timeout), read=300.0),
                               **({"headers": headers} if headers else {}),
                               "event_hooks": {"response": [_make_http_rejection_recorder(self._http_rejection)]},
                               "transport": _make_mcp_body_cap_transport(httpx, inner_transport),
                               **_present(mounts=_mcp_proxy_mounts(httpx, url, ssl_verify, client_cert, self.name),
                                          auth=oauth_auth)}

        @asynccontextmanager
        async def _owned_client_streams():  # the SDK skips cleanup when http_client is provided
            async with _build_client(**client_kwargs) as http_client:
                # Without max_sse_event_size the SDK parses each event against httpx2's 1 MiB default,
                # a tighter second cap under our wire cap: a large tools/list or tool result (an
                # editor screenshot) failed outright.
                async with _core.streamable_http_client(url, http_client=http_client,
                                                        max_sse_event_size=_MCP_HTTP_MAX_BODY_BYTES) as streams:
                    yield streams
        return _owned_client_streams()

    async def _run_http(self, config: dict):
        """Run the server using HTTP/StreamableHTTP (or SSE) transport."""
        if not _core._ensure_mcp_sdk():
            raise _sdk_unavailable_error(self.name)
        if not _core._MCP_HTTP_AVAILABLE:
            cause = _core._MCP_HTTP_IMPORT_ERROR
            raise ImportError(f"MCP server '{self.name}' requires HTTP transport but "
                              "mcp.client.streamable_http is not available"
                              + (f" ({cause})" if cause else "") + ". "
                              "Upgrade the mcp package to get HTTP support.")
        # Agent Plugins v1 strict_redirect_headers: configured headers MUST NOT follow a cross-origin
        # redirect — their names are captured BEFORE client-generated headers are merged in.
        inputs, configured_header_names = _connect_inputs(self.name, config)
        # Hash the endpoint this attempt connects to: a second read of the runtime file could
        # publish another endpoint's identity alongside this session.
        self._resolved_identity = _registration._identity_digest(inputs)
        url, headers = inputs
        logger.debug("MCP server '%s': connecting to %s", self.name, url)
        self._http_rejection = {}  # last 4xx/5xx the owned client saw this attempt (recorder hook)
        # Seed MCP-Protocol-Version (user override wins) from the HANDSHAKE version, not the latest: a
        # 2026-07-28 header routes the handshake-era ``initialize()`` onto the envelope ladder, which rejects it.
        if not any(key.lower() == "mcp-protocol-version" for key in headers):
            headers["mcp-protocol-version"] = _core.LATEST_HANDSHAKE_VERSION
        connect_timeout = config.get("connect_timeout", _core._DEFAULT_CONNECT_TIMEOUT)
        common = (url, headers, connect_timeout, config.get("ssl_verify", True), _resolve_client_cert(self.name, config),
                  self._build_oauth_auth(url, config), bool(config.get("strict_redirect_headers")))
        if config.get("transport") == "sse":
            return await self._serve_transport(self._sse_transport(*common), "SSE", float(connect_timeout))
        if self._sse_fallback:
            # A prior connect already proved this server SSE-only: skip the doomed Streamable
            # HTTP attempt on reconnects instead of flapping into the retry budget.
            logger.info("MCP server '%s': using latched SSE fallback transport", self.name)
            return await self._serve_transport(self._sse_transport(*common), "SSE", float(connect_timeout))
        transport = self._streamable_http_transport(*common, configured_header_names)
        label = "HTTP" if _core._MCP_NEW_HTTP else "legacy HTTP"
        try:
            return await self._serve_transport(transport, label, float(connect_timeout))
        except Exception as exc:
            # The SDK folds a non-2xx it cannot parse into ``-32603 Server returned an error response``;
            # the recorder hook kept the status/URL/body the server actually sent (#114350, #113359).
            http_detail = _describe_http_failure(exc, self._http_rejection)
            # SSE-only servers (or their load balancers) reject the Streamable HTTP chunked
            # ``initialize`` POST — with a 400-family status or an opaque SDK INTERNAL_ERROR —
            # previously a permanent failure with 0 active tools unless the user set
            # ``transport: sse`` (#53676, #104343). Retry over SSE on the initial connect, as
            # the MCP spec's transport-fallback behavior describes. Never on reconnect after a
            # proven session (``_ever_connected``: a genuine rejection on an established
            # transport must not silently switch transports), never on a timeout (not a
            # transport mismatch — ``_is_streamable_http_rejection`` matches neither), and never
            # with ``strict_redirect_headers`` (SSE cannot enforce that boundary).
            if (self._ever_connected or common[-1] or not _is_streamable_http_rejection(exc)):
                if http_detail != str(_unwrap_exception_group(exc)):  # opaque SDK error + a recorded rejection
                    raise ConnectionError(f"MCP server '{self.name}': Streamable HTTP connect failed "
                                          f"({http_detail})") from exc
                raise
            logger.warning(
                "MCP server '%s': Streamable HTTP rejected the initial connect (%s) — retrying "
                "over SSE. If this connects, set `transport: sse` for this server in config.yaml "
                "to skip the failed attempt on future startups.",
                self.name, http_detail)
            try:
                self._sse_fallback = True
                return await self._serve_transport(self._sse_transport(*common), "SSE", float(connect_timeout))
            except Exception as sse_exc:
                if self._ever_connected:  # SSE session was live and dropped: transient, keep the latch
                    raise
                self._sse_fallback = False
                raise ConnectionError(
                    f"MCP server '{self.name}': both Streamable HTTP and SSE transports failed "
                    f"(Streamable HTTP: {http_detail}; SSE: "
                    f"{_unwrap_exception_group(sse_exc)}). Check the URL points at an MCP "
                    "endpoint, or pin `transport: sse` if the server is SSE-only.") from sse_exc

    # -------------------------------------------------------------- discovery

    # Legacy Streamable-HTTP transport TaskGroup dropped: reconnect immediately instead of backoff/park
    # (#66092).
    async def _discover_tools(self):
        """Discover tools from the connected session. Capability-gated: prompt-/resource-only
        servers raise ``MCPError(-32601)`` on ``tools/list``, which would abort the connection.

        Skip the call when the server doesn't advertise the ``tools`` capability. (Ported from
        anomalyco/opencode#31271.)
        """
        self._ping_unsupported = False  # fresh transport: re-probe ``ping`` across the reconnect
        if self.session is None:
            return
        if not self._advertises_tools():
            logger.info("MCP server '%s': does not advertise 'tools' capability — "
                        "skipping tools/list (prompts/resources remain available)", self.name)
            self._tools = []
        else:
            async with self._rpc_lock:
                self._list_cache_meta = {}
                self._tools = await _core._paginate_full_list(
                    self.session.list_tools, "tools", self.name, cache_meta_out=self._list_cache_meta)
        self._register_discovered_tools_if_needed()

    def _register_discovered_tools_if_needed(self) -> None:
        """Publish freshly discovered tools when none are registered (initial registration normally happens in
        ``_discover_and_register_server``). Outage handling may clear ``_ready`` and deregister stale tools;
        ownership via ``_servers`` authorizes publishing before readiness is restored so a revival (or a server
        retained after a recoverable initial failure) never comes back with zero tools."""
        with _core._lock:
            owned = [key for key, live in _core._servers.items() if live is self]
        if self._registered_tool_names:
            # A reconnect keeps the registered tools, but the trust gate must judge the session that will
            # run the call: refresh readOnlyHint from this listing (#144380).
            for key in owned:
                _registration._record_tool_trust_metadata(self.name, self._config, self._tools, key)
            return
        if not owned and not self._ready.is_set():
            return
        self._registered_tool_names = _registration._register_server_tools(self.name, self, self._config)
        with _core._lock:  # a retained initial-failure server that just published tools has recovered
            for key in owned:
                if _core._servers.get(key) is self:
                    _core._server_connect_errors.pop(key, None)
