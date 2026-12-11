"""DingTalk platform adapter (Stream Mode via dingtalk-stream >=0.20; replies via session webhook markdown or AI Cards).
Requires ``pip install "dingtalk-stream>=0.20" httpx``. config.yaml ``platforms.dingtalk``: ``enabled``, group gating
(``require_mention``, ``free_response_chats``, ``mention_patterns``, ``allowed_users``/``allowed_chats``) and
``extra.client_id`` / ``extra.client_secret`` (or DINGTALK_CLIENT_ID / DINGTALK_CLIENT_SECRET). The robot is named
on OpenAPI pushes by ``extra.robot_code`` / DINGTALK_ROBOT_CODE; with neither set the client id stands in until the
first allowlisted inbound message supplies the real one, which is then pinned to DINGTALK_ROBOT_CODE."""

import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

# Optional SDKs: catch broad Exception, not just ImportError — their transitive cryptography
# dependency can raise AttributeError on version skew; a broken optional SDK must degrade gracefully.
try:
    import dingtalk_stream
    from dingtalk_stream import ChatbotMessage
    from dingtalk_stream.frames import CallbackMessage, AckMessage

    DINGTALK_STREAM_AVAILABLE = True
except Exception:
    DINGTALK_STREAM_AVAILABLE = False
    dingtalk_stream = ChatbotMessage = CallbackMessage = None  # type: ignore[assignment]
    AckMessage = type("AckMessage", (), {"STATUS_OK": 200, "STATUS_SYSTEM_EXCEPTION": 500})  # type: ignore[assignment]

try:
    import httpx

    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    httpx = None  # type: ignore[assignment]

try:
    from alibabacloud_dingtalk.card_1_0 import client as dingtalk_card_client, models as dingtalk_card_models
    from alibabacloud_dingtalk.robot_1_0 import client as dingtalk_robot_client, models as dingtalk_robot_models
    from alibabacloud_tea_openapi import models as open_api_models
    from alibabacloud_tea_util import models as tea_util_models

    CARD_SDK_AVAILABLE = True
except Exception:
    CARD_SDK_AVAILABLE = False
    dingtalk_card_client = dingtalk_card_models = dingtalk_robot_client = dingtalk_robot_models = None
    open_api_models = tea_util_models = None

from gateway.config import Platform, PlatformConfig
from gateway.platforms.helpers import MessageDeduplicator, compile_mention_patterns
from agent.i18n import t
from gateway.platforms.base import BasePlatformAdapter, SendResult, describe_proxy_error, env_proxy_for_redaction
from gateway.platforms.event import MessageEvent
from gateway.platforms._shared import (
    apply_yaml_bridge as _apply_yaml_bridge, decode_json_list_literal as _decode_json_list_literal,
    extra_or_secret as _extra_or_secret, get_scoped_secret as _get_scoped_secret, send_error
)
from gateway.platforms.send_targets import StandaloneSendPolicy
from plugins.platforms.dingtalk.inbound import collect_download_codes, extract_media, extract_text


logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 20000
RECONNECT_BACKOFF = [2, 5, 10, 30, 60]
RECONNECT_CIRCUIT_BREAKER_TRIPS = 5  # identical errors escaping start() before the breaker trips
RECONNECT_CIRCUIT_BREAKER_DELAY = 300  # seconds between attempts while tripped (matches the runner's cap)
_SDK_LOG_REPEAT_WINDOW = 300.0  # identical dingtalk_stream.client records are collapsed within this window
_SDK_HTTP_TIMEOUT_S = 15.0  # bounds the SDK's un-timed requests.post (connect+read); override via DINGTALK_SDK_HTTP_TIMEOUT_S
_sdk_http_shim_installed = False
# The SDK's protocol-level ping window (library defaults are 20 s/20 s, too tight next to its own
# 60 s application keepalive: a late pong reads as a dead socket and forces a reconnect).
_SDK_WS_PING_INTERVAL_S = 30.0
_SDK_WS_PING_TIMEOUT_S = 60.0
_sdk_ws_shim_installed = False


def _sdk_http_timeout() -> float:
    """Timeout for the SDK's un-timed ``requests.post`` calls; overrides go through
    ``DINGTALK_SDK_HTTP_TIMEOUT_S``. A non-numeric or non-positive override is rejected
    loudly (the value gates watchdog-level hang behaviour, silent fallback would mask it)."""
    raw = os.environ.get("DINGTALK_SDK_HTTP_TIMEOUT_S", "").strip()
    if not raw:
        return _SDK_HTTP_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError as e:
        raise ValueError(
            f"DINGTALK_SDK_HTTP_TIMEOUT_S must be a positive number in seconds, got {raw!r}"
        ) from e
    if value <= 0:
        raise ValueError(f"DINGTALK_SDK_HTTP_TIMEOUT_S must be positive, got {value}")
    return value


def _install_sdk_http_timeout_shim() -> None:
    """Bound the dingtalk-stream SDK's un-timed ``requests.post`` calls with a timeout.

    The SDK's ``stream.py`` calls ``requests.post`` without a timeout (connection setup,
    token fetch, media upload); under a system SOCKS proxy plus a host load spike the TLS
    handshake can hang indefinitely. The shim replaces ``requests`` only inside the
    ``dingtalk_stream.stream`` namespace — the process-global ``requests`` module and
    every other consumer are untouched. Scope note: this bounds ``stream.py``'s three
    call sites only; ``chatbot.py``/``card_replier.py`` import ``requests`` separately
    and are NOT covered (those run on reply paths that already carry their own timeouts).
    Idempotent across reconnects and the lazy dependency installer's module rebind.
    """
    global _sdk_http_shim_installed
    if _sdk_http_shim_installed:
        return
    try:
        import types
        import dingtalk_stream.stream as _stream_mod
        real_requests = _stream_mod.requests
    except Exception as e:
        logger.warning("[dingtalk] stream module unavailable; HTTP timeout shim not installed: %s", e)
        return
    timeout_s = _sdk_http_timeout()

    class _TimeoutRequestsShim(types.ModuleType):
        def post(self, *args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("timeout", timeout_s)
            return real_requests.post(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(real_requests, name)

    _stream_mod.requests = _TimeoutRequestsShim("dingtalk_sdk_requests_timeout_shim")
    _sdk_http_shim_installed = True


def _install_sdk_ws_ping_shim() -> None:
    """Give the SDK's stream socket a stall-tolerant protocol ping window.

    ``stream.py`` opens ``websockets.connect(uri)`` with the library defaults (20 s ping, 20 s
    pong timeout). The SDK then runs its OWN application-level keepalive (``ws.ping()`` every
    60 s) inside ``async for raw_message``, so a protocol pong that arrives late — a host load
    spike, a GC pause, a transient path loss — surfaces as ``sent 1011 (internal error):
    keepalive ping timeout`` and costs a full SDK reconnect (~3 a day on the reference install).
    A 30 s ping with a 60 s pong window still catches a dead socket (the reconnect the 1011
    triggers is preserved) and stops racing an application-level keepalive that already reports
    liveness every minute.

    Only ``dingtalk_stream.stream``'s own ``websockets`` binding is replaced; the process-global
    module and every other websocket consumer keep the library defaults. Idempotent across
    reconnects and the lazy dependency installer's module rebind.
    """
    global _sdk_ws_shim_installed
    if _sdk_ws_shim_installed:
        return
    try:
        import types
        import dingtalk_stream.stream as _stream_mod
        real = _stream_mod.websockets
    except (ImportError, AttributeError) as e:
        logger.warning("[dingtalk] stream module unavailable; websocket ping shim not installed: %s", e)
        return

    class _PingTimeoutWebsocketsShim(types.ModuleType):
        def connect(self, *args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("ping_interval", _SDK_WS_PING_INTERVAL_S)
            kwargs.setdefault("ping_timeout", _SDK_WS_PING_TIMEOUT_S)
            return real.connect(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

    _stream_mod.websockets = _PingTimeoutWebsocketsShim("dingtalk_sdk_websockets_ping_shim")
    _sdk_ws_shim_installed = True


def _is_sdk_incompat(exc: BaseException | None) -> bool:
    """True for #24851: ``websockets.connect`` is not an async CM for this dingtalk-stream.

    The SDK may surface it as the bare TypeError, or as an AttributeError (its ``except``
    clause touches the unloaded ``websockets.exceptions``) chained on that TypeError.
    """
    for _ in range(4):
        if exc is None:
            return False
        if isinstance(exc, TypeError) and "asynchronous context manager" in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


class _SdkLogGuard(logging.Filter):
    """Collapse repeated dingtalk_stream.client records; never raises on bad format args.

    dingtalk-stream 0.24.3 logs ``logger.exception('unknown exception', e)`` every 3 s from its
    retry loop — a malformed call that also triggers stdlib "--- Logging error ---" tracebacks.
    """

    def __init__(self, on_exception=None, window: float = _SDK_LOG_REPEAT_WINDOW):
        super().__init__()
        self._on_exception, self._window = on_exception, window
        self._seen: dict[tuple, list] = {}  # key -> [last_emitted_monotonic, suppressed_count]
        self._seen_lock = threading.Lock()  # the guard runs on the SDK worker thread and the adapter loop

    def _should_emit(self, key: tuple, now: float, record: logging.LogRecord) -> bool:
        """Dedup verdict under the lock; rewrites ``record`` with the suppressed count when emitting."""
        with self._seen_lock:
            entry = self._seen.get(key)
            if entry is not None and now - entry[0] < self._window:
                entry[1] += 1
                return False
            if entry is not None and entry[1]:
                record.msg, record.args = f"{record.msg} (suppressed {entry[1]} identical repeats)", ()
            if len(self._seen) >= 256:
                self._seen.clear()
            self._seen[key] = [now, 0]
            return True

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            try:
                msg = record.getMessage()
            except Exception:
                args = record.args if isinstance(record.args, tuple) else (record.args,)
                msg = " ".join(str(x) for x in (record.msg, *args))
                record.msg, record.args = msg, ()
            exc = record.exc_info[1] if record.exc_info else None
            if exc is not None and self._on_exception is not None:
                self._on_exception(exc)
            key = (record.levelno, msg[:500], type(exc).__name__ if exc is not None else None)
            return self._should_emit(key, time.monotonic(), record)
        except Exception:
            pass  # a logging filter must never break the caller
        return True
_SESSION_WEBHOOKS_MAX = 500
_REPLY_TARGETS_MAX = 1000
_DINGTALK_WEBHOOK_RE = re.compile(r'^https://(?:api|oapi)\.dingtalk\.com/')
_TRUTHY = {"true", "1", "yes", "on"}
_EMOTION_ID = "2659900"
_EMOTION_BG = "im_bg_1"
# recall? -> (TextEmotion model, Request model, Headers model, robot SDK method), resolved on ``dingtalk_robot_models`` at call time.
_EMOTION_SDK = {recall: (f"Robot{v}EmotionRequestTextEmotion", f"Robot{v}EmotionRequest", f"Robot{v}EmotionHeaders", f"robot_{v.lower()}_emotion_with_options_async")
                for recall, v in ((True, "Recall"), (False, "Reply"))}
_NUMBERED_RE = re.compile(r"^\d+\.\s")
_NO_LOCAL_UPLOAD = "DingTalk session webhook replies do not support local %s. Only markdown/text replies are supported without OpenAPI %s."

_INLINE_TEXT_MAX_BYTES = 262_144  # >256KB 的大文件贴进群聊没有阅读价值,维持失败提示
_INLINE_TEXT_MAX_CHARS = 18_000   # 单条消息预算,给 header/围栏留余量(adapter MAX_MESSAGE_LENGTH=20000)
_FENCE_LANGS = {".xml": "xml", ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".md": "markdown",
                ".csv": "text", ".tsv": "text", ".txt": "text", ".html": "html", ".htm": "html",
                ".py": "python", ".java": "java", ".sql": "sql", ".js": "javascript", ".ts": "typescript",
                ".sh": "bash", ".css": "css", ".log": "text"}


def _read_inline_text(path: str) -> Optional[tuple[str, bool]]:
    """Read a local file as inline-deliverable text: (text, truncated) or None when the
    file is absent, oversized, or not text-decodable (binary keeps the capability failure).
    utf-8 first, gb18030 fallback for Chinese-origin sources."""
    try:
        if os.path.getsize(path) > _INLINE_TEXT_MAX_BYTES:
            return None
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as e:
        logger.warning("[dingtalk] inline document read failed for %s: %s", path, e)
        return None
    for encoding in ("utf-8", "gb18030"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        return None
    if len(text) > _INLINE_TEXT_MAX_CHARS:
        return text[:_INLINE_TEXT_MAX_CHARS], True
    return text, False


def _csv_set(raw: Any) -> set[str]:
    """Split a list, JSON-list string or comma-separated string into a set of stripped, non-empty items."""
    raw = _decode_json_list_literal(raw)
    parts = raw if isinstance(raw, list) else str(raw).split(",")
    return {str(part).strip() for part in parts if str(part).strip()}


def _identifier_digest(value: str) -> str:
    """Stable non-reversible log hint for platform identifiers."""
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()[:8]}" if value else "-"


def dingtalk_deps_present() -> bool:
    """PASSIVE registry ``check_fn`` — must never install; credentials are gated separately.

    Registry ``check_fn`` — called from status displays and config loading, so it must never install
    anything. The ACTIVE lazy-installer (``check_dingtalk_requirements``) is registered as
    ``ensure_deps_fn`` and runs from ``create_adapter()`` when this returns False (#79812).
    """
    return DINGTALK_STREAM_AVAILABLE and HTTPX_AVAILABLE


def ensure_dingtalk_deps() -> bool:
    """ACTIVE deps-only installer (registry ``ensure_deps_fn``); rebinds module globals. Deliberately does NOT
    check credentials: an ``extra``-configured platform would otherwise be vetoed before ever installing (deadlock).

    Lazy-installs dingtalk-stream/httpx and rebinds module globals. Deliberately does NOT check credentials
    — ``ensure_deps_fn``'s contract is deps-only ("Returns True once deps are importable"); credentials are
    gated by ``is_connected``/``validate_config``. Otherwise a platform configured via
    ``PlatformConfig.extra`` (which ``_is_connected`` accepts) would pass enablement, reach
    ``create_adapter()``, and have the installer veto on env-var grounds before ever installing —
    re-creating the #79812 deadlock for extra-configured setups.
    """
    global DINGTALK_STREAM_AVAILABLE, dingtalk_stream, ChatbotMessage, CallbackMessage, AckMessage, HTTPX_AVAILABLE, httpx
    if DINGTALK_STREAM_AVAILABLE and HTTPX_AVAILABLE:
        return True
    try:
        from pm.extras import ensure_import
        ensure_import("dingtalk")
        import dingtalk_stream as _ds, httpx as _httpx
        from dingtalk_stream import ChatbotMessage as _CM
        from dingtalk_stream.frames import CallbackMessage as _CBM, AckMessage as _AM
    except Exception:
        return False
    dingtalk_stream, ChatbotMessage, CallbackMessage, AckMessage, httpx = _ds, _CM, _CBM, _AM, _httpx
    DINGTALK_STREAM_AVAILABLE = HTTPX_AVAILABLE = True
    return True


def _credentials(extra: Optional[dict]) -> tuple:
    """(client_id, client_secret) from PlatformConfig.extra first, then env / scoped secret."""
    extra = extra or {}
    # client_id goes through the same scoped reader as the secret: os.environ holds the DEFAULT
    # profile's app id under multiplex, and pairing it with a secondary's secret authenticates as the wrong app.
    return (extra.get("client_id") or _get_scoped_secret("DINGTALK_CLIENT_ID", ""),
            extra.get("client_secret") or _get_scoped_secret("DINGTALK_CLIENT_SECRET", ""))


# idsrc: 钉钉入站消息的 robotCode 字段（ChatbotMessage.robot_code），与 DINGTALK_CLIENT_ID 同处 .env
ROBOT_CODE_ENV_KEY = "DINGTALK_ROBOT_CODE"


def _robot_code_setting(extra: Optional[dict], client_id: str) -> tuple[str, bool]:
    """``(robot_code, pinned)``: an explicit ``extra.robot_code`` / DINGTALK_ROBOT_CODE wins; otherwise the
    client id stands in — OpenAPI pushes name the robot by ``robotCode``, and for some apps the client id
    is not accepted there (``resource.not.found: robot 不存在``).

    Contract:
      Preconditions: client_id 为 str
      Postconditions: 返回 (非空 robot_code, 是否显式配置)；显式配置存在时 robot_code 即该配置
    """
    configured = (extra or {}).get("robot_code") or _get_scoped_secret(ROBOT_CODE_ENV_KEY, "")
    return (str(configured) or client_id, bool(configured))


def _pin_robot_code(robot_code: str) -> bool:
    """Persist a robotCode learned from an inbound message so it survives a gateway restart.

    Contract:
      Preconditions: robot_code 为非空 str
      Postconditions: 写入成功返回 True；写入被拒或失败则抛出，由调用方决定是否只在本次进程内生效
    """
    from hermes_cli.config import save_env_value

    assert robot_code, "robot_code must be non-empty"
    save_env_value(ROBOT_CODE_ENV_KEY, robot_code)
    return True


def check_dingtalk_requirements() -> bool:
    """Combined deps (lazy-installed) + credentials check for setup/status callers."""
    return ensure_dingtalk_deps() and all(_credentials(None))


class DingTalkAdapter(BasePlatformAdapter):
    """Stream Mode adapter: the SDK keeps a long-lived WebSocket and messages arrive via a ChatbotHandler
    callback; replies go through the message's session_webhook (httpx) or, with ``card_template_id``, AI Cards."""

    MAX_MESSAGE_LENGTH = MAX_MESSAGE_LENGTH

    @property
    def SUPPORTS_MESSAGE_EDITING(self) -> bool:
        """Edits only exist with AI Cards; the gateway gates streaming cursor/edit on this."""
        return bool(self._card_template_id and self._card_sdk)

    REQUIRES_EDIT_FINALIZE = SUPPORTS_MESSAGE_EDITING  # AI Cards need an explicit ``finalize=True`` edit to close the streaming indicator

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform("dingtalk"))
        extra = config.extra or {}
        self._client_id, self._client_secret = _credentials(extra)
        # Group-chat gating; mention state is the SDK's structured ``is_in_at_list``, not text parsing.
        self._mention_patterns: list[re.Pattern] = self._compile_mention_patterns()
        self._allowed_users: set[str] = {item.lower() for item in self._csv_setting("allowed_users", "DINGTALK_ALLOWED_USERS")}
        self._stream_client = self._stream_task = self._http_client = self._card_sdk = self._robot_sdk = None
        # SDK thread isolation (see _sdk_thread_main): the SDK's start() runs on a worker
        # thread with its own loop; the adapter loop only awaits its completion event.
        self._sdk_thread: Optional[threading.Thread] = None
        self._sdk_thread_loop: Optional[asyncio.AbstractEventLoop] = None
        self._sdk_thread_exc: Optional[BaseException] = None
        self._sdk_thread_wakeup: Optional[asyncio.Event] = None
        self._fatal_pending_notify = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._robot_code, self._robot_code_pinned = _robot_code_setting(extra, self._client_id)
        self._dedup = MessageDeduplicator(max_size=1000)
        self._session_webhooks: dict[str, tuple[str, int]] = {}  # chat_id -> (webhook, expired_time_ms)
        self._message_contexts: dict[str, Any] = {}  # chat_id -> last inbound ChatbotMessage (per-chat: no clobber)
        self._reply_targets: dict[str, tuple[str, str]] = {}  # message_id -> (sender_staff_id, sender_nick) for @-mentions
        self._card_template_id: Optional[str] = extra.get("card_template_id")
        self._done_emoji_fired: set[str] = set()  # chats whose Done reaction fired this turn; reset per inbound
        # Open streaming cards: chat_id -> {out_track_id: last_content}. ``edit_message(finalize=False)``
        # re-opens a finalized card, so we track them and auto-close as siblings on the next ``send()``.
        self._streaming_cards: dict[str, dict[str, str]] = {}
        self._bg_tasks: set[asyncio.Task] = set()  # fire-and-forget emoji tasks, kept referenced (GC) + cancellable

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        """Connect to DingTalk via Stream Mode."""
        for ok, problem in ((DINGTALK_STREAM_AVAILABLE, "dingtalk-stream not installed. Run: pip install 'dingtalk-stream>=0.20'"),
                            (HTTPX_AVAILABLE, "httpx not installed. Run: pip install httpx"),
                            (self._client_id and self._client_secret, "DINGTALK_CLIENT_ID and DINGTALK_CLIENT_SECRET required")):
            if not ok:
                logger.warning("[%s] " + problem, self.name)
                return False
        try:
            from gateway.platforms._http_client_limits import platform_httpx_limits  # tighter keepalive: idle CLOSE_WAIT drains promptly
            self._http_client = httpx.AsyncClient(timeout=30.0, limits=platform_httpx_limits())
            self._stream_client = dingtalk_stream.DingTalkStreamClient(dingtalk_stream.Credential(self._client_id, self._client_secret))
            _install_sdk_http_timeout_shim()
            _install_sdk_ws_ping_shim()
            if CARD_SDK_AVAILABLE:
                sdk_config = open_api_models.Config()
                sdk_config.protocol, sdk_config.region_id = "https", "central"
                if self._card_template_id:
                    self._card_sdk = dingtalk_card_client.Client(sdk_config)
                self._robot_sdk = dingtalk_robot_client.Client(sdk_config)  # needed for media download even without cards
                if self._card_template_id:
                    logger.info("[%s] Card SDK initialized with template: %s", self.name, self._card_template_id)
                else:
                    logger.info("[%s] Robot SDK initialized (media download)", self.name)
            self._stream_client.register_callback_handler(dingtalk_stream.ChatbotMessage.TOPIC, _IncomingHandler(self, asyncio.get_running_loop()))
            self._loop = asyncio.get_running_loop()
            self._stream_task = asyncio.create_task(self._run_stream())
            self._mark_connected()
            logger.info("[%s] Connected via Stream Mode", self.name)
            self._wire_plugin_handlers(self._stream_client)  # plugin-registered native handlers
            return True
        except Exception as e:
            logger.error("[%s] Failed to connect: %s", self.name, e)
            return False

    async def _run_stream(self) -> None:
        """Run the SDK stream client with auto-reconnection.

        dingtalk-stream's ``start()`` runs its own catch-all retry loop, so most
        errors never reach us: ``_SdkLogGuard`` collapses that loop's repeated
        log records, and a dingtalk-stream/websockets incompatibility (#24851)
        is handed to the gateway's reconnect watcher via ``_set_fatal_error``
        instead of retrying forever.  For errors that do escape ``start()``,
        exponential backoff (RECONNECT_BACKOFF) applies; after
        RECONNECT_CIRCUIT_BREAKER_TRIPS identical errors in a row the breaker
        trips and stays tripped (silent, RECONNECT_CIRCUIT_BREAKER_DELAY between
        attempts) until the error type changes.
        """
        sdk_logger = getattr(self._stream_client, "logger", None)
        if not isinstance(sdk_logger, logging.Logger):
            sdk_logger = logging.getLogger("dingtalk_stream.client")
        guard = _SdkLogGuard(self._on_sdk_error)
        sdk_logger.addFilter(guard)
        try:
            await self._run_stream_loop()
        finally:
            sdk_logger.removeFilter(guard)

    def _sdk_thread_main(self) -> None:
        """Worker body: run ``stream_client.start()`` on a private event loop.

        Teardown is bounded (``asyncio.wait(..., timeout=1.0)``): the SDK swallows
        ``CancelledError`` and keeps looping (stream.py ``except CancelledError:
        sleep(10); continue``), so an unbounded ``gather`` over cancelled tasks
        would never return and the thread would never die.
        """
        loop = asyncio.new_event_loop()
        self._sdk_thread_loop = loop
        self._sdk_thread_exc = None
        try:
            asyncio.set_event_loop(loop)
            if self._stream_client is None:
                raise RuntimeError("SDK worker started without a stream client (disconnect raced the start)")
            loop.run_until_complete(self._stream_client.start())
        except asyncio.CancelledError:
            pass
        except RuntimeError:
            # loop.stop() from the adapter side: "Event loop stopped before Future completed"
            pass
        except BaseException as e:
            self._sdk_thread_exc = e
        finally:
            self._teardown_worker_loop(loop)
            self._sdk_thread_loop = None
            self._notify_sdk_thread_done()

    def _teardown_worker_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Cancel and drain the worker loop's pending tasks, then close it."""
        try:
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.wait(pending, timeout=1.0))
        except Exception:
            logger.debug("[%s] SDK worker pending-task cleanup incomplete", self.name, exc_info=True)
        for closer in (loop.stop, loop.close):
            try:
                closer()
            except Exception:
                pass

    def _notify_sdk_thread_done(self) -> None:
        """Wake the adapter loop (last step of the worker, after all state writes)."""
        loop, ev = self._loop, self._sdk_thread_wakeup
        if loop is not None and not loop.is_closed() and ev is not None:
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass  # adapter loop closed during shutdown

    def _start_sdk_thread(self) -> bool:
        """Start the SDK worker thread; refuses while a predecessor is still alive
        (a stuck predecessor means we are still draining — reconnect next round)."""
        if self._sdk_thread is not None and self._sdk_thread.is_alive():
            logger.warning("[%s] previous SDK worker still alive; deferring (re)start", self.name)
            return False
        self._sdk_thread_exc = None
        self._sdk_thread = threading.Thread(
            target=self._sdk_thread_main, name="dingtalk-sdk-stream", daemon=True)
        self._sdk_thread.start()
        return True

    def _join_sdk_worker(self, thread: threading.Thread, join_timeout: float) -> bool:
        """Join the worker; on timeout re-arm the loop stop (it fires once the stuck
        synchronous call returns) and report the detach. True = thread stopped."""
        if thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=join_timeout)
            if thread.is_alive():
                loop = self._sdk_thread_loop
                if loop is not None and loop.is_running():
                    try:
                        loop.call_soon_threadsafe(loop.stop)  # re-arm for when the sync call returns
                    except RuntimeError:
                        pass
                logger.error(
                    "[%s] SDK worker did not stop within %.1fs (stuck in a synchronous SDK call?); "
                    "detaching — it will exit once the call returns and the stop lands",
                    self.name, join_timeout)
                return False
        return True

    def _stop_sdk_thread(self, join_timeout: float = 5.0) -> bool:
        """Stop the SDK worker at loop level. The SDK swallows task-level
        ``CancelledError``, so ``call_soon_threadsafe(loop.stop)`` is the only lever.
        Returns True when the thread stopped (or never ran); False when it was
        detached while stuck in a synchronous call — callers must then leave
        ``_stream_client`` untouched (the worker still references it).
        """
        loop = self._sdk_thread_loop
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass  # closed concurrently by the worker itself
        thread = self._sdk_thread
        if thread is None:
            return True
        if not self._join_sdk_worker(thread, join_timeout):
            return False
        self._sdk_thread = None
        return True

    async def _run_stream_loop(self) -> None:
        backoff_idx = 0
        consecutive_same_error = 0
        last_error_type: type | None = None
        while self._running:
            self._sdk_thread_wakeup = asyncio.Event()
            if not self._start_sdk_thread():
                await asyncio.sleep(1.0)  # predecessor draining; retry next round
                continue
            await self._sdk_thread_wakeup.wait()
            self._sdk_thread_wakeup = None
            if self._fatal_pending_notify:
                await self._notify_fatal_error()
                return
            exc = self._sdk_thread_exc
            if exc is None:
                continue  # clean exit (e.g. stop with no exception): reconnect
            if _is_sdk_incompat(exc):
                self._on_sdk_error(exc, cancel=False)
                await self._notify_fatal_error()
                return
            error_type = type(exc)
            if error_type is last_error_type:
                consecutive_same_error += 1
            else:
                consecutive_same_error = 1
                last_error_type = error_type
            if consecutive_same_error <= RECONNECT_CIRCUIT_BREAKER_TRIPS:
                logger.warning("[%s] Stream client error: %s", self.name, exc)
            elif consecutive_same_error == RECONNECT_CIRCUIT_BREAKER_TRIPS + 1:
                logger.error(
                    "[%s] Stream client error repeated %d times: %s — circuit breaker tripped; "
                    "retrying every %ds silently until the error changes.",
                    self.name, consecutive_same_error, exc, RECONNECT_CIRCUIT_BREAKER_DELAY,
                )
            if not self._running:
                return
            if consecutive_same_error > RECONNECT_CIRCUIT_BREAKER_TRIPS:
                await asyncio.sleep(RECONNECT_CIRCUIT_BREAKER_DELAY)
            else:
                delay = RECONNECT_BACKOFF[min(backoff_idx, len(RECONNECT_BACKOFF) - 1)]
                logger.info("[%s] Reconnecting in %ds...", self.name, delay)
                await asyncio.sleep(delay)
                backoff_idx += 1

    def _on_sdk_error(self, exc: BaseException, *, cancel: bool = True) -> None:
        """Called (sync, possibly from the SDK logger) with an SDK exception; hands off on incompat."""
        if not _is_sdk_incompat(exc) or getattr(self, "_fatal_error_code", None) == "dingtalk_stream_error":
            return
        msg = (f"dingtalk-stream cannot open its websocket with the installed websockets package ({exc}). "
               "Hermes pins dingtalk-stream==0.24.3 with websockets==15.0.1; reinstall the dingtalk extra "
               "so those versions are used (e.g. `pip install 'hermes-agent[dingtalk]'`).")
        logger.error("[%s] %s", self.name, msg)
        # Not retryable: only a reinstall + restart fixes it, and connect() returns True before the
        # socket exists, so a gateway reconnect would re-fail every watcher tick forever.
        self._set_fatal_error("dingtalk_stream_error", msg, retryable=False)
        if cancel:
            # The SDK runs on its worker thread now: flag the pending notify (the
            # stream loop hands it to _notify_fatal_error when the worker exits)
            # and stop the worker at loop level — the SDK swallows task-level
            # CancelledError, so cancelling the old _sdk_loop_task was a no-op.
            self._fatal_pending_notify = True
            loop = self._sdk_thread_loop
            if loop is not None and loop.is_running():
                try:
                    loop.call_soon_threadsafe(loop.stop)  # fires at the SDK's next await point
                except RuntimeError:
                    pass  # worker already closing its loop

    async def _quiet(self, coro, debug_fmt: str = "", *args) -> None:
        """Await *coro*, swallowing any exception (logged at debug as ``debug_fmt % (name, *args, exc)`` when given)."""
        try:
            await coro
        except Exception as e:
            if debug_fmt:
                logger.debug(debug_fmt, self.name, *args, e)

    async def disconnect(self) -> None:
        """Disconnect from DingTalk."""
        self._running = False
        self._mark_disconnected()
        # Stop the SDK worker first (loop-level stop + bounded join). Its teardown
        # cancels the websocket task, which triggers the SDK's own close path, so
        # the old direct websocket.close() call is gone (it raced the worker).
        stopped = self._stop_sdk_thread(5.0)
        if self._stream_task:
            if stopped and self._stream_client is not None and hasattr(self._stream_client, "close"):
                # Only touch the client when the worker no longer references it; a
                # detached worker (stuck in a sync call) still owns the client.
                await self._quiet(asyncio.to_thread(self._stream_client.close))  # sync close() may block on I/O
            self._stream_task.cancel()
            try:
                await asyncio.wait_for(self._stream_task, timeout=5.0)
            except (TimeoutError, asyncio.CancelledError):
                logger.debug("[%s] stream task did not exit cleanly during disconnect", self.name)
            self._stream_task = None
        for task in list(self._bg_tasks):
            task.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        # Finalize open streaming cards BEFORE the HTTP client closes so they don't stay stuck
        # in streaming state after a gateway restart. Outer try guards the token fetch.
        for _chat_id in list(self._streaming_cards):
            await self._quiet(self._close_streaming_siblings(_chat_id), "[%s] Failed to finalize streaming card on disconnect for %s: %s", _chat_id)
        if self._http_client:
            await self._http_client.aclose()
        self._http_client = self._stream_client = None
        for store in (self._session_webhooks, self._message_contexts, self._reply_targets, self._streaming_cards, self._done_emoji_fired, self._dedup, self._bg_tasks):
            store.clear()
        logger.info("[%s] Disconnected", self.name)

    def _csv_setting(self, key: str, env_name: str) -> set[str]:
        """List/CSV setting from config.extra[key], falling back to the env var."""
        return _csv_set(_extra_or_secret(self.config.extra, key, env_name, blank_is_unset=False))

    def _dingtalk_require_mention(self) -> bool:
        """Whether group chats require an explicit bot trigger."""
        configured = _extra_or_secret(self.config.extra, "require_mention", "DINGTALK_REQUIRE_MENTION", "false", blank_is_unset=False)
        return configured.lower() in _TRUTHY if isinstance(configured, str) else bool(configured)

    def _dingtalk_allowed_chats(self) -> set[str]:
        """Group chat whitelist; non-empty = hard gate even when @mentioned. DMs never filtered."""
        return self._csv_setting("allowed_chats", "DINGTALK_ALLOWED_CHATS")

    def _dingtalk_group_allowed_chats(self) -> set[str]:
        """Group chats whose members are authorized without adding each user to the DM allowlist."""
        return self._csv_setting("group_allowed_chats", "DINGTALK_GROUP_ALLOWED_CHATS")

    def _compile_mention_patterns(self) -> list[re.Pattern]:
        """Compile optional regex wake-word patterns (config list, or env as JSON / lines / CSV)."""
        patterns = (self.config.extra or {}).get("mention_patterns")
        if patterns is None and (raw := str(_get_scoped_secret("DINGTALK_MENTION_PATTERNS", "") or "").strip()):
            try:
                patterns = json.loads(raw)
            except Exception:
                patterns = [part.strip() for part in raw.splitlines() if part.strip()]
                if not patterns:
                    patterns = [part.strip() for part in raw.split(",") if part.strip()]
        if patterns is None:  # return before touching ``self.name`` on the no-patterns path (historical parity)
            return []
        return compile_mention_patterns(patterns, log_prefix=self.name, platform_label="dingtalk", display_label="DingTalk", logger_=logger)

    def _is_user_allowed(self, sender_id: str, sender_staff_id: str, *, chat_id: str = "", is_group: bool = False) -> bool:
        if is_group and chat_id and chat_id in self._dingtalk_group_allowed_chats():
            return True
        if not self._allowed_users or "*" in self._allowed_users:
            return True
        return bool(({(sender_id or "").lower(), (sender_staff_id or "").lower()} - {""}) & self._allowed_users)

    def _message_matches_mention_patterns(self, text: str) -> bool:
        return bool(text and self._mention_patterns) and any(p.search(text) for p in self._mention_patterns)

    def _should_process_message(self, message: ChatbotMessage, text: str, is_group: bool, chat_id: str) -> bool:
        """Group trigger rules (DMs always pass; ``allowed_users`` is enforced earlier): ``allowed_chats`` is a hard
        gate, then any of free_response_chats / require_mention off / @mentioned (SDK ``is_in_at_list``) / wake-word."""
        if not is_group:
            return True
        allowed = self._dingtalk_allowed_chats()
        if allowed and chat_id and chat_id not in allowed:
            return False
        return (
            bool(chat_id and chat_id in self._csv_setting("free_response_chats", "DINGTALK_FREE_RESPONSE_CHATS"))
            or not self._dingtalk_require_mention()
            or bool(getattr(message, "is_in_at_list", False))
            or self._message_matches_mention_patterns(text)
        )

    def _spawn_bg(self, coro) -> None:
        """Start a fire-and-forget coroutine and track it for cleanup."""
        self._bg_tasks.add(task := asyncio.create_task(coro))
        task.add_done_callback(self._bg_tasks.discard)

    async def _close_streaming_siblings(self, chat_id: str) -> None:
        """Finalize open streaming cards for this chat at the start of every ``send()`` — the gateway has no "turn end" signal, so this is what closes lingering tool-progress cards."""
        cards = self._streaming_cards.pop(chat_id, None)
        token = await self._get_access_token() if cards else None
        for out_track_id, last_content in list(cards.items()) if token else ():
            try:
                await self._stream_card_content(out_track_id, token, last_content, finalize=True)
                logger.debug("[%s] AI Card sibling closed: %s", self.name, out_track_id)
            except Exception as e:
                logger.debug("[%s] Sibling close failed for %s: %s", self.name, out_track_id, e)

    def _fire_done_reaction(self, chat_id: str) -> None:
        """Swap 🤔Thinking → 🥳Done on the original user message; idempotent per chat_id."""
        if chat_id in self._done_emoji_fired:
            return
        self._done_emoji_fired.add(chat_id)
        msg = self._message_contexts.get(chat_id)
        msg_id, conversation_id = (getattr(msg, "message_id", None) or "", getattr(msg, "conversation_id", None) or "") if msg else ("", "")
        if not (msg_id and conversation_id):
            return
        async def _swap() -> None:
            await self._send_emotion(msg_id, conversation_id, t("platform.dingtalk.emotion.thinking"), recall=True)
            await self._send_emotion(msg_id, conversation_id, t("platform.dingtalk.emotion.done"), recall=False)
        self._spawn_bg(_swap())

    def _adopt_inbound_robot_code(self, message: ChatbotMessage) -> bool:
        """Take the ``robotCode`` an allowlisted inbound message was addressed to, once, when none is configured.

        The client id stands in until then, and DingTalk rejects that stand-in on OpenAPI pushes
        (cron delivery, startup notification). Runs only past the allowlist in ``_on_message``.

        Contract:
          Preconditions: called for an inbound message that passed ``_is_user_allowed``
          Postconditions: returns True iff ``_robot_code`` changed; a value that fails to persist
                         still holds for this process (the next inbound re-pins it)
        """
        inbound = str(getattr(message, "robot_code", None) or "")
        if not inbound or self._robot_code_pinned or inbound == self._robot_code:
            return False
        self._robot_code, self._robot_code_pinned = inbound, True
        try:
            pinned = _pin_robot_code(inbound)
        except Exception as exc:
            pinned = False
            logger.warning("[%s] Adopted robotCode from an inbound message but could not pin it to %s: %s",
                           self.name, ROBOT_CODE_ENV_KEY, exc)
        if pinned:
            logger.warning("[%s] The client id was rejected as robotCode; adopted the inbound one and pinned it to %s",
                           self.name, ROBOT_CODE_ENV_KEY)
        return True

    async def _on_message(self, message: ChatbotMessage) -> None:
        """Process an incoming DingTalk chatbot message."""
        msg_id = getattr(message, "message_id", None) or uuid.uuid4().hex
        if self._dedup.is_duplicate(msg_id):
            return logger.debug("[%s] Duplicate message %s, skipping", self.name, msg_id)
        conversation_id, sender_id, sender_nick, sender_staff_id = (getattr(message, k, "") or "" for k in ("conversation_id", "sender_id", "sender_nick", "sender_staff_id"))
        is_group = str(getattr(message, "conversation_type", "1")) == "2"
        sender_nick = sender_nick or sender_id
        chat_id = conversation_id or sender_id
        if not self._is_user_allowed(sender_id, sender_staff_id, chat_id=chat_id, is_group=is_group):
            if is_group and getattr(message, "is_in_at_list", False):
                logger.info(
                    "[%s] Dropping @mention from non-allowlisted user sender=%s chat=%s",
                    self.name, _identifier_digest(sender_staff_id or sender_id), _identifier_digest(chat_id),
                )
            return logger.debug("[%s] Dropping message from non-allowlisted user staff_id=%s sender_id=%s", self.name, sender_staff_id, sender_id)
        self._adopt_inbound_robot_code(message)
        if not self._should_process_message(message, self._extract_text(message) or "", is_group, chat_id):  # wake-word gate needs text early
            return logger.debug("[%s] Dropping group message that failed mention gate message_id=%s chat_id=%s", self.name, msg_id, chat_id)
        # Per-chat context; reset the Done marker so this message gets its own Thinking→Done cycle.
        if chat_id:
            self._message_contexts[chat_id] = message
            self._done_emoji_fired.discard(chat_id)
        if msg_id and sender_staff_id:
            if len(self._reply_targets) >= _REPLY_TARGETS_MAX:
                self._reply_targets.pop(next(iter(self._reply_targets)))
            self._reply_targets[msg_id] = (sender_staff_id, sender_nick)
        session_webhook = getattr(message, "session_webhook", None) or ""
        if session_webhook and chat_id and _DINGTALK_WEBHOOK_RE.match(session_webhook):
            if len(self._session_webhooks) >= _SESSION_WEBHOOKS_MAX:
                self._session_webhooks.pop(next(iter(self._session_webhooks)))  # evict oldest (dict is non-empty here)
            self._session_webhooks[chat_id] = (session_webhook, getattr(message, "session_webhook_expired_time", 0) or 0)
        await self._resolve_media_codes(message)  # download codes -> URLs so vision tools can use them
        text = self._extract_text(message)
        msg_type, media_urls, media_types = self._extract_media(message)
        if not text and not media_urls:
            return logger.debug("[%s] Empty message, skipping", self.name)
        source = self.build_source(chat_id=chat_id, chat_name=getattr(message, "conversation_title", None), chat_type="group" if is_group else "dm",
                                   user_id=sender_id, user_name=sender_nick, user_id_alt=sender_staff_id if sender_staff_id else None,
                                   message_id=msg_id)
        create_at = getattr(message, "create_at", None)
        try:
            timestamp = datetime.fromtimestamp(int(create_at) / 1000, tz=UTC) if create_at else datetime.now(tz=UTC)
        except (ValueError, OSError, TypeError):
            timestamp = datetime.now(tz=UTC)
        logger.debug("[%s] Message from %s in %s: %s", self.name, sender_nick, chat_id[:20] if chat_id else "?", text[:80] if text else "(media)")
        await self.handle_message(MessageEvent(text=text, message_type=msg_type, source=source, message_id=msg_id, raw_message=message,
                                               media_urls=media_urls, media_types=media_types, timestamp=timestamp))

    _extract_text = staticmethod(extract_text)

    def _extract_media(self, message: ChatbotMessage):
        return extract_media(message)

    async def _proactive_openapi_push(self, chat_id: str, content: str, at_all: bool, metadata: dict) -> Optional[SendResult]:
        """Robot-API proactive push — the fallback when no session webhook exists.

        Stream-mode session webhooks only exist right after an inbound message, so cron
        delivery (no inbound context) always fails the webhook path; the robot OpenAPI sends
        by conversation instead.

        Contract:
          Preconditions: ``chat_id`` is an OpenAPI conversation id (``cid`` prefix); the
            adapter holds app credentials and an initialized HTTP/stream client.
          Postconditions: returns ``SendResult`` with ``success=True`` iff DingTalk accepted
            the message (HTTP < 300); a DM needs a recipient staff id from conversation
            history or ``metadata["user_id"]``; returns ``None`` when no proactive path
            applies (caller falls through to its original error — never fakes success).
        """
        if not (chat_id.startswith("cid") and self._client_id and self._client_secret and self._http_client and self._stream_client):
            return None
        message = self._message_contexts.get(chat_id)
        is_group = str(getattr(message, "conversation_type", "1")) == "2"
        if message is None and not is_group and chat_id.startswith("cid") and not str(metadata.get("user_id") or "").strip():
            # Cold start (gateway startup notification / cron before any inbound): no
            # context to read conversation_type from and no DM recipient — a cid… home
            # channel can only be pushed through the group OpenAPI; without this the DM
            # branch below returns None ("no proactive push path").
            is_group = True
        staff_id = getattr(message, "sender_staff_id", "") or ""
        meta_user = str(metadata.get("user_id") or "")
        if not is_group and not staff_id and meta_user and not meta_user.startswith("$:"):
            staff_id = meta_user  # home-channel delivery: the gateway injects home.user_id
        if not is_group and not staff_id:
            return None  # a DM push needs a recipient staff id; nothing to key oToMessages on
        token = await self._get_access_token()
        if not token:
            return None
        msg_param = json.dumps({"title": self._preview_title(content), "text": self._normalize_markdown(content[: self.MAX_MESSAGE_LENGTH])})
        if is_group:
            url = "https://api.dingtalk.com/v1.0/robot/groupMessages/send"
            payload: dict[str, Any] = {"msgParam": msg_param, "msgKey": "sampleMarkdown", "openConversationId": chat_id, "robotCode": self._robot_code}
            if at_all:
                logger.debug("[%s] [[at-all]] dropped on OpenAPI group push (unsupported by sampleMarkdown)", self.name)
        else:
            url = "https://api.dingtalk.com/v1.0/robot/oToMessages/batchSend"
            payload = {"msgParam": msg_param, "msgKey": "sampleMarkdown", "robotCode": self._robot_code, "userIds": [staff_id]}
        logger.debug("[%s] Proactive OpenAPI push to %s (%s)", self.name, _identifier_digest(chat_id), "group" if is_group else "dm")
        try:
            resp = await self._http_client.post(url, json=payload, headers={"x-acs-dingtalk-access-token": token}, timeout=15.0)
            if resp.status_code < 300:
                logger.info("[%s] Proactive push delivered via OpenAPI (%s)", self.name, "group" if is_group else "dm")
                return SendResult(success=True, message_id=uuid.uuid4().hex[:12])
            logger.warning("[%s] OpenAPI push failed HTTP %d: %s", self.name, resp.status_code, resp.text[:200])
            return SendResult(success=False, error=f"OpenAPI push HTTP {resp.status_code}: {resp.text[:200]}")
        except httpx.TimeoutException:
            return SendResult(success=False, error="Timeout on DingTalk OpenAPI push")
        except Exception as e:
            logger.error("[%s] OpenAPI push error: %s", self.name, e, exc_info=True)
            return SendResult(success=False, error=str(e))

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """Send a reply via AI Card (when configured) or DingTalk session webhook markdown."""
        metadata = metadata or {}
        # ``[[at-all]]``: repo-commit announcements @ everyone (profile skill convention). Strip the
        # marker here — before truncation — so it can never leak as literal text nor be cut in half;
        # it converts to ``at.isAtAll`` in the webhook payload. AI Card has no @-all equivalent, so a
        # marked message must take the webhook path even when a card is configured.
        at_all = False
        stripped_tail = content.rstrip() if content else ""
        if stripped_tail.endswith("[[at-all]]"):
            content = stripped_tail[: -len("[[at-all]]")].rstrip()
            at_all = True
        if at_all and not content:
            return SendResult(success=False, error="[[at-all]] marker on an empty message")
        logger.debug("[%s] send() chat_id=%s card_enabled=%s at_all=%s", self.name, chat_id,
                     bool(self._card_template_id and self._card_sdk), at_all)
        session_webhook = metadata.get("session_webhook") or (self._get_valid_webhook(chat_id) or ("",))[0]
        if not session_webhook:
            proactive = await self._proactive_openapi_push(chat_id, content, at_all, metadata)
            if proactive is not None:
                return proactive
            logger.warning("[%s] No valid session_webhook for chat_id=%s and no proactive push path", self.name, _identifier_digest(chat_id))
            return SendResult(success=False, error="No valid session_webhook available. Reply must follow an incoming message.")
        if not self._http_client:
            return SendResult(success=False, error="HTTP client not initialized")
        current_message = self._message_contexts.get(chat_id)
        # ``reply_to`` is only set by base.py:_send_with_retry for the FINAL reply to an inbound message;
        # tool-progress, commentary and stream first-sends leave it None. It decides (1) finalize-on-create
        # (intermediate cards stay open so edits don't flicker) and (2) whether to fire the Done reaction.
        is_final_reply = reply_to is not None
        if self._card_template_id and current_message and self._card_sdk and not at_all:
            await self._close_streaming_siblings(chat_id)  # close lingering tool-progress cards before creating a new one
            result = await self._create_and_stream_card(chat_id, current_message, content, finalize=is_final_reply)
            if result and result.success:
                if is_final_reply:
                    self._fire_done_reaction(chat_id)
                else:  # keep open + track so the next send() auto-closes it, or edit_message(finalize=True) does
                    self._streaming_cards.setdefault(chat_id, {})[result.message_id] = content
                return result
            logger.warning("[%s] AI Card send failed, falling back to webhook", self.name)
        logger.debug("[%s] Sending via webhook", self.name)
        payload = {"msgtype": "markdown", "markdown": {"title": self._preview_title(content), "text": self._normalize_markdown(content[: self.MAX_MESSAGE_LENGTH])}}
        at_field: dict[str, Any] = {}
        target = self._reply_targets.get(reply_to) if reply_to else None
        if target and target[0]:
            at_field["atUserIds"] = [target[0]]  # @提问人: reply_to 锚定其入站消息,多人连问不 @ 错人
        if at_all:
            at_field["isAtAll"] = True  # @所有人: 知会全员 git pull,来自末尾 [[at-all]] 标记
        if at_field:
            payload["at"] = at_field
        try:
            resp = await self._http_client.post(session_webhook, json=payload, timeout=15.0)
            if resp.status_code < 300:
                if is_final_reply:
                    self._fire_done_reaction(chat_id)
                return SendResult(success=True, message_id=uuid.uuid4().hex[:12])
            logger.warning("[%s] Send failed HTTP %d: %s", self.name, resp.status_code, resp.text[:200])
            return SendResult(success=False, error=f"HTTP {resp.status_code}: {resp.text[:200]}")
        except httpx.TimeoutException:
            return SendResult(success=False, error="Timeout sending message to DingTalk")
        except Exception as e:
            logger.error("[%s] Send error: %s", self.name, e)
            return SendResult(success=False, error=str(e))

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        """DingTalk does not support typing indicators."""

    async def send_image(self, chat_id: str, image_url: str, caption: Optional[str] = None, reply_to: Optional[str] = None, metadata=None) -> SendResult:
        """Render a remote image inline via markdown (session webhook has no native attachments)."""
        image_block = f"![image]({image_url})"
        return await self.send(chat_id=chat_id, content=f"{caption}\n\n{image_block}" if caption else image_block, reply_to=reply_to, metadata=metadata)

    async def send_image_file(self, chat_id: str, image_path: str, caption: Optional[str] = None, reply_to: Optional[str] = None, metadata=None, **kwargs) -> SendResult:
        """Webhook replies cannot upload local images."""
        return SendResult(success=False, error=_NO_LOCAL_UPLOAD % ("image uploads", "media upload"))

    async def send_document(self, chat_id: str, file_path: str, caption: Optional[str] = None, file_name: Optional[str] = None, reply_to=None, metadata=None, **kwargs) -> SendResult:
        """Deliver text-readable files inline as a fenced code block; binaries keep the
        webhook-capability failure (session webhook cannot upload local files)."""
        payload = _read_inline_text(file_path)
        if payload is None:
            return SendResult(success=False, error=_NO_LOCAL_UPLOAD % ("file attachments", "message send"))
        text, truncated = payload
        display = file_name or os.path.basename(file_path)
        lang = _FENCE_LANGS.get(Path(file_path).suffix.lower(), "")
        note = "\n\n*（内容超长已截断）*" if truncated else ""
        body = f"{caption}\n\n" if caption else ""
        return await self.send(
            chat_id=chat_id,
            content=f"{body}📄 **{display}**\n\n```{lang}\n{text}\n```{note}",
            reply_to=reply_to, metadata=metadata)

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        """Return basic info about a DingTalk conversation."""
        return {"name": chat_id, "type": "group" if "group" in chat_id.lower() else "dm"}

    def _get_valid_webhook(self, chat_id: str) -> Optional[tuple[str, int]]:
        """Get a non-expired session webhook for chat_id (5-minute safety margin)."""
        info = self._session_webhooks.get(chat_id)
        expired_time_ms = info[1] if info else 0
        if expired_time_ms and expired_time_ms > 0 and int(datetime.now(tz=UTC).timestamp() * 1000) + 5 * 60 * 1000 >= expired_time_ms:
            self._session_webhooks.pop(chat_id, None)
            return None
        return info or None

    async def _create_and_stream_card(self, chat_id: str, message: Any, content: str, *, finalize: bool = True) -> Optional[SendResult]:
        """Create, deliver and stream an AI Card; ``finalize=False`` leaves it open for ``edit_message`` by out_track_id."""
        try:
            token = await self._get_access_token()
            if not token:
                return None
            out_track_id, models = f"hermes_{uuid.uuid4().hex[:12]}", dingtalk_card_models
            is_group = str(getattr(message, "conversation_type", "1")) == "2"
            sender_staff_id = getattr(message, "sender_staff_id", "") or ""
            create_request = models.CreateCardRequest(
                card_template_id=self._card_template_id, out_track_id=out_track_id, callback_type="STREAM",
                card_data=models.CreateCardRequestCardData(card_param_map={"content": ""}),
                im_group_open_space_model=models.CreateCardRequestImGroupOpenSpaceModel(support_forward=True),
                im_robot_open_space_model=models.CreateCardRequestImRobotOpenSpaceModel(support_forward=True))
            await self._sdk_call(self._card_sdk.create_card_with_options_async, create_request, models.CreateCardHeaders, token)
            if is_group:
                open_space_id = f"dtv1.card//IM_GROUP.{getattr(message, 'conversation_id', '') or ''}"
                deliver_model = {"im_group_open_deliver_model": models.DeliverCardRequestImGroupOpenDeliverModel(robot_code=self._robot_code)}
            elif sender_staff_id:
                open_space_id = f"dtv1.card//IM_ROBOT.{sender_staff_id}"
                deliver_model = {"im_robot_open_deliver_model": models.DeliverCardRequestImRobotOpenDeliverModel(space_type="IM_ROBOT")}
            else:
                return logger.warning("[%s] AI Card skipped: missing sender_staff_id for DM", self.name)
            deliver_request = models.DeliverCardRequest(out_track_id=out_track_id, user_id_type=1, open_space_id=open_space_id, **deliver_model)
            await self._sdk_call(self._card_sdk.deliver_card_with_options_async, deliver_request, models.DeliverCardHeaders, token)
            await self._stream_card_content(out_track_id, token, content, finalize=finalize)
            logger.info("[%s] AI Card %s: %s", self.name, "created+finalized" if finalize else "created (streaming)", out_track_id)
            return SendResult(success=True, message_id=out_track_id)
        except Exception as e:
            logger.warning("[%s] AI Card create failed: %s\n%s", self.name, e, traceback.format_exc())
            return None

    async def edit_message(self, chat_id: str, message_id: str, content: str, *, finalize: bool = False) -> SendResult:
        """Stream updated content to an AI Card; ``message_id`` is the creating ``send()``'s out_track_id (callers track their own ids so parallel flows on one chat don't interfere)."""
        if not self.SUPPORTS_MESSAGE_EDITING:
            return SendResult(success=False, error="AI Cards are not configured for message editing")
        token = await self._get_access_token() if message_id else None
        if not token:
            return SendResult(success=False, error="message_id required" if not message_id else "No access token")
        try:
            await self._stream_card_content(message_id, token, content, finalize=finalize)
            if finalize:  # canonical "response ended" signal from the stream consumer's final edit
                self._streaming_cards.get(chat_id, {}).pop(message_id, None)
                if not self._streaming_cards.get(chat_id):
                    self._streaming_cards.pop(chat_id, None)
                logger.debug("[%s] AI Card finalized (edit): %s", self.name, message_id)
                self._fire_done_reaction(chat_id)
            else:  # non-final edit reopens the card into streaming state — track for sibling close
                self._streaming_cards.setdefault(chat_id, {})[message_id] = content
            return SendResult(success=True, message_id=message_id)
        except Exception as e:
            logger.warning("[%s] Card edit failed: %s", self.name, e)
            return SendResult(success=False, error=str(e))

    @staticmethod
    async def _sdk_call(method, request, headers_cls, token: str):
        """``await method(request, headers_cls(token), RuntimeOptions())`` — the alibabacloud SDK call shape."""
        return await method(request, headers_cls(x_acs_dingtalk_access_token=token), tea_util_models.RuntimeOptions())

    async def _stream_card_content(self, out_track_id: str, token: str, content: str, finalize: bool = False) -> None:
        """Stream content to an existing AI Card."""
        stream_request = dingtalk_card_models.StreamingUpdateRequest(
            out_track_id=out_track_id, guid=str(uuid.uuid4()), key="content", content=content[: self.MAX_MESSAGE_LENGTH],
            is_full=True, is_finalize=finalize, is_error=False,
        )
        await self._sdk_call(self._card_sdk.streaming_update_with_options_async, stream_request, dingtalk_card_models.StreamingUpdateHeaders, token)

    async def _get_access_token(self) -> Optional[str]:
        """Get access token via the SDK's cached (sync, requests-based) getter."""
        if not self._stream_client:
            return None
        try:
            return await asyncio.to_thread(self._stream_client.get_access_token)
        except Exception as e:
            logger.error("[%s] Failed to get access token: %s", self.name, e)
            return None

    async def _send_emotion(self, open_msg_id: str, open_conversation_id: str, emoji_name: str, *, recall: bool = False) -> None:
        """Add (or recall) an emoji reaction on a message."""
        if not self._robot_sdk or not open_msg_id or not open_conversation_id:
            return
        action = "recall" if recall else "reply"
        try:
            token = await self._get_access_token()
            if not token:
                logger.warning("[%s] _send_emotion %s %s skipped: no access token", self.name, action, emoji_name)
                return
            text_emotion_cls, request_cls, headers_cls, sdk_method = _EMOTION_SDK[recall]
            text_emotion = getattr(dingtalk_robot_models, text_emotion_cls)(emotion_id=_EMOTION_ID, emotion_name=emoji_name, text=emoji_name, background_id=_EMOTION_BG)
            request = getattr(dingtalk_robot_models, request_cls)(robot_code=self._robot_code, open_msg_id=open_msg_id, open_conversation_id=open_conversation_id,
                                                                  emotion_type=2, emotion_name=emoji_name, text_emotion=text_emotion)
            await self._sdk_call(getattr(self._robot_sdk, sdk_method), request, getattr(dingtalk_robot_models, headers_cls), token)
            logger.info("[%s] _send_emotion: %s %s on msg=%s", self.name, action, emoji_name, open_msg_id[:24])
        except Exception:
            logger.warning("[%s] _send_emotion %s failed", self.name, action, exc_info=True)

    async def _resolve_media_codes(self, message: ChatbotMessage) -> None:
        """Resolve download codes in the message to real URLs (in place, in parallel)."""
        token = await self._get_access_token()
        if not token:
            return
        robot_code = getattr(message, "robot_code", None) or self._client_id
        pairs = [(getattr(obj, key, None) if hasattr(obj, key) else obj.get(key), obj, key) for obj, key in collect_download_codes(message)]
        tasks = [self._fetch_download_url(code, robot_code, token, obj, key) for code, obj, key in pairs if code]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _fetch_download_url(self, code: str, robot_code: str, token: str, obj, key: str) -> None:
        """Fetch the download URL for one code via the robot SDK and write it back to ``obj[key]``."""
        if not self._robot_sdk:
            return logger.warning("[%s] Robot SDK not initialized, cannot resolve media code", self.name)
        try:
            response = await self._sdk_call(self._robot_sdk.robot_message_file_download_with_options_async,
                                            dingtalk_robot_models.RobotMessageFileDownloadRequest(download_code=code, robot_code=robot_code),
                                            dingtalk_robot_models.RobotMessageFileDownloadHeaders, token)
            body = response.body if response else None
            url = getattr(body, "download_url", None) if body else None
            if not body:
                logger.warning("[%s] Failed to download media: empty response for code %s", self.name, code)
            elif url and hasattr(obj, key):
                setattr(obj, key, url)
            elif url and isinstance(obj, dict):
                obj[key] = url
        except Exception as e:
            logger.error("[%s] Error resolving media code %s: %s", self.name, code, e)

    @staticmethod
    def _normalize_markdown(text: str) -> str:
        """Work around DingTalk renderer quirks: blank line before numbered lists, dedent ``` fences."""
        lines = text.split("\n")
        out = []
        for i, line in enumerate(lines):
            prev = lines[i - 1].strip() if i > 0 else ""
            if prev and _NUMBERED_RE.match(line.strip()) and not _NUMBERED_RE.match(prev):
                out.append("")
            out.append(line.lstrip() if line.strip().startswith("```") else line)
        return "\n".join(out)

    @staticmethod
    def _preview_title(content: str, *, limit: int = 40, fallback: str = "Hermes") -> str:
        """Derive a plain-text webhook title from the reply's first line.

        DingTalk shows the markdown ``title`` (not ``text``) in notifications and
        conversation-list previews, so it must preview the reply itself. Markdown
        emphasis/heading markers are stripped because the title renders as plain text.

        Contract: returns a non-empty string of at most ``limit`` characters for any
        input, including empty/whitespace-only content (falls back to ``fallback``).
        """
        first_line = content.strip().split("\n", 1)[0]
        for marker in ("**", "#", "`", ">", "- "):
            first_line = first_line.replace(marker, "")
        first_line = " ".join(first_line.split())
        return (first_line[:limit] or fallback).strip() or fallback


class _IncomingHandler(dingtalk_stream.ChatbotHandler if DINGTALK_STREAM_AVAILABLE else object):
    """ChatbotHandler forwarding to the adapter (SDK >= 0.20: async ``process()`` gets a CallbackMessage ``.data`` dict)."""

    def __init__(self, adapter: DingTalkAdapter, loop: Optional[asyncio.AbstractEventLoop] = None):
        if DINGTALK_STREAM_AVAILABLE:
            super().__init__()
        self._adapter, self._loop = adapter, loop

    def pre_start(self) -> None:
        """No-op hook the SDK calls on every handler before opening the WebSocket (missing → AttributeError)."""
        return

    async def process(self, message: CallbackMessage):
        """Convert to ChatbotMessage and hand it to the adapter loop; ACK immediately
        (blocking would stall SDK heartbeats). This coroutine runs on the SDK worker
        thread's private loop, so all adapter work is bounced back to the gateway
        loop via ``call_soon_threadsafe`` — tasks spawned here would otherwise die
        with the worker loop on every reconnect."""
        try:
            data = json.loads(message.data) if isinstance(message.data, str) else message.data
            chatbot_msg = ChatbotMessage.from_dict(data)
            data = data if isinstance(data, dict) else {}  # backfill fields from_dict() may not map (names vary across SDK versions)
            webhook = data.get("sessionWebhook") or data.get("session_webhook") or ""
            if webhook and not getattr(chatbot_msg, "session_webhook", None):
                chatbot_msg.session_webhook = webhook
            if not getattr(chatbot_msg, "is_in_at_list", False) and data.get("isInAtList"):
                chatbot_msg.is_in_at_list = True
            msg_id, conversation_id = getattr(chatbot_msg, "message_id", None) or "", getattr(chatbot_msg, "conversation_id", None) or ""

            def _dispatch_on_adapter_loop() -> None:
                adapter = self._adapter
                if msg_id and conversation_id:
                    adapter._spawn_bg(adapter._send_emotion(msg_id, conversation_id, t("platform.dingtalk.emotion.thinking"), recall=False))
                adapter._spawn_bg(self._safe_on_message(chatbot_msg))

            loop = self._loop
            if loop is not None and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(_dispatch_on_adapter_loop)
                except RuntimeError:
                    logger.warning("[%s] gateway loop closed; dropping incoming message %s", self._adapter.name, msg_id or "<no-id>")
            else:
                logger.warning("[%s] gateway loop unavailable; dropping incoming message %s", self._adapter.name, msg_id or "<no-id>")
        except Exception:
            logger.exception("[%s] Error preparing incoming message", self._adapter.name)
            return AckMessage.STATUS_SYSTEM_EXCEPTION, "error"
        return AckMessage.STATUS_OK, "OK"

    async def _safe_on_message(self, chatbot_msg: ChatbotMessage) -> None:
        try:
            await self._adapter._on_message(chatbot_msg)
        except Exception:
            logger.exception("[%s] Error processing incoming message", self._adapter.name)


async def _standalone_send(pconfig, chat_id, message, *, thread_id=None, media_files=None, force_document=False):
    """Out-of-process delivery (standalone_sender_fn) via the static robot webhook (DINGTALK_WEBHOOK_URL / extra
    ``webhook_url``) — per-session webhooks aren't available to cron jobs."""
    try:
        import httpx
    except ImportError:
        return send_error("httpx not installed")
    # Scoped: the webhook URL carries the robot's access_token and IS the delivery target — a raw
    # environ read would post a secondary profile's cron output to the default profile's robot.
    webhook_url = (getattr(pconfig, "extra", {}) or {}).get("webhook_url") or _get_scoped_secret("DINGTALK_WEBHOOK_URL", "")
    if not webhook_url:
        return send_error("DingTalk not configured. Set DINGTALK_WEBHOOK_URL env var or webhook_url in dingtalk platform extra config.")
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(webhook_url, json={"msgtype": "text", "text": {"content": message}})
            resp.raise_for_status()
            data = resp.json()
        if data.get("errcode", 0) != 0:
            return send_error(f"DingTalk API error: {data.get('errmsg', 'unknown')}")
        return {"success": True, "platform": "dingtalk", "chat_id": chat_id}
    except Exception as e:  # httpx reads HTTPS_PROXY itself: the text may echo it
        try:  # send_message_tool._error redacts access_token from webhook URLs (lazy import avoids a circular)
            from gateway.outbound.send import _error as _redact_error
            return _redact_error(f"DingTalk send failed: {describe_proxy_error(e, env_proxy_for_redaction(webhook_url)) or e}")
        except Exception:
            return send_error(f"DingTalk send failed: {describe_proxy_error(e, env_proxy_for_redaction(webhook_url)) or e}")


def interactive_setup() -> None:
    """Configure DingTalk — QR scan (recommended) or manual credential entry."""
    from hermes_cli.config import save_env_value
    from hermes_cli.setup import prompt_choice
    from hermes_cli.cli_output import prompt, print_header, print_success, print_warning
    from hermes_cli.setup_platforms import declines_reconfigure
    print_header("DingTalk")
    if declines_reconfigure("DingTalk", "Reconfigure DingTalk?", "DINGTALK_CLIENT_ID"):
        return
    choices = ["QR Code Scan (Recommended, auto-obtain Client ID and Client Secret)", "Manual Input (Client ID and Client Secret)"]
    result = None
    if prompt_choice("Choose setup method", choices, default=0) == 0:
        try:
            from hermes_cli.dingtalk_auth import dingtalk_qr_auth
            result = dingtalk_qr_auth()
            if result is None:
                print_warning("QR auth incomplete, falling back to manual input.")
        except ImportError as exc:
            print_warning(f"QR auth module failed to load ({exc}), falling back to manual input.")
        if result is not None:
            for key, value in zip(("DINGTALK_CLIENT_ID", "DINGTALK_CLIENT_SECRET"), result):
                save_env_value(key, value)
            return print_success("DingTalk configured via QR scan!")
    _manual_credential_entry(prompt, save_env_value, print_success)


def _manual_credential_entry(prompt, save_env_value, print_success) -> None:
    client_id = prompt("DingTalk Client ID (app key)")
    if not client_id:
        return
    save_env_value("DINGTALK_CLIENT_ID", client_id)
    if client_secret := prompt("DingTalk Client Secret", password=True):
        save_env_value("DINGTALK_CLIENT_SECRET", client_secret)
    print_success("DingTalk credentials saved")


def _nested_allowed_users(yaml_cfg: dict, dingtalk_cfg: dict):
    """Allowlist from ``extra.allowed_users``: this block's own extra first, then ``gateway.platforms.dingtalk.extra`` and ``platforms.dingtalk.extra``."""
    _gw = yaml_cfg.get("gateway")
    containers = (_gw.get("platforms") if isinstance(_gw, dict) else None, yaml_cfg.get("platforms"))
    for holder in (dingtalk_cfg, *(c.get("dingtalk") if isinstance(c, dict) else None for c in containers)):
        _extra = holder.get("extra") if isinstance(holder, dict) else None
        if isinstance(_extra, dict) and _extra.get("allowed_users") is not None:
            return _extra.get("allowed_users")
    return None


_YAML_BRIDGE = (  # (yaml key, env var, kind) for apply_yaml_bridge
    ("require_mention", "DINGTALK_REQUIRE_MENTION", "lower"), ("mention_patterns", "DINGTALK_MENTION_PATTERNS", "json"),
    ("free_response_chats", "DINGTALK_FREE_RESPONSE_CHATS", "csv"), ("allowed_chats", "DINGTALK_ALLOWED_CHATS", "csv"),
    ("group_allowed_chats", "DINGTALK_GROUP_ALLOWED_CHATS", "csv"),
    ("allowed_users", "DINGTALK_ALLOWED_USERS", "csv"),
)


def _apply_yaml_config(yaml_cfg: dict, dingtalk_cfg: dict) -> dict | None:
    """``apply_yaml_config_fn`` (#24849): config.yaml dingtalk: keys → DINGTALK_* env (env wins; skipped under a
    multiplexed secondary profile's scope) + ``PlatformConfig.extra``. The docs put the allowlist at
    ``gateway.platforms.dingtalk.extra.allowed_users`` but gateway authz only consults DINGTALK_ALLOWED_USERS,
    so nested-only allowlists are bridged too."""
    cfg = dict(dingtalk_cfg)
    if cfg.get("allowed_users") is None:
        cfg["allowed_users"] = _nested_allowed_users(yaml_cfg, dingtalk_cfg)
    return _apply_yaml_bridge(cfg, _YAML_BRIDGE)



def _is_connected(config) -> bool:
    """Connected when client_id + client_secret are present (PlatformConfig.extra first, then env)."""
    return all(_credentials(getattr(config, "extra", {})))



def register(ctx) -> None:
    """Plugin entry point — called by the Hermes plugin system."""
    from . import gateway_env  # env -> GatewayConfig bridge (gateway.config_env)
    ctx.register_platform(
        standalone_send=StandaloneSendPolicy(text_direct=True),
        name="dingtalk", label="DingTalk", adapter_factory=DingTalkAdapter, check_fn=dingtalk_deps_present,
        dashboard_description="Connect Hermes to DingTalk groups (钉钉).",
        docs_url="https://open.dingtalk.com/document/orgapp/the-robot-development-process",
        dashboard_env_vars=("DINGTALK_CLIENT_ID", "DINGTALK_CLIENT_SECRET"),
        ensure_deps_fn=ensure_dingtalk_deps, is_connected=_is_connected, validate_config=_is_connected,
        required_env=["DINGTALK_CLIENT_ID", "DINGTALK_CLIENT_SECRET"], install_hint="pip install 'dingtalk-stream>=0.20' httpx",
        setup_fn=interactive_setup, apply_yaml_config_fn=_apply_yaml_config, cron_deliver_env_var="DINGTALK_HOME_CHANNEL",
        standalone_sender_fn=_standalone_send, emoji="🐳", allow_update_command=True,
        display_tier="low",
        env_overrides=gateway_env.ENV_OVERRIDES,
        env_enable_credentials=gateway_env.ENV_ENABLE_CREDENTIALS, **gateway_env.AUTHZ,
    )
