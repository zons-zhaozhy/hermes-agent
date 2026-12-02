"""Home-channel notices must carry the home channel's identity for DIRECT transports too.

Regression: a DingTalk DM home channel (no thread) sent the gateway startup notice with
``metadata=None``. The adapter cannot resolve the DM recipient and falls into the cold-start
group push against a 1:1 ``cid``; DingTalk answers ``resource.not.found: robot 不存在``
(gateway.log 2026-12-02 00:58:39) although the same robotCode + home user_id deliver fine
through ``oToMessages/batchSend``. The identity injection already existed for RELAY
transports and on the ordinary outbound path (``gateway/delivery.py``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock

from gateway.config import HomeChannel, Platform
from gateway.platforms.base import SendResult
from gateway.run_notifications import GatewayNotificationsMixin
from gateway.run_profile_home import with_home_channel_identity
from gateway.run_shutdown_home_notice import GatewayHomeShutdownNoticeMixin


def _home(**overrides: Any) -> HomeChannel:
    base = {"platform": Platform("dingtalk"), "chat_id": "cidDM==", "name": "dm", "user_id": "186218630535684769", "scope_id": "org-1"}
    base.update(overrides)
    return HomeChannel(**base)


def _no_thread(platform, chat_id, thread_id, *, adapter=None) -> Optional[dict]:
    """Mirror ``GatewayRunner._thread_metadata_for_target``: no thread_id -> no metadata."""
    return None if thread_id is None else {"thread_id": thread_id}


def _direct_transport() -> SimpleNamespace:
    return SimpleNamespace(is_relay=False, adapter=SimpleNamespace(send=AsyncMock(return_value=SendResult(success=True))),
                           send=AsyncMock(return_value=SendResult(success=True)))


class TestWithHomeChannelIdentity:
    def test_attaches_user_and_scope_onto_a_copy(self) -> None:
        merged = with_home_channel_identity({"thread_id": "t1"}, _home())
        assert merged == {"thread_id": "t1", "user_id": "186218630535684769", "scope_id": "org-1"}

    def test_none_without_identity_stays_none_so_bare_send_is_preserved(self) -> None:
        assert with_home_channel_identity(None, _home(user_id=None, scope_id=None)) is None

    def test_falsy_identity_values_are_dropped(self) -> None:
        assert with_home_channel_identity(None, _home(user_id="", scope_id=None)) is None


class TestSendHomeChannelMessage:
    def test_direct_dm_home_channel_receives_identity_metadata(self) -> None:
        runner = GatewayNotificationsMixin.__new__(GatewayNotificationsMixin)
        runner._thread_metadata_for_target = _no_thread  # type: ignore[method-assign]
        transport = _direct_transport()

        ok = asyncio.run(runner._send_home_channel_message(Platform("dingtalk"), _home(), transport, "hi", "failed %s %s %s"))

        assert ok is True
        # Identity present -> the send goes through the transport with the metadata attached
        # (a direct transport forwards it to adapter.send; the bare adapter call is only for
        # channels without identity, see the next test).
        transport.adapter.send.assert_not_awaited()
        transport.send.assert_awaited_once_with(Platform("dingtalk"), "cidDM==", "hi", metadata={"user_id": "186218630535684769", "scope_id": "org-1"})

    def test_direct_home_without_identity_keeps_the_bare_adapter_send(self) -> None:
        runner = GatewayNotificationsMixin.__new__(GatewayNotificationsMixin)
        runner._thread_metadata_for_target = _no_thread  # type: ignore[method-assign]
        transport = _direct_transport()

        asyncio.run(runner._send_home_channel_message(Platform("dingtalk"), _home(user_id=None, scope_id=None), transport, "hi", "failed %s %s %s"))

        transport.send.assert_not_awaited()
        transport.adapter.send.assert_awaited_once_with("cidDM==", "hi")

    def test_relay_transport_still_receives_identity_through_transport_send(self) -> None:
        runner = GatewayNotificationsMixin.__new__(GatewayNotificationsMixin)
        runner._thread_metadata_for_target = _no_thread  # type: ignore[method-assign]
        transport = _direct_transport()
        transport.is_relay = True

        asyncio.run(runner._send_home_channel_message(Platform("dingtalk"), _home(), transport, "hi", "failed %s %s %s"))

        transport.adapter.send.assert_not_awaited()
        transport.send.assert_awaited_once_with(Platform("dingtalk"), "cidDM==", "hi", metadata={"user_id": "186218630535684769", "scope_id": "org-1"})


class TestShutdownHomeNotice:
    def test_shutdown_home_notice_carries_identity_metadata(self) -> None:
        runner = GatewayHomeShutdownNoticeMixin.__new__(GatewayHomeShutdownNoticeMixin)
        runner._home_got_active_session_notice = lambda delivered: False  # type: ignore[method-assign]
        runner._home_shutdown_notice = None  # type: ignore[attr-defined]
        runner._served_home_channel_configs = lambda: [(None, Platform("dingtalk"), SimpleNamespace(home_channel=_home()))]  # type: ignore[method-assign]
        runner._notice_allowed = lambda platform, kind, cfg: True  # type: ignore[method-assign]
        runner._thread_metadata_for_target = _no_thread  # type: ignore[method-assign]
        runner.adapters = {Platform("dingtalk"): SimpleNamespace(send=AsyncMock(return_value=SendResult(success=True)))}  # type: ignore[attr-defined]
        runner._served_profile_homes = {}  # type: ignore[attr-defined]
        runner._send_shutdown_notice = AsyncMock(return_value=True)  # type: ignore[method-assign]

        asyncio.run(runner._notify_home_channels_of_shutdown("bye", set(), set(), skip_reason=None))

        runner._send_shutdown_notice.assert_awaited_once()
        assert runner._send_shutdown_notice.await_args.kwargs["metadata"] == {"user_id": "186218630535684769", "scope_id": "org-1"}
