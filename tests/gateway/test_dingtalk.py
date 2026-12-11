"""Tests for DingTalk platform adapter."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig

class _FakeDingTalkModel:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

class _FakeChatbotMessage(SimpleNamespace):
    @classmethod
    def from_dict(cls, data):
        data = data or {}
        return cls(
            message_id=data.get("msgId") or data.get("messageId") or data.get("message_id") or "",
            conversation_id=data.get("conversationId") or data.get("conversation_id") or "",
            conversation_type=str(data.get("conversationType") or data.get("conversation_type") or "1"),
            sender_id=data.get("senderId") or data.get("sender_id") or "",
            sender_staff_id=data.get("senderStaffId") or data.get("sender_staff_id") or data.get("senderId") or "",
            sender_nick=data.get("senderNick") or data.get("sender_nick") or "",
            text=data.get("text") or "",
            rich_text=data.get("richText") or data.get("rich_text"),
            rich_text_content=data.get("richTextContent") or data.get("rich_text_content"),
            session_webhook=data.get("sessionWebhook") or data.get("session_webhook") or "",
            session_webhook_expired_time=data.get("sessionWebhookExpiredTime") or data.get("session_webhook_expired_time") or 0,
            create_at=data.get("createAt") or data.get("create_at") or 0,
            at_users=data.get("atUsers") or data.get("at_users") or [],
            is_in_at_list=bool(data.get("isInAtList") or data.get("is_in_at_list")),
        )

@pytest.fixture(autouse=True)
def _fake_dingtalk_optional_sdks(monkeypatch):
    """Keep DingTalk adapter tests hermetic when optional SDKs are absent."""
    import plugins.platforms.dingtalk.adapter as dt

    card_models = SimpleNamespace(**{
        name: _FakeDingTalkModel
        for name in (
            "CreateCardRequest",
            "CreateCardRequestCardData",
            "CreateCardRequestImGroupOpenSpaceModel",
            "CreateCardRequestImRobotOpenSpaceModel",
            "CreateCardHeaders",
            "DeliverCardRequest",
            "DeliverCardRequestImGroupOpenDeliverModel",
            "DeliverCardRequestImRobotOpenDeliverModel",
            "DeliverCardHeaders",
            "StreamingUpdateRequest",
            "StreamingUpdateHeaders",
        )
    })
    robot_models = SimpleNamespace(**{
        name: _FakeDingTalkModel
        for name in (
            "RobotReplyEmotionRequestTextEmotion",
            "RobotReplyEmotionRequest",
            "RobotReplyEmotionHeaders",
            "RobotRecallEmotionRequestTextEmotion",
            "RobotRecallEmotionRequest",
            "RobotRecallEmotionHeaders",
            "RobotMessageFileDownloadRequest",
            "RobotMessageFileDownloadHeaders",
        )
    })

    monkeypatch.setattr(dt, "ChatbotMessage", _FakeChatbotMessage, raising=False)
    monkeypatch.setattr(
        dt,
        "AckMessage",
        SimpleNamespace(STATUS_OK=200, STATUS_SYSTEM_EXCEPTION=500),
        raising=False,
    )
    monkeypatch.setattr(dt, "tea_util_models", SimpleNamespace(RuntimeOptions=_FakeDingTalkModel), raising=False)
    monkeypatch.setattr(dt, "dingtalk_card_models", card_models, raising=False)
    monkeypatch.setattr(dt, "dingtalk_robot_models", robot_models, raising=False)

# ---------------------------------------------------------------------------
# Requirements check
# ---------------------------------------------------------------------------

class TestDingTalkRequirements:

    def test_returns_false_when_env_vars_missing(self, monkeypatch):
        monkeypatch.setattr(
            "plugins.platforms.dingtalk.adapter.DINGTALK_STREAM_AVAILABLE", True
        )
        monkeypatch.setattr("plugins.platforms.dingtalk.adapter.HTTPX_AVAILABLE", True)
        monkeypatch.delenv("DINGTALK_CLIENT_ID", raising=False)
        monkeypatch.delenv("DINGTALK_CLIENT_SECRET", raising=False)
        from plugins.platforms.dingtalk.adapter import check_dingtalk_requirements
        assert check_dingtalk_requirements() is False

# ---------------------------------------------------------------------------
# Adapter construction
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Send
# ---------------------------------------------------------------------------

class TestSend:

    @pytest.mark.asyncio
    async def test_send_posts_to_webhook(self):
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send(
            "chat-123", "Hello!",
            metadata={"session_webhook": "https://dingtalk.example/webhook"}
        )
        assert result.success is True
        mock_client.post.assert_called_once()
        call_args = mock_client.post.call_args
        assert call_args[0][0] == "https://dingtalk.example/webhook"
        payload = call_args[1]["json"]
        assert payload["msgtype"] == "markdown"
        assert payload["markdown"]["text"] == "Hello!"

    @pytest.mark.asyncio
    async def test_send_final_reply_at_mentions_questioner(self):
        """最终回复(reply_to 锚定提问人消息)payload 携带 at.atUserIds=提问人 staff_id。"""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._reply_targets["mid-1"] = ("staff-9", "赵治勇")  # 期望: reply_to=mid-1 → at staff-9

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send(
            "chat-123", "答案正文", reply_to="mid-1",
            metadata={"session_webhook": "https://dingtalk.example/webhook"},
        )
        assert result.success is True
        payload = mock_client.post.call_args[1]["json"]
        assert payload["at"] == {"atUserIds": ["staff-9"]}  # 期望: at 精确指向提问人

    @pytest.mark.asyncio
    async def test_send_intermediate_reply_has_no_at(self):
        """中间消息(reply_to=None)不得携带 at——未锚定提问人,@任何人都是错。"""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._reply_targets["mid-2"] = ("staff-8", "别人")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send(
            "chat-123", "进度提示", reply_to=None,
            metadata={"session_webhook": "https://dingtalk.example/webhook"},
        )
        assert result.success is True
        payload = mock_client.post.call_args[1]["json"]
        assert "at" not in payload  # 期望: 未锚定提问人的消息不带 at

    @pytest.mark.asyncio
    async def test_send_at_all_marker_stripped_and_is_at_all(self):
        """末尾 [[at-all]] 标记剥离为 at.isAtAll,正文零字面残留。"""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send(
            "chat-123", "处置完成报告正文\n\n[[at-all]]",
            metadata={"session_webhook": "https://dingtalk.example/webhook"},
        )
        assert result.success is True  # 期望: 标记消息正常发出
        payload = mock_client.post.call_args[1]["json"]
        assert payload["markdown"]["text"] == "处置完成报告正文"  # 期望: 标记剥离,无字面 [[at-all]]
        assert payload["at"] == {"isAtAll": True}  # 期望: 标记转为 @所有人

    @pytest.mark.asyncio
    async def test_send_at_all_marker_with_questioner_mentions_both(self):
        """repo 提交报告同时锚定提问人与 @所有人:atUserIds 与 isAtAll 并存。"""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._reply_targets["mid-3"] = ("staff-7", "刘军")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send(
            "chat-123", "修改完成\n[[at-all]]", reply_to="mid-3",
            metadata={"session_webhook": "https://dingtalk.example/webhook"},
        )
        assert result.success is True
        payload = mock_client.post.call_args[1]["json"]
        assert payload["at"] == {"atUserIds": ["staff-7"], "isAtAll": True}  # 期望: 双锚点并存

    @pytest.mark.asyncio
    async def test_send_at_all_marker_only_rejected(self):
        """仅标记无正文=空消息,报错阻断不发送。"""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))

        mock_client = AsyncMock()
        adapter._http_client = mock_client

        result = await adapter.send(
            "chat-123", "[[at-all]]",
            metadata={"session_webhook": "https://dingtalk.example/webhook"},
        )
        assert result.success is False  # 期望: 报错阻断
        assert result.error is not None and "empty" in result.error
        mock_client.post.assert_not_called()  # 期望: 零出站

    @pytest.mark.asyncio
    async def test_send_at_all_marker_mid_text_left_verbatim(self):
        """非末尾的 [[at-all]] 不剥离不转换——约定仅认末尾标记。"""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send(
            "chat-123", "正文含 [[at-all]] 字样在中间",
            metadata={"session_webhook": "https://dingtalk.example/webhook"},
        )
        assert result.success is True
        payload = mock_client.post.call_args[1]["json"]
        assert "[[at-all]]" in payload["markdown"]["text"]  # 期望: 原文保留
        assert "at" not in payload  # 期望: 不触发 @任何人

    @pytest.mark.asyncio
    async def test_send_at_all_marker_bypasses_ai_card(self):
        """配置了 AI Card 时,带标记消息仍走 webhook——card 无 @所有人能力。"""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._card_template_id = "tpl-1"
        adapter._card_sdk = MagicMock()
        adapter._message_contexts["chat-123"] = MagicMock()

        card_spy = AsyncMock(return_value=None)
        adapter._create_and_stream_card = card_spy

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send(
            "chat-123", "修改完成\n[[at-all]]",
            metadata={"session_webhook": "https://dingtalk.example/webhook"},
        )
        assert result.success is True
        card_spy.assert_not_called()  # 期望: card 路径被跳过
        payload = mock_client.post.call_args[1]["json"]
        assert payload["at"] == {"isAtAll": True}  # 期望: webhook 承载 @所有人

    @pytest.mark.asyncio
    async def test_send_image_renders_markdown_image(self):
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send_image(
            "chat-123",
            "https://example.com/demo.png",
            caption="Screenshot",
            metadata={"session_webhook": "https://dingtalk.example/webhook"},
        )

        assert result.success is True
        payload = mock_client.post.call_args.kwargs["json"]
        assert payload["msgtype"] == "markdown"
        assert payload["markdown"]["text"] == "Screenshot\n\n![image](https://example.com/demo.png)"

    @pytest.mark.asyncio
    async def test_send_document_text_file_renders_code_block(self, tmp_path):
        """文本类文件(xml 等)降级为围栏代码块发送,内容直达群聊——session webhook 无法上传附件。"""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        target = tmp_path / "mapper.xml"
        target.write_text("<select id=\"alert\">\n  SELECT 1\n</select>\n", encoding="utf-8")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send_document(
            "chat-123", str(target),
            metadata={"session_webhook": "https://dingtalk.example/webhook"})

        assert result.success is True  # 期望: 文本文件降级发送成功,不再是恒失败桩
        payload = mock_client.post.call_args.kwargs["json"]
        text = payload["markdown"]["text"]
        assert "```xml" in text  # 期望: xml 围栏语言标注
        assert "<select id=\"alert\">" in text  # 期望: 文件原文进入消息体
        assert "mapper.xml" in text  # 期望: 文件名可见

    @pytest.mark.asyncio
    async def test_send_document_binary_file_keeps_failure(self, tmp_path):
        """二进制文件无降级通道,维持能力缺失失败(协议无法上传本地附件)。"""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        target = tmp_path / "blob.xlsx"
        target.write_bytes(b"\x00\x01\x02PK\xff\xfe\xfd" * 64)

        result = await adapter.send_document(
            "chat-123", str(target),
            metadata={"session_webhook": "https://dingtalk.example/webhook"})

        assert result.success is False  # 期望: 二进制不可文本解码,保持原失败语义
        assert result.error and "file attachments" in result.error

    @pytest.mark.asyncio
    async def test_send_document_truncates_long_text(self, tmp_path):
        """超长文本截断到单条预算内并显式注明,不静默丢尾。"""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter, _INLINE_TEXT_MAX_CHARS
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        target = tmp_path / "big.txt"
        target.write_text("x" * (_INLINE_TEXT_MAX_CHARS + 5000), encoding="utf-8")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send_document(
            "chat-123", str(target),
            metadata={"session_webhook": "https://dingtalk.example/webhook"})

        assert result.success is True
        text = mock_client.post.call_args.kwargs["json"]["markdown"]["text"]
        assert "内容超长已截断" in text  # 期望: 截断显式注明
        assert "x" * _INLINE_TEXT_MAX_CHARS in text  # 期望: 恰好保留预算内全文

# ---------------------------------------------------------------------------
# Connect / disconnect
# ---------------------------------------------------------------------------

class TestConnect:

    @pytest.mark.asyncio
    async def test_connect_fails_without_sdk(self, monkeypatch):
        monkeypatch.setattr(
            "plugins.platforms.dingtalk.adapter.DINGTALK_STREAM_AVAILABLE", False
        )
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        result = await adapter.connect()
        assert result is False

    @pytest.mark.asyncio
    async def test_disconnect_finalizes_open_streaming_cards(self):
        """Streaming cards must be finalized before HTTP client closes."""
        from unittest.mock import AsyncMock
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._http_client = AsyncMock()
        adapter._stream_task = None
        adapter._streaming_cards = {
            "chat-1": {"track-a": "last content"},
            "chat-2": {"track-b": "other"},
        }

        close_calls = []

        async def fake_close_siblings(chat_id):
            # HTTP client must still be alive at call time.
            assert adapter._http_client is not None, (
                "HTTP client was already closed before card finalization"
            )
            close_calls.append(chat_id)
            adapter._streaming_cards.pop(chat_id, None)

        with patch.object(adapter, "_close_streaming_siblings", side_effect=fake_close_siblings):
            await adapter.disconnect()

        assert set(close_calls) == {"chat-1", "chat-2"}
        assert adapter._streaming_cards == {}
        assert adapter._http_client is None

# ---------------------------------------------------------------------------
# Platform enum
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# SDK compatibility regression tests (dingtalk-stream >= 0.20 / 0.24)
# ---------------------------------------------------------------------------

class TestWebhookDomainAllowlist:
    """Guard the webhook origin allowlist against regression.

    The SDK started returning reply webhooks on ``oapi.dingtalk.com`` in
    addition to ``api.dingtalk.com``. Both must be accepted, and hostile
    lookalikes must still be rejected (SSRF defence-in-depth).
    """

    def test_api_domain_accepted(self):
        from plugins.platforms.dingtalk.adapter import _DINGTALK_WEBHOOK_RE
        assert _DINGTALK_WEBHOOK_RE.match(
            "https://api.dingtalk.com/robot/send?access_token=x"
        )

    def test_oapi_domain_accepted(self):
        from plugins.platforms.dingtalk.adapter import _DINGTALK_WEBHOOK_RE
        assert _DINGTALK_WEBHOOK_RE.match(
            "https://oapi.dingtalk.com/robot/send?access_token=x"
        )

class TestExtractText:
    """_extract_text must handle both legacy and current SDK payload shapes.

    Before SDK 0.20 ``message.text`` was a ``dict`` with a ``content`` key.
    From 0.20 onward it is a ``TextContent`` dataclass whose ``__str__``
    returns ``"TextContent(content=...)"`` — falling back to ``str(text)``
    leaks that repr into the agent's input.
    """

    def test_text_as_textcontent_object(self):
        """SDK >= 0.20 shape: object with ``.content`` attribute."""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter

        class FakeTextContent:
            content = "hello from new sdk"

            def __str__(self):  # mimic real SDK repr
                return f"TextContent(content={self.content})"

        msg = MagicMock()
        msg.text = FakeTextContent()
        msg.rich_text_content = None
        msg.rich_text = None
        result = DingTalkAdapter._extract_text(msg)
        assert result == "hello from new sdk"
        assert "TextContent(" not in result

    def test_rich_text_content_new_shape(self):
        """SDK >= 0.20 exposes rich text as ``message.rich_text_content.rich_text_list``."""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter

        class FakeRichText:
            rich_text_list = [{"text": "hello "}, {"text": "world"}]

        msg = MagicMock()
        msg.text = None
        msg.rich_text_content = FakeRichText()
        msg.rich_text = None
        result = DingTalkAdapter._extract_text(msg)
        assert "hello" in result and "world" in result

    def test_empty_message(self):
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        msg = MagicMock()
        msg.text = None
        msg.rich_text_content = None
        msg.rich_text = None
        assert DingTalkAdapter._extract_text(msg) == ""

    # --- Card / interactiveCard message handling (文档分享卡片) ---

    def test_card_with_dict_content_and_url(self):
        """card msgtype with extensions.card.content as dict with url key."""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        msg = MagicMock()
        msg.text = None
        msg.rich_text = None
        msg.message_type = "card"
        msg.extensions = {
            "card": {
                "title": "Q3经营分析报告",
                "content": {"url": "https://dingtalk.com/doc/abc123"},
            }
        }
        assert DingTalkAdapter._extract_text(msg) == "[文档] Q3经营分析报告 https://dingtalk.com/doc/abc123"

    def test_card_with_dict_content_docurl(self):
        """card msgtype with extensions.card.content as dict with docUrl key."""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        msg = MagicMock()
        msg.text = None
        msg.rich_text = None
        msg.message_type = "card"
        msg.extensions = {
            "card": {
                "title": "周报模板",
                "content": {"docUrl": "https://docs.dingtalk.com/xyz"},
            }
        }
        assert DingTalkAdapter._extract_text(msg) == "[文档] 周报模板 https://docs.dingtalk.com/xyz"

    def test_interactive_card_with_title_and_url(self):
        """interactiveCard msgtype with both title and biz_custom_action_url."""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        msg = MagicMock()
        msg.text = None
        msg.rich_text = None
        msg.message_type = "interactiveCard"
        msg.extensions = {
            "content": {
                "title": "项目看板",
                "biz_custom_action_url": "https://dingtalk.com/doc/kanban",
            }
        }
        assert DingTalkAdapter._extract_text(msg) == "[文档卡片] 项目看板 https://dingtalk.com/doc/kanban"

class TestExtractMedia:
    """_extract_media must split native voice rich-text items (auto-STT)
    from generic audio file uploads (kept as attachments, no STT)."""

    def _msg_with_rich_text(self, items):
        msg = MagicMock()
        msg.text = None
        msg.image_content = None
        msg.rich_text_content = None
        msg.rich_text = items
        return msg

    def test_richtext_reset_does_not_clobber_voice(self):
        """A richText envelope containing a native voice item must stay
        VOICE — the ``msg_type_str == "richText"`` re-derivation used to
        reset it to TEXT, dropping the voice note from the STT path
        (#38211, #38219)."""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        from gateway.platforms.event import MessageType

        msg = self._msg_with_rich_text(
            [{"type": "voice", "downloadCode": "dl_voice_rt"}]
        )
        msg.message_type = "richText"
        msg_type, urls, mtypes = DingTalkAdapter._extract_media(
            DingTalkAdapter, msg
        )
        assert msg_type == MessageType.VOICE
        assert urls == ["dl_voice_rt"]
        assert mtypes == ["audio"]

    def test_image_no_filename_still_photo(self):
        """msgtype='image' without fileName → still PHOTO (MIME heuristic)."""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        from gateway.platforms.event import MessageType

        msg = MagicMock()
        msg.text = None
        msg.image_content = None
        msg.rich_text_content = None
        msg.rich_text = None
        msg.message_type = "image"
        msg.extensions = {"content": {"downloadCode": "dl_img_noext"}}
        msg_type, urls, mtypes = DingTalkAdapter._extract_media(
            DingTalkAdapter, msg
        )
        assert msg_type == MessageType.PHOTO
        assert urls == ["dl_img_noext"]
        # Without fileName, mime defaults to octet-stream but msg_type_str=="image" still wins
        assert mtypes == ["application/octet-stream"]

# ---------------------------------------------------------------------------
# Group gating — require_mention + allowed_users (parity with other platforms)
# ---------------------------------------------------------------------------

def _make_gating_adapter(monkeypatch, *, extra=None, env=None):
    """Build a DingTalkAdapter with only the gating fields populated.

    Clears every DINGTALK_* gating env var before applying the caller's
    overrides so individual tests stay isolated.
    """
    for key in (
        "DINGTALK_REQUIRE_MENTION",
        "DINGTALK_MENTION_PATTERNS",
        "DINGTALK_FREE_RESPONSE_CHATS",
        "DINGTALK_ALLOWED_USERS",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    from plugins.platforms.dingtalk.adapter import DingTalkAdapter
    return DingTalkAdapter(PlatformConfig(enabled=True, extra=extra or {}))

class TestAllowedUsersGate:

    def test_empty_allowlist_allows_everyone(self, monkeypatch):
        adapter = _make_gating_adapter(monkeypatch)
        assert adapter._is_user_allowed("anyone", "any-staff") is True

    def test_matches_sender_id_case_insensitive(self, monkeypatch):
        adapter = _make_gating_adapter(
            monkeypatch, extra={"allowed_users": ["SenderABC"]}
        )
        assert adapter._is_user_allowed("senderabc", "") is True

class TestMentionPatterns:

    def test_pattern_matches_text(self, monkeypatch):
        adapter = _make_gating_adapter(
            monkeypatch, extra={"mention_patterns": ["^hermes"]}
        )
        assert adapter._message_matches_mention_patterns("hermes please help") is True
        assert adapter._message_matches_mention_patterns("please hermes help") is False

    def test_env_var_json_populates_patterns(self, monkeypatch):
        adapter = _make_gating_adapter(
            monkeypatch,
            env={"DINGTALK_MENTION_PATTERNS": '["^bot", "^assistant"]'},
        )
        assert len(adapter._mention_patterns) == 2
        assert adapter._message_matches_mention_patterns("bot ping") is True

class TestShouldProcessMessage:

    def test_dm_always_accepted(self, monkeypatch):
        adapter = _make_gating_adapter(
            monkeypatch, extra={"require_mention": True}
        )
        msg = MagicMock(is_in_at_list=False)
        assert adapter._should_process_message(msg, "hi", is_group=False, chat_id="dm1") is True

    def test_group_accepted_when_chat_in_free_response_list(self, monkeypatch):
        adapter = _make_gating_adapter(
            monkeypatch,
            extra={"require_mention": True, "free_response_chats": ["grp1"]},
        )
        msg = MagicMock(is_in_at_list=False)
        assert adapter._should_process_message(msg, "hi", is_group=True, chat_id="grp1") is True
        # Different group still blocked
        assert adapter._should_process_message(msg, "hi", is_group=True, chat_id="grp2") is False

# ---------------------------------------------------------------------------
# _IncomingHandler.process — session_webhook extraction & fire-and-forget
# ---------------------------------------------------------------------------

class TestIncomingHandlerProcess:
    """Verify that _IncomingHandler.process correctly converts callback data
    and dispatches message processing as a background task (fire-and-forget)
    so the SDK ACK is returned immediately."""

    @pytest.mark.asyncio
    async def test_process_returns_ack_immediately(self):
        """process() must not block on _on_message — it should return
        the ACK tuple before the message is fully processed."""
        from plugins.platforms.dingtalk.adapter import _IncomingHandler, DingTalkAdapter

        processing_started = asyncio.Event()
        processing_gate = asyncio.Event()

        async def slow_on_message(msg):
            processing_started.set()
            await processing_gate.wait()  # Block until we release

        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._on_message = slow_on_message
        handler = _IncomingHandler(adapter, asyncio.get_running_loop())

        callback = MagicMock()
        callback.data = {
            "msgtype": "text",
            "text": {"content": "test"},
            "senderId": "u",
            "conversationId": "c",
            "sessionWebhook": "https://oapi.dingtalk.com/x",
            "msgId": "m",
        }

        # process() should return immediately even though _on_message blocks
        result = await handler.process(callback)
        assert result[0] == 200

        # Clean up: release the gate so the background task finishes
        processing_gate.set()
        await asyncio.sleep(0.05)

# ---------------------------------------------------------------------------
# Text extraction — mention preservation + platform sanity
# ---------------------------------------------------------------------------

class TestExtractTextMentions:

    def test_preserves_at_mentions_in_text(self):
        """@mentions are routing signals (via isInAtList), not text to strip.

        Stripping all @handles collateral-damages emails, SSH URLs, and
        literal references the user wrote.
        """
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        cases = [
            ("@bot hello", "@bot hello"),
            ("contact alice@example.com", "contact alice@example.com"),
            ("git@github.com:foo/bar.git", "git@github.com:foo/bar.git"),
            ("what does @openai think", "what does @openai think"),
            ("@机器人 转发给 @老王", "@机器人 转发给 @老王"),
        ]
        for text, expected in cases:
            msg = MagicMock()
            msg.text = text
            msg.rich_text = None
            msg.rich_text_content = None
            assert DingTalkAdapter._extract_text(msg) == expected, (
                f"mangled: {text!r} -> {DingTalkAdapter._extract_text(msg)!r}"
            )

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Concurrency — chat-scoped message context
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Card lifecycle: finalize via metadata["streaming"]
# ---------------------------------------------------------------------------

class TestCardLifecycle:

    @pytest.fixture
    def adapter_with_card(self):
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        a = DingTalkAdapter(PlatformConfig(
            enabled=True,
            extra={"card_template_id": "tmpl-1"},
        ))
        a._card_sdk = MagicMock()
        a._card_sdk.create_card_with_options_async = AsyncMock()
        a._card_sdk.deliver_card_with_options_async = AsyncMock()
        a._card_sdk.streaming_update_with_options_async = AsyncMock()
        a._http_client = AsyncMock()
        a._get_access_token = AsyncMock(return_value="token")
        # Minimal message context
        msg = MagicMock(
            conversation_id="chat-1",
            conversation_type="1",
            sender_staff_id="staff-1",
            message_id="user-msg-1",
        )
        a._message_contexts["chat-1"] = msg
        a._session_webhooks["chat-1"] = (
            "https://api.dingtalk.com/x", 9999999999999,
        )
        return a

    @pytest.mark.asyncio
    async def test_final_reply_finalizes_card(self, adapter_with_card):
        """send(reply_to=...) creates a closed card (final response path)."""
        a = adapter_with_card
        result = await a.send("chat-1", "Hello", reply_to="user-msg-1")
        assert result.success
        call = a._card_sdk.streaming_update_with_options_async.call_args
        assert call[0][0].is_finalize is True
        # Not tracked as streaming — it's already closed.
        assert "chat-1" not in a._streaming_cards

    @pytest.mark.asyncio
    async def test_intermediate_send_stays_streaming(self, adapter_with_card):
        """send() without reply_to creates an OPEN card (tool progress /
        commentary / streaming first chunk).  No flicker closed→streaming
        when edit_message follows."""
        a = adapter_with_card
        result = await a.send("chat-1", "💻 terminal: ls")
        assert result.success
        call = a._card_sdk.streaming_update_with_options_async.call_args
        assert call[0][0].is_finalize is False
        # Tracked for sibling cleanup.
        assert result.message_id in a._streaming_cards.get("chat-1", {})

    @pytest.mark.asyncio
    async def test_edit_message_finalize_fires_done(self, adapter_with_card):
        """Stream consumer's final edit_message(finalize=True) fires Done."""
        a = adapter_with_card
        fired: list[str] = []
        a._fire_done_reaction = lambda cid: fired.append(cid)

        await a.send("chat-1", "initial")
        # Reopen via edit_message(finalize=False) then close.
        await a.edit_message(
            chat_id="chat-1", message_id="track-X",
            content="streaming...", finalize=False,
        )
        await a.edit_message(
            chat_id="chat-1", message_id="track-X",
            content="final", finalize=True,
        )
        assert "chat-1" in fired

    @pytest.mark.asyncio
    @pytest.mark.parametrize("missing", ["template", "sdk"])
    async def test_edit_message_rejects_when_ai_cards_are_unavailable(self, missing):
        """Edits must not access the card SDK on webhook-only installations."""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter

        extra = {} if missing == "template" else {"card_template_id": "tmpl-1"}
        adapter = DingTalkAdapter(PlatformConfig(enabled=True, extra=extra))
        card_sdk = None if missing == "sdk" else MagicMock()
        adapter._card_sdk = card_sdk
        adapter._get_access_token = AsyncMock(return_value="token")

        result = await adapter.edit_message("chat-1", "track-1", "heartbeat")

        assert not result.success
        adapter._get_access_token.assert_not_awaited()
        if card_sdk is not None:
            assert card_sdk.mock_calls == []

    @pytest.mark.asyncio
    async def test_edit_message_streams_when_ai_cards_are_configured(self, adapter_with_card):
        """Configured cards retain the streaming edit path."""
        result = await adapter_with_card.edit_message("chat-1", "track-1", "heartbeat")

        assert result.success
        assert result.message_id == "track-1"
        adapter_with_card._card_sdk.streaming_update_with_options_async.assert_awaited_once()

# ---------------------------------------------------------------------------
# Proactive OpenAPI push (no session webhook — cron delivery)
# ---------------------------------------------------------------------------

class TestInboundRobotCodeLearning:
    """The app client id stands in for robotCode until an inbound message carries the real one."""

    @staticmethod
    def _fallback_adapter(monkeypatch, saved: list):
        from plugins.platforms.dingtalk import adapter as module
        monkeypatch.setattr(module, "_pin_robot_code", saved.append, raising=False)
        adapter, _ = TestProactiveOpenAPIPush._push_ready_adapter()
        adapter._robot_code_pinned = False
        return adapter

    @staticmethod
    def _message(robot_code: str):
        from types import SimpleNamespace
        return SimpleNamespace(robot_code=robot_code)

    def test_inbound_robot_code_is_adopted_once_and_pinned(self, monkeypatch):
        saved: list = []
        adapter = self._fallback_adapter(monkeypatch, saved)

        first = adapter._adopt_inbound_robot_code(self._message("ding-real"))
        again = adapter._adopt_inbound_robot_code(self._message("ding-real"))

        assert first is True
        assert adapter._robot_code == "ding-real"
        assert again is False
        assert saved == ["ding-real"]

    def test_explicitly_configured_robot_code_is_never_overridden(self, monkeypatch):
        saved: list = []
        adapter = self._fallback_adapter(monkeypatch, saved)
        adapter._robot_code, adapter._robot_code_pinned = "configured", True

        adopted = adapter._adopt_inbound_robot_code(self._message("ding-other"))

        assert adopted is False
        assert adapter._robot_code == "configured"
        assert saved == []

    @pytest.mark.asyncio
    async def test_push_after_adoption_sends_the_adopted_robot_code(self, monkeypatch):
        adapter = self._fallback_adapter(monkeypatch, [])
        adapter._adopt_inbound_robot_code(self._message("ding-real"))

        result = await adapter.send(
            "cidaABBCC==", "夜巡报告",
            metadata={"user_id": "186218630535684769"},
        )

        assert result.success is True
        payload = adapter._http_client.post.call_args[1]["json"]
        assert payload["robotCode"] == "ding-real"

    def test_robot_code_setting_precedence(self, monkeypatch):
        from plugins.platforms.dingtalk.adapter import _robot_code_setting

        seen: list[str] = []
        monkeypatch.setattr(
            "plugins.platforms.dingtalk.adapter._get_scoped_secret",
            lambda name, default=None: seen.append(name) or "env-code",
        )
        assert _robot_code_setting({"robot_code": "explicit"}, "app") == ("explicit", True)
        assert _robot_code_setting({}, "app") == ("env-code", True)
        assert seen == ["DINGTALK_ROBOT_CODE"]
        monkeypatch.setattr(
            "plugins.platforms.dingtalk.adapter._get_scoped_secret",
            lambda name, default=None: "",
        )
        assert _robot_code_setting({}, "app") == ("app", False)


class TestProactiveOpenAPIPush:

    @staticmethod
    def _push_ready_adapter(monkeypatch=None):
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._client_id = "app-key"
        adapter._client_secret = "app-secret"
        adapter._robot_code = "app-key"
        adapter._stream_client = MagicMock()
        adapter._get_access_token = AsyncMock(return_value="token")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "{}"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client
        return adapter, mock_client

    @pytest.mark.asyncio
    async def test_send_without_webhook_uses_oto_push_for_home_dm(self):
        """DM + no webhook + home-channel user_id → oToMessages/batchSend keyed on staff id."""
        adapter, mock_client = self._push_ready_adapter()
        result = await adapter.send(
            "cidaABBCC==", "夜巡报告",
            metadata={"user_id": "186218630535684769"},
        )
        assert result.success is True
        url = mock_client.post.call_args[0][0]
        assert url.endswith("/robot/oToMessages/batchSend")
        payload = mock_client.post.call_args[1]["json"]
        assert payload["userIds"] == ["186218630535684769"]
        assert payload["robotCode"] == "app-key"

    @pytest.mark.asyncio
    async def test_send_without_webhook_uses_group_push_for_group_history(self):
        """Group conversation (history says conversation_type=2) → groupMessages/send."""
        adapter, mock_client = self._push_ready_adapter()
        adapter._message_contexts["cidGROUP=="] = SimpleNamespace(
            conversation_type="2", sender_staff_id="staff-1")
        result = await adapter.send("cidGROUP==", "晨报", metadata={})
        assert result.success is True
        url = mock_client.post.call_args[0][0]
        assert url.endswith("/robot/groupMessages/send")
        payload = mock_client.post.call_args[1]["json"]
        assert payload["openConversationId"] == "cidGROUP=="

    @pytest.mark.asyncio
    async def test_send_without_webhook_or_history_pushes_group_for_cid_home_channel(self):
        """Cold start (gateway startup notification: no inbound context, no user_id) —
        a cid… home channel must take the group OpenAPI push instead of dying as
        "no proactive push path"."""
        adapter, mock_client = self._push_ready_adapter()
        result = await adapter.send(
            "cidaDJTx/FP0JvxK3T/L3VvXSoHRcU8oNKWfu7tD2uROZw=", "gateway started", metadata={},
        )
        assert result.success is True
        url = mock_client.post.call_args[0][0]
        assert url.endswith("/robot/groupMessages/send")
        payload = mock_client.post.call_args[1]["json"]
        assert payload["openConversationId"] == "cidaDJTx/FP0JvxK3T/L3VvXSoHRcU8oNKWfu7tD2uROZw="
        assert payload["robotCode"] == "app-key"

    @pytest.mark.asyncio
    async def test_send_without_webhook_dm_without_recipient_keeps_original_error(self):
        """No staff-id lead → fallback returns None and the original webhook error stands."""
        from plugins.platforms.dingtalk.adapter import DingTalkAdapter
        adapter, mock_client = self._push_ready_adapter()
        result = await adapter.send("cidaDM==", "msg", metadata={"user_id": "$:LWCP_v1:$union"})
        assert result.success is False
        assert "session_webhook" in result.error
        mock_client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_without_webhook_non_conversation_id_skips_push(self):
        """Non-cid chat ids are not OpenAPI conversation targets — no push attempted."""
        adapter, mock_client = self._push_ready_adapter()
        result = await adapter.send("plain-chat-id", "msg", metadata={"user_id": "staff-1"})
        assert result.success is False
        mock_client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_push_http_error_returns_failure(self):
        """A real OpenAPI error surfaces as a failed SendResult, not a swallowed success."""
        adapter, mock_client = self._push_ready_adapter()
        err_response = MagicMock()
        err_response.status_code = 404
        err_response.text = '{"code":"resource.not.found"}'
        mock_client.post = AsyncMock(return_value=err_response)
        result = await adapter.send("cidaABBCC==", "msg", metadata={"user_id": "staff-9"})
        assert result.success is False
        assert "404" in result.error

# ---------------------------------------------------------------------------
# AI Card Tests
# ---------------------------------------------------------------------------
