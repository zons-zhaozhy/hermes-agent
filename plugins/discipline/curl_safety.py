"""
HTTP 请求安全拦截插件
====================

机制：pre_tool_call 事前拦截——检测到 curl/httpx/requests 调用时按会话写入
      状态文件，pre_llm_call 只向同一会话注入「先查 API 签名」提醒。

预防目标：禁止瞎猜 API 路径和参数。
  正确流程：读源码路由定义 / OpenAPI 文档 → 确认路径+方法+参数名+请求体结构 → 再发请求
  错误流程：凭记忆猜路径 → 404/422 → 猜参数名 → 又 422 → 穷举 curl

检测层：判断命令/代码是否包含 HTTP 客户端调用。
  检测标记是 HTTP 协议标准工具和 Python 标准库（有限集合）。
"""

import logging
import time

logger = logging.getLogger(__name__)

from ._pending_state import owner_id, state_path, take_pending, write_pending

_STATE_PREFIX = ".hermes_curl_safety_pending"

_REMINDER = """\
[HTTP 请求安全提醒] 准备发 HTTP 请求了。接口的路径、方法、参数名、请求体结构都是对方定死的，
不能凭记忆猜——猜错一次就是一个 404 或 422，白跑一轮。

发之前逐项确认：
1. 路径对吗？去读对方的路由定义或接口文档（/docs、/openapi.json）。
2. 请求方法对吗？GET、POST、PUT、DELETE 要和路由定义一致。
3. 参数名对吗？从对方的数据模型（如 Pydantic Request Model）里读真实字段名。
4. 请求体对吗？确认 Content-Type 和 JSON 的结构。
5. 认证带了吗？Token 或 Authorization 头的值是否正确。

返回 422：读返回里的 detail.loc，对方会告诉你缺哪个字段、哪个字段名错了。
返回 404：先确认这个路由有没有注册，再检查路径有没有拼错。
"""

# HTTP 客户端工具/库（有限集合）
_HTTP_CLIENT_MARKERS = (
    "curl ",         # curl CLI
    "curl\"",        # curl 在脚本中
    "httpx.",        # Python httpx
    "httpx ",        # Python httpx CLI
    "requests.",     # Python requests
    "requests.get(",
    "requests.post(",
    "requests.put(",
    "requests.delete(",
    "http.get(",
    "http.post(",
    "http.put(",
    "http.delete(",
    "urllib.request",
    "aiohttp",
    "fetch(",        # JS fetch
)


def _is_http_request(tool_name: str, args: dict) -> bool:
    """判断工具调用是否为 HTTP 客户端请求。"""
    if tool_name == "terminal":
        command = args.get("command", "")
        if not isinstance(command, str):
            return False
        for marker in _HTTP_CLIENT_MARKERS:
            if marker in command:
                return True
        return False

    if tool_name == "execute_code":
        code = args.get("code", "")
        if not isinstance(code, str):
            return False
        for marker in _HTTP_CLIENT_MARKERS:
            if marker in code:
                return True
        return False

    return False


def _on_pre_tool_call(**kwargs) -> None:
    """pre_tool_call 回调：检测 HTTP 请求，写入本会话状态文件。"""
    tool_name = kwargs.get("tool_name", "")
    args = kwargs.get("args", {})
    session_id = owner_id(kwargs)
    if not session_id:
        logger.warning("curl-safety: pre_tool_call 缺少 session_id/task_id，丢弃提醒状态")
        return

    if _is_http_request(tool_name, args):
        try:
            payload = {
                "session_id": session_id,
                "tool_name": tool_name,
                "command": str(args.get("command", args.get("code", "")))[:200],
                "timestamp": time.time(),
            }
            write_pending(state_path(_STATE_PREFIX, session_id), payload)
            logger.debug("curl-safety: 检测到 HTTP 请求 [%s]", tool_name)
        except OSError as e:
            logger.warning("curl-safety: 写入状态文件失败: %s", e)


def _on_pre_llm_call(**kwargs) -> dict:
    """pre_llm_call 回调：本会话有 HTTP 请求待提醒时注入安全提醒。"""
    session_id = owner_id(kwargs)
    if not session_id:
        return {}
    payload = take_pending(state_path(_STATE_PREFIX, session_id), session_id)
    if payload is None:
        return {}

    logger.info(
        "curl-safety: 注入 HTTP 请求安全提醒 (工具=%s)",
        payload.get("tool_name", "?"),
    )
    return {"context": _REMINDER}


def register(ctx):
    """插件入口。"""
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    logger.info("curl-safety 插件已注册——HTTP 请求安全拦截就绪")
