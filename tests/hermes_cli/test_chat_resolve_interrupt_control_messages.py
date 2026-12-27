"""A system-authored interrupt reason must not be re-queued as the next user prompt.

`_chat_resolve_interrupt` returns the message that `cli_chat_turn_mixin` re-queues onto
`_pending_input` as the next prompt. A reason the system wrote itself (a lost session turn
lease, a timeout) is not something the user typed: re-queueing it makes the model answer it
as if the user had just spoken, which is what produced the "stopped replying but did not
continue working" turns.
"""

from __future__ import annotations

import threading


def _make_cli():
    """Bare HermesCLI (no __init__) with only the attributes the method writes."""
    from cli import HermesCLI

    cli = HermesCLI.__new__(HermesCLI)
    cli.agent = None
    return cli


class _Turn:
    def __init__(self, result):
        self.result = result


def test_lost_lease_reason_is_not_requeued_as_user_input() -> None:
    from agent.turn_facade_lease import LEASE_REFRESH_FAILED_MESSAGE

    cli = _make_cli()
    turn = _Turn({"interrupted": True, "interrupt_message": LEASE_REFRESH_FAILED_MESSAGE})
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join()

    pending, _marker = cli._chat_resolve_interrupt(turn, thread, None, "回答内容")
    assert pending is None  # 期望: 系统写的原因不会被当成用户说的下一句话


def test_user_interrupt_message_is_still_requeued() -> None:
    """The user's own message typed during a turn must still be re-queued."""
    cli = _make_cli()
    turn = _Turn({"interrupted": True, "interrupt_message": "帮我改一下那个文件"})
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join()

    pending, marker = cli._chat_resolve_interrupt(turn, thread, None, "回答内容")
    assert pending == "帮我改一下那个文件"  # 期望: 用户自己的话照旧重排
    assert marker is True


def test_reason_is_recognised_as_control_message() -> None:
    """The registry the CLI consult must know the lease reason."""
    from agent.turn_facade_lease import LEASE_REFRESH_FAILED_MESSAGE
    from gateway.run import _is_control_interrupt_message

    assert _is_control_interrupt_message(LEASE_REFRESH_FAILED_MESSAGE)
    assert not _is_control_interrupt_message("帮我改一下那个文件")
