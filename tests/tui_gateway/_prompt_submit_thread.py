"""Helpers for the prompt.submit turn thread in the TUI gateway server tests."""


def turn_thread(session, threads):
    """The thread prompt.submit started for the turn: the handle it stored on the session.

    Creation order is not a handle: on macOS opening the state store's writer scans for
    deleted-WAL holders in a helper thread, which lands in `threads` first.

    Contract:
      Preconditions: threads lists every thread object constructed while the test's fake
        Thread class was installed; session went through prompt.submit
      Postconditions: result is session["_run_thread"] and is one of threads
    """
    turn = session["_run_thread"]
    assert turn in threads, "prompt.submit must start exactly the turn thread it stores on the session"
    return turn
