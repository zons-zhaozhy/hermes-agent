"""The classic CLI's /goal, /loop, /heartbeat managers on a gateway session are proxies over
``session.automation``: no local GoalManager (so no read-write state.db in the CLI pid, no judge model
call), main's read helpers run on the mirrored state, and manager refusals keep main's exceptions."""
import json
from types import SimpleNamespace

import pytest


class _Conn:
    """A fake gateway: runs every call against main's in-process managers on a private store."""

    def __init__(self):
        self.calls = []
        self.closed = False

    def call(self, method, **params):
        from gateway.session_viewer_automation import invoke
        self.calls.append((params['kind'], params['call']))
        return invoke(SimpleNamespace(), params['kind'], params['session_id'], params['call'],
                      params['args'], params['kwargs'])


@pytest.fixture
def cli(tmp_path, monkeypatch):
    from hermes_cli.goals import manager as goals
    from hermes_cli.gateway_session_store import GatewaySessionStore
    from persistence_assembly import open_persistence, profile_scope
    store_handle = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(goals, '_get_session_db', lambda: store_handle)  # the "gateway's" store
    conn = _Conn()
    store = GatewaySessionStore.__new__(GatewaySessionStore)
    store.connection = conn
    from hermes_cli.cli_loops_mixin import CLILoopsMixin
    obj = CLILoopsMixin.__new__(CLILoopsMixin)
    obj._session_db, obj._gateway_session_open, obj.session_id = store, True, 'sid-1'
    yield SimpleNamespace(cli=obj, conn=conn, db=store_handle)
    store_handle.close()


def test_goal_manager_is_the_gateways(cli):
    mgr = cli.cli._get_goal_manager()
    assert type(mgr).__name__ == 'GatewayGoalManager'
    assert cli.conn.calls == [('goal', 'state')]  # loaded from the gateway, not this process's store
    state = mgr.set('ship it')
    assert state.goal == 'ship it' and mgr.is_active()
    assert mgr.status_line() == '⊙ Goal (active, 0/250 turns): ship it'
    assert json.loads(cli.db.state_meta.get('goal:sid-1'))['goal'] == 'ship it'
    with pytest.raises(IndexError, match='index out of range'):
        mgr.remove_subgoal(4)
    assert cli.cli._get_goal_manager() is mgr  # cached per session id, like main


def test_goal_status_line_renders_a_remote_session_barrier_parked(cli):
    """A session barrier parked by the gateway's judge must render parked in this process too:
    the dock and ``/goal status`` call ``status_line()`` here, and this process's
    process_registry is empty, so evaluating the barrier's liveness locally repaints the parked
    goal as active."""
    mgr = cli.cli._get_goal_manager()
    mgr.set('ship it')
    mgr.wait_on_session('proc-verify', reason='deploy verification')

    assert mgr.state.waiting_on_session == 'proc-verify'
    assert mgr.status_line() == '⏳ Goal (parked on deploy verification, 0/250 turns): ship it'


def test_no_manager_before_the_gateway_session_is_open(cli):
    cli.cli._gateway_session_open = False
    assert cli.cli._get_goal_manager() is None and cli.conn.calls == []


def test_judge_decision_comes_from_the_gateway(cli, monkeypatch):
    from hermes_cli.goals import manager as goals
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('done', 'the report is written', False, None, False))
    mgr = cli.cli._get_goal_manager()
    mgr.set('write the report')
    decision = mgr.evaluate_after_turn('the report is written', user_initiated=True)
    assert decision['message'] == '✓ Goal achieved: the report is written'
    assert ('goal', 'evaluate_after_turn') in cli.conn.calls
    assert mgr.state.status == 'done'


def test_cli_queue_answers_only_the_question_that_was_already_pending(cli, monkeypatch):
    import queue
    from hermes_cli.goals import manager as goals

    viewer = cli.cli
    viewer._pending_input, viewer._agent_running = queue.Queue(), False
    viewer._expand_paste_references = str
    viewer._last_assistant_response_text = lambda: "OK"
    mgr = viewer._get_goal_manager()
    mgr.set("publish")
    viewer._queue_enqueue("yes")
    old = viewer._pending_input.get_nowait()
    # The CLI mirror can still say active: a different viewer paused the goal.
    goals.GoalManager(viewer.session_id)._pause_state(goals.NEEDS_USER_PAUSE_PREFIX + "publish?")
    evidence = []

    def judge(goal, reply):
        evidence.append(reply)
        return "continue", "wait", False, None, False

    monkeypatch.setattr(goals, "judge_goal", judge)
    viewer._maybe_continue_goal_after_turn(user_message=old)
    viewer._queue_enqueue("not yet")
    viewer._maybe_continue_goal_after_turn(user_message=viewer._pending_input.get_nowait())
    assert evidence == ["User's reply:\nnot yet"]


def test_cli_queued_goal_respects_pause_and_does_not_swallow_matching_user_text(cli, monkeypatch):
    import queue
    from hermes_cli.goals import manager as goals
    from hermes_cli.cli_process_notifications import CLIProcessNotificationsMixin

    viewer = cli.cli
    viewer._pending_input = queue.Queue()
    viewer._last_assistant_response_text = lambda: "not finished"
    mgr = viewer._get_goal_manager()
    mgr.set("finish the report")
    other = goals.GoalManager(viewer.session_id)
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: ("continue", "next", False, None, False))
    viewer._pending_input.put("/goal pause")
    viewer._maybe_continue_goal_after_turn()
    assert viewer._pending_input.get_nowait() == "/goal pause"
    other.pause()
    reminder = viewer._pending_input.get_nowait()
    unwrap = CLIProcessNotificationsMixin._tui_unwrap_input
    assert not unwrap(viewer, reminder)[0]
    assert unwrap(viewer, str(reminder))[0] == reminder

    mgr.resume()
    def clear_during_judgment(*args, **kwargs):
        goals.GoalManager(viewer.session_id).clear()
        return "continue", "obsolete", False, None, False
    monkeypatch.setattr(goals, "judge_goal", clear_during_judgment)
    assert not mgr.evaluate_after_turn("progress")["should_continue"]
    assert not mgr.is_active()


def test_idle_polls_cost_no_round_trip(cli):
    hb = cli.cli._get_heartbeat_manager()
    loop = cli.cli._get_loop_manager()
    goal = cli.cli._get_goal_manager()
    before = len(cli.conn.calls)
    assert hb.due_prompt() is None and not loop.is_due() and goal.is_waiting() is False
    assert len(cli.conn.calls) == before
    hb.set('pulse', 60)
    assert hb.is_active() and hb.status_line().startswith('♥ Heartbeat (every 1m')
    loop.set('check', interval_seconds=60, times=1)
    assert loop.is_due() and loop.fire_tick().startswith('[/loop wakeup #1')
    assert loop.complete_tick('done')['message'] == '✓ Loop finished — ran 1/1 times.'


def test_the_watchdog_fires_a_heartbeat_another_viewer_resumed(cli, monkeypatch):
    """The poller stands down for a CLI running its watchdog, so the watchdog must see a resume made elsewhere."""
    import queue
    import time
    from hermes_cli import cli_loops_mixin
    from hermes_cli.gateway_automation import GatewayHeartbeatManager
    from hermes_cli.heartbeat import load_heartbeat, save_heartbeat
    from tests.waiting import wait_until
    hb = cli.cli._get_heartbeat_manager()
    hb.set('pulse', 60)
    hb.pause()  # /heartbeat pause in this CLI
    GatewayHeartbeatManager('sid-1', cli.conn).resume()  # Desktop resumes it
    state = load_heartbeat('sid-1')
    state.last_fired_at -= 120  # and an interval passes
    save_heartbeat('sid-1', state)

    cli.cli._pending_input, cli.cli._agent_running = queue.Queue(), False
    # One poll: the sleep before the tick asks the loop to exit after it.
    monkeypatch.setattr(cli_loops_mixin, 'time', SimpleNamespace(
        sleep=lambda _s: setattr(cli.cli, '_should_exit', True), time=time.time))
    cli.cli._start_heartbeat_watchdog()
    wait_until(lambda: not cli.cli._heartbeat_watchdog_started, what='the watchdog exited')
    assert [p for p in cli.cli._pending_input.queue if 'pulse' in p]


def test_goal_draft_drafts_on_the_gateway(cli, monkeypatch):
    from hermes_cli.goals import manager as goals
    from hermes_cli.gateway_automation import dispatch_goal_command
    drafted = []
    monkeypatch.setattr('hermes_cli.goals.draft_contract', lambda objective, **k: drafted.append(objective) or None)
    mgr = cli.cli._get_goal_manager()
    lines = []
    result = dispatch_goal_command(mgr, 'draft ship the API', authorize_gate=lambda: None, progress=lines.append)
    assert drafted == ['ship the API'] and ('goal', 'command') in cli.conn.calls
    assert lines == ['Drafting completion contract…']
    assert result.output.startswith('⊙ Goal set (250-turn budget): ship the API') and result.kickoff
    assert mgr.state.goal == 'ship the API'


def test_mirror_resyncs_when_another_surface_clears(cli):
    """The gateway's judge takeover cleared the row; the CLI proxy's frozen mirror must resync."""
    from hermes_cli.goals import clear_goal
    mgr = cli.cli._get_goal_manager()
    mgr.set('ship it')
    clear_goal('sid-1')  # another writer on the same store (the gateway side)
    assert mgr.state is not None and mgr.is_active()  # 期望: 镜像仍冻结在 active
    mgr.refresh()  # what _maybe_continue_goal_after_turn now does every turn
    assert mgr.state is None  # 期望: _adopt 对 cleared 置 None，dock 行消失


def test_mirror_resyncs_when_another_surface_resumes(cli, monkeypatch):
    """done→active drift through the remote proxy: a resumed goal reappears."""
    from hermes_cli.goals import manager as goals
    monkeypatch.setattr(goals, 'judge_goal', lambda *a, **k: ('done', 'shipped', False, None, False))
    mgr = cli.cli._get_goal_manager()
    mgr.set('ship it')
    mgr.evaluate_after_turn('shipped it', user_initiated=True)
    assert mgr.state is not None and mgr.state.status == 'done'  # 期望: judge 判 done 镜像同步
    state = goals.load_goal('sid-1')
    assert state is not None
    state.status = 'active'  # a TUI-side /goal resume on the gateway's store
    goals.save_goal('sid-1', state)
    mgr.refresh()
    assert mgr.is_active()  # 期望: 镜像看到恢复后的 active，dock 行重现


def _turn_ended(cli, history):
    """The state ``_tui_after_turn`` hands the goal hook when a gateway turn just returned."""
    import queue
    cli.cli._pending_input = queue.Queue()
    cli.cli._last_turn_interrupted = False
    cli.cli._last_turn_failed = False
    cli.cli.conversation_history = history


def test_post_turn_hook_judges_through_the_gateway(cli, monkeypatch):
    """The classic CLI's post-turn hook on a gateway session must reach the gateway's judge and
    queue the continuation. The hook passes main's full ``evaluate_after_turn`` signature; a proxy
    that accepts less raised ``TypeError`` on every turn, and the hook's caller swallowed it — an
    active goal then had no driver at all (every goal set between 2026-11-18 and 2026-12-05 ended
    at 0 turns used)."""
    from hermes_cli.goals import manager as goals
    seen = {}

    def judge(*args, **kwargs):
        seen.update(kwargs)
        return ('continue', 'the report is half written', False, None, False)

    monkeypatch.setattr(goals, 'judge_goal', judge)
    mgr = cli.cli._get_goal_manager()
    mgr.set('write the report')
    history = [{'role': 'user', 'content': 'write it'},
               {'role': 'assistant', 'content': 'half of the report is written'}]
    _turn_ended(cli, history)

    cli.cli._maybe_continue_goal_after_turn()

    assert ('goal', 'evaluate_after_turn') in cli.conn.calls
    assert [m['content'] for m in seen['recent_history']] == ['write it', 'half of the report is written']
    assert seen['failed_processes'] == []  # read from the gateway's process registry, not the viewer's
    assert mgr.state.status == 'active' and mgr.state.turns_used == 1
    queued = list(cli.cli._pending_input.queue)
    assert len(queued) == 1 and 'write the report' in queued[0]


def test_post_turn_hook_sends_only_the_judges_history_window(cli, monkeypatch):
    """``conversation_history`` is the whole session; the wire carries the tail the judge reads."""
    from hermes_cli.goals import manager as goals
    from hermes_cli.goals import _JUDGE_HISTORY_MAX_MESSAGES
    seen = {}

    def judge(*args, **kwargs):
        seen.update(kwargs)
        return ('continue', 'unfinished', False, None, False)

    monkeypatch.setattr(goals, 'judge_goal', judge)
    mgr = cli.cli._get_goal_manager()
    mgr.set('write the report')
    n = _JUDGE_HISTORY_MAX_MESSAGES
    history = [{'role': 'assistant', 'content': f'reply {i}'} for i in range(n + 15)]
    _turn_ended(cli, history)

    cli.cli._maybe_continue_goal_after_turn()

    sent = seen['recent_history']
    assert len(sent) == n
    assert sent[-1]['content'] == f'reply {n + 14}' and sent[0]['content'] == 'reply 15'


def test_history_tail_is_json_shaped_for_the_judge(cli, monkeypatch):
    """Multimodal parts and tool calls cross the wire as what the judge's digest reads:
    text, an image marker and tool names — never a live message object."""
    from hermes_cli.goals import manager as goals
    seen = {}

    def judge(*args, **kwargs):
        seen.update(kwargs)
        return ('continue', 'unfinished', False, None, False)

    monkeypatch.setattr(goals, 'judge_goal', judge)
    mgr = cli.cli._get_goal_manager()
    mgr.set('ship it')
    _turn_ended(cli, [{
        'role': 'user',
        'content': [{'type': 'text', 'text': 'what does this screenshot show'},
                    {'type': 'image_url', 'image_url': {'url': 'data:...'}}],
    }, {
        'role': 'assistant', 'content': 'reading the file you asked about',
        'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}},
                       {'id': 'c2', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}],
    }])

    cli.cli._maybe_continue_goal_after_turn()

    user, assistant = seen['recent_history']
    assert user['content'] == 'what does this screenshot show [image]'
    assert assistant['content'] == 'reading the file you asked about'
    assert [tc['function']['name'] for tc in assistant['tool_calls']] == ['read_file']
    json.dumps(seen['recent_history'])


@pytest.mark.parametrize('command, budget', [('resume', None), ('continue', None), ('continue 30', 30)])
def test_resume_and_continue_run_on_the_gateway(cli, command, budget):
    """The classic CLI's /goal resume|continue [N] reach the gateway's manager through the proxy; a bare
    form keeps the goal's own budget."""
    from hermes_cli.gateway_automation import dispatch_goal_command
    mgr = cli.cli._get_goal_manager()
    budget = budget or mgr.set('ship it').max_turns
    mgr.set('ship it')
    mgr.pause(reason='turn budget exhausted')
    result = dispatch_goal_command(mgr, command, authorize_gate=lambda: None)
    assert not result.error and result.prompt
    stored = json.loads(cli.db.state_meta.get('goal:sid-1'))
    assert (stored['status'], stored['turns_used'], stored['max_turns']) == ('active', 0, budget)
