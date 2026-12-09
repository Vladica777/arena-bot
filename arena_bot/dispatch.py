"""One shared directional-dispatch rule for the app and native validation."""

# IQOS Maze client key throttle (public main.4d6e9cc4.js F3, Ye/Xe): a key sent
# less than MIN_CHANGE_S after the last ACCEPTED key is dropped by the client,
# and so is the same direction less than MIN_SAME_S after it. The client keeps
# no queue. These are the client values exactly, with no added margin.
MIN_CHANGE_S=0.070
MIN_SAME_S=0.100

def should_send(controller,decision):
    if (getattr(decision,'prekey',False) and not decision.stop and decision.plan is not None
            and decision.plan.direction is not None and getattr(controller,'recovering',False)):
        # level-start countdown pre-key (arena_bot/countdown.py): no recognised state exists yet (the board is
        # dimmed); the decision is only produced while the runtime is recovering, and is never tracked.
        return True
    if decision.stop or decision.plan is None or decision.plan.direction is None or controller.state is None:
        return False
    timing=controller.timing
    return (timing is None or timing.tick_ms is None
            or (getattr(controller,'kind','flow')=='maze' and getattr(timing,'heading',False) is None)
            or getattr(decision,'retry',False)
            or decision.plan.direction!=controller.state.direction)

def cadence_ok(last,direction,now):
    """True if a key ``direction`` tapped at ``now`` complies with the client
    throttle. ``last`` = (monotonic time right after the last SUCCESSFUL tap,
    its direction), or None before the first tap."""
    if last is None:
        return True
    gap=now-last[0]
    return gap>=MIN_CHANGE_S and (direction!=last[1] or gap>=MIN_SAME_S)

def defer_command(controller,direction,now):
    """Tell the controller that its returned ``direction`` was NOT sent (cadence
    gate). It rolls back its issue bookkeeping so the next frame plans again
    and sends the key then, if it is still wanted. A ContinuousController
    delegates to its active controller (a plan is only returned there when
    it is not recovering). True if a rollback happened."""
    if getattr(controller,'recovering',False):
        return False
    inner=getattr(controller,'active',controller)
    fn=getattr(inner,'command_deferred',None)
    return bool(fn(direction,now)) if fn is not None else False


def _flow_key_hold_s():
    """Snake key hold in seconds (ARENA_FLOW_KEY_HOLD_MS, default 70 ms; 0 = instant tap as in v1).

    IQOS Flow reads ``key.isDown`` once per animation frame, so a key whose
    down and up arrive within one frame is never seen. Maze listens to keydown
    events and keeps the instant tap."""
    import os
    raw=os.environ.get('ARENA_FLOW_KEY_HOLD_MS','70')
    try:
        ms=float(raw)
    except ValueError:
        ms=70.0
    return max(0.0,min(250.0,ms))/1000.0

FLOW_KEY_HOLD_S=_flow_key_hold_s()

def flow_tap(io,direction,kind,hold_s=None):
    """``io.tap`` with the Snake key hold; Maze (and IO objects without ``hold``) tap as before."""
    hold=FLOW_KEY_HOLD_S if hold_s is None else hold_s
    if kind=='flow' and hold>0:
        try:
            return io.tap(direction,hold=hold)
        except TypeError:
            pass
    return io.tap(direction)
