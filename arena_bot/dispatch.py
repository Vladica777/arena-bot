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
