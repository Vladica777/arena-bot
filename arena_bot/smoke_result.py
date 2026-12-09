"""Validate native test results independently from GUI/process exit codes."""

def evaluate(result,*,game,min_steps=50,min_score=1):
    failures=[]
    latest=result.get('fixture_metrics',{}).get('latest') or {}
    if result.get('reason')!='time limit':
        failures.append('run ended early: '+str(result.get('reason','no completion reason')))
    if latest.get('variant')!=game:
        failures.append('fixture game did not match the requested game')
    for key,minimum in (('steps',min_steps),('score',min_score)):
        value=latest.get(key)
        if type(value) is not int or value<minimum:
            failures.append(f'fixture {key} below {minimum}')
    if latest.get('alive') is not True:
        failures.append('player did not survive')
    if latest.get('running') is not True:
        failures.append('fixture was not running at completion')
    inputs=result.get('inputs')
    if type(inputs) is not int or inputs<1:
        failures.append('no native inputs were sent')
    if latest.get('keys')!=inputs:
        failures.append('received keyboard count did not match native input count')
    return {'passed':not failures,'failures':failures,'thresholds':{'steps':min_steps,'score':min_score}}
def evaluate_restart(result,*,game,min_steps=50,require_start=False):
    """Assert repeated round recovery, not survival of intentionally ended rounds."""
    latest=(result.get('fixture_metrics') or {}).get('latest') or {}
    failures=[]
    if result.get('reason')!='time limit':failures.append('restart run ended early: '+str(result.get('reason')))
    if latest.get('variant')!=game:failures.append('fixture game did not match requested game')
    if latest.get('totalSteps',0)<min_steps:failures.append('insufficient cumulative round progress')
    clicks=result.get('restart_clicks',0)
    if clicks<2:failures.append('fewer than two native restart clicks')
    if latest.get('restartCount')!=clicks:failures.append('received restart count did not match mouse clicks')
    if require_start:
        starts=result.get('begin_clicks',0)
        if starts<2:failures.append('fewer than two native start clicks')
        if latest.get('beginCount')!=starts:failures.append('received start count did not match mouse clicks')
    if result.get('inputs_after_restart',0)<2:failures.append('keyboard control did not resume after restart')
    if result.get('inputs',0)<1 or latest.get('keys')!=result.get('inputs'):
        failures.append('received keyboard count did not match native input count')
    return {'passed':not failures,'failures':failures,'thresholds':{'total_steps':min_steps,'restarts':2}}

