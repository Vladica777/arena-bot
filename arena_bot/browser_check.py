"""Exercise native capture/keys against the LOCAL browser fixture only.

Never starts a game: open the local fixture and press its Start button yourself.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .native import DesktopIO
from .vision import VisionConfig
from .controller import Controller


def fixture_is_front(io):
    if not io.frontmost():
        return False
    q=io.quartz
    for w in q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly,q.kCGNullWindowID):
        if w.get('kCGWindowLayer',0)==0:
            return 'Snake Vision Lab' in w.get('kCGWindowName','')
    return False


def locate_board(rgb):
    mask=(rgb[:,:,0]>220)&(rgb[:,:,1]<40)&(rgb[:,:,2]>220)
    ys,xs=np.where(mask)
    if len(xs)<40:
        raise ValueError('Local fixture locator dots not visible; keep the entire board on screen')
    # 10 px dots at the four corners of a 516 px frame, board inset 18 px.
    left,top,right,bottom=int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())
    scale=(right-left+1)/516
    if abs((bottom-top+1)/(right-left+1)-1)>.02:
        raise ValueError('Locator is not square or another magenta area is visible')
    return (round(left+18*scale),round(top+18*scale),round(480*scale),round(480*scale))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=int,default=20)
    p.add_argument('--bounded',action='store_true')
    p.add_argument('--observe',action='store_true')
    a=p.parse_args()
    io=DesktopIO()
    print('Focus the LOCAL Snake Vision Lab Chrome tab; checking in 3 seconds.',flush=True)
    time.sleep(3)
    if not fixture_is_front(io):
        raise SystemExit('Local fixture must be the foreground Chrome tab; no input sent')
    display=io.displays()[0]
    full=io.capture((int(display.x),int(display.y),int(display.width),int(display.height)))
    roi=locate_board(full)
    print('Board region:',roi,flush=True)
    ctrl=Controller(VisionConfig(wrap=not a.bounded))
    count=0
    deadline=time.monotonic()+a.seconds
    reason='time limit'
    try:
        while time.monotonic()<deadline:
            if io.emergency_pressed() or not fixture_is_front(io):
                reason='Escape or foreground changed';break
            result=ctrl.process(io.capture(roi))
            if result.stop:
                reason=result.reason;break
            if result.plan and not a.observe:
                if not fixture_is_front(io) or not io.tap(result.plan.direction):
                    reason='input target changed';break
                count+=1
            time.sleep(.015)
    finally:
        io.release_all()
    row={'inputs':count,'observed_moves':ctrl.moves,'roi':roi,'stop':reason,'measured_tick_ms':round(ctrl.period*1000,1) if ctrl.period else None}
    Path('artifacts/browser-check.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row),flush=True)
    return 0 if count>=10 else 1

if __name__=='__main__':
    raise SystemExit(main())
