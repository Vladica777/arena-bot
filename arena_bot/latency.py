"""Read-only measurement of physical arrow presses and captured game frames.

Records ONLY the four arrow keys during an explicitly armed board recording. Never posts input.
"""
from __future__ import annotations
import argparse,json,threading,time
from pathlib import Path
from PIL import Image
from .native import DesktopIO,ARROW_KEYCODES


def record(roi=None,seconds=20,fps=25,output='artifacts/live-latency'):
    io=DesktopIO()
    q=io.quartz
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    frames=[];events=[]
    cancel=threading.Event()
    if roi is None:
        from .geometry import detect_flow_board
        display=io.displays()[0]
        bounds=(int(display.x),int(display.y),int(display.width),int(display.height))
        wait_until=time.monotonic()+300
        print('Waiting for visible gray IQOS Flow board (read-only; maximum 5 minutes).',flush=True)
        while time.monotonic()<wait_until:
            full=io.capture(bounds)
            found=detect_flow_board(full)
            if found:
                roi=(found[0]+bounds[0],found[1]+bounds[1],found[2],found[3])
                break
            time.sleep(.15)
        if roi is None:
            print('No visible Flow board found; no key data recorded.',flush=True)
            return None
        print('Located actual IQOS Flow region: '+str(roi),flush=True)
    base=time.monotonic()
    def monitor():
        prior={d:False for d in ARROW_KEYCODES}
        allowed=False;last_guard=0
        while not cancel.is_set():
            now=time.monotonic()
            if now-last_guard>.04:
                allowed=True;last_guard=now
            for direction,code in ARROW_KEYCODES.items():
                pressed=bool(q.CGEventSourceKeyState(q.kCGEventSourceStateHIDSystemState,code)) if allowed else False
                if pressed != prior[direction]:
                    events.append({'time':now-base,'direction':direction.value,'down':pressed})
                    prior[direction]=pressed
            cancel.wait(.002)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    print(f'Read-only latency recording for {seconds}s. Play normally and make several arrow turns.',flush=True)
    deadline=base+seconds
    try:
        i=0
        while time.monotonic()<deadline:
            started=time.monotonic()
            rgb=io.capture(tuple(roi),native=True)
            ended=time.monotonic()
            filename=f'frame-{i:04}.png'
            Image.fromarray(rgb).save(out/filename)
            frames.append({'file':filename,'start':started-base,'end':ended-base,'foreground':io.frontmost(),'board_visible':True})
            i+=1
            cancel.wait(max(0,1/fps-(time.monotonic()-started)))
    finally:
        cancel.set();thread.join(timeout=1)
        result={'roi':list(roi),'duration':seconds,'frames':frames,'keys':events,'key_poll_ms':2,'capture':'native RGB; capture time bounded by start/end'}
        (out/'recording.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'frames':len(frames),'arrow_keydowns':sum(x['down'] for x in events),'output':str(out)}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roi',nargs=4,type=int,required=False,metavar=('X','Y','W','H'))
    p.add_argument('--seconds',type=int,default=20)
    p.add_argument('--fps',type=int,default=25)
    p.add_argument('--output',default='artifacts/live-latency')
    a=p.parse_args()
    record(a.roi,a.seconds,a.fps,a.output)

if __name__=='__main__':
    main()
