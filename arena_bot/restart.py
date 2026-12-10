"""Bounded round restart lifecycle, separate from gameplay decisions."""
from __future__ import annotations
from dataclasses import dataclass
import math
import time
import threading

_WARM_LOCK=threading.Lock()
_WARM_STATE=None


class _PreparedReader:
    def __init__(self):
        self.ready=threading.Event();self.reader=None;self.error=None
        threading.Thread(target=self._prepare,daemon=True,name='restart-ocr-warmup').start()
    def _prepare(self):
        try:
            import numpy as np
            from .platform.ocr import default_text_reader
            self.reader=default_text_reader()
            self.reader.read(np.zeros((64,128,3),dtype=np.uint8))
        except Exception as exc:
            self.error=exc
        finally:
            self.ready.set()


def prepare_restart_reader():
    global _WARM_STATE
    with _WARM_LOCK:
        if _WARM_STATE is None:_WARM_STATE=_PreparedReader()
        return _WARM_STATE


@dataclass(frozen=True)
class RestartUpdate:
    block_inputs: bool = False
    clicked: bool = False
    message: str = ''


@dataclass(frozen=True)
class _Target:
    point: tuple[float,float]
    stage: str = 'restart'


class RestartGate:
    """Two stable sightings, cooldown and at most two clicks per end screen.

    Re-arm only after two scans without the button AND a recognized board.
    A missing OCR result alone never starts a fresh click budget.
    """
    def __init__(self,stable_seconds=.25,cooldown=4.,max_attempts=2):
        self.stable_seconds=stable_seconds;self.cooldown=cooldown;self.max_attempts=max_attempts
        self.visible=False;self.awaiting=False;self.attempts=0;self.total_clicks=0
        self.target=None;self.since=0.;self.hits=0;self.absences=0;self.last_click=-math.inf
        self.stage='restart';self.last_click_stage='restart';self.stage_attempts={}
        self.click_counts={'restart':0,'start':0}

    def observe(self,target,now,*,board_ready=False,stage='restart'):
        if target is None:
            self.hits=0;self.target=None;self.absences+=1
            if self.absences>=2:
                self.visible=False
                if self.awaiting and board_ready:
                    self.awaiting=False;self.attempts=0;self.stage_attempts.clear()
                    return 'ready'
            return None
        self.absences=0;self.visible=True
        if stage!=self.stage:
            self.stage=stage;self.target=None;self.hits=0
            self.attempts=self.stage_attempts.get(stage,0)
        if self.target is None or max(abs(a-b) for a,b in zip(target,self.target))>8:
            self.target=target;self.since=now;self.hits=1
        else:
            self.hits+=1
        cooldown=self.cooldown if stage==self.last_click_stage else .75
        if self.hits>=2 and now-self.since>=self.stable_seconds and now-self.last_click>=cooldown:
            allowed=self.attempts<self.max_attempts and sum(self.stage_attempts.values())<2*self.max_attempts
            return 'click' if allowed else 'exhausted'
        return None

    def ready_without_scan(self):
        """'ready' without waiting for another scan when the last two scans already had no button."""
        if self.awaiting and not self.visible and self.absences>=2:
            self.awaiting=False;self.attempts=0;self.stage_attempts.clear()
            return True
        return False
    def clicked(self,now):
        self.attempts+=1;self.total_clicks+=1;self.last_click=now;self.awaiting=True
        self.stage_attempts[self.stage]=self.attempts;self.last_click_stage=self.stage
        self.click_counts[self.stage]+=1
        self.hits=0;self.since=now

    def interrupt(self):
        self.target=None;self.hits=0;self.absences=0


def css_scale(io,roi=None):
    """Desktop units per CSS pixel of the game page around ``roi``: 1.0 on macOS (points), the display's DPI
    scale on backends that work in physical pixels (``io.css_scale``)."""
    fn=getattr(io,'css_scale',None)
    if not callable(fn):
        return 1.0
    try:
        k=float(fn(roi))
    except Exception:
        return 1.0
    return k if 0.5<=k<=4.0 else 1.0


def logical_target(button,frame_shape,bounds):
    """Convert frame pixel coordinates to global Quartz logical points."""
    h,w=frame_shape[:2];x,y,bw,bh=bounds
    if h<=0 or w<=0 or bw<=0 or bh<=0:raise ValueError('invalid restart capture bounds')
    cx,cy=button.center
    if not (0<=cx<w and 0<=cy<h):raise ValueError('restart button outside capture')
    return (x+cx*bw/w,y+cy*bh/h)


# v12: the Snake quick scan searched only the tight board (21x14 cells) plus a few points, while Maze searches its
# padded capture region (adapters.maze_capture_roi: 30 % of the board size, at least 3 cells, per side). A Snake
# result card or start card reaching past the board fell through to the 2 s full-window scan, whose restart context
# ("Ai rămas fără încercări") the Snake card never shows. In Snake mode the quick scan now uses the Maze region rule.
SNAKE_MAZE_SCAN=True        # kill switch
SNAKE_COLS=21


def scan_roi(roi,display,game):
    """Board region the quick scan starts from: the Maze padded region for Snake (with SNAKE_MAZE_SCAN), else ``roi``."""
    if game!='flow' or not SNAKE_MAZE_SCAN:
        return roi
    try:
        from .adapters import maze_capture_roi
    except ImportError:
        return roi
    return tuple(maze_capture_roi(roi,display,cols=SNAKE_COLS))


class RestartAutomation:
    def __init__(self,*,enabled=True,reader=None,detector=None,poll_seconds=.5,game=None):
        # game: "flow" (Snake) also accepts the Snake page's "Începe acum" (heading "Premii zilnice garantate")
        self.enabled=enabled;self.reader=reader;self.detector=detector;self.game=game;self._detector_kw={}
        self.poll_seconds=poll_seconds;self.gate=RestartGate();self.fast_ready=0
        self.next_scan=-math.inf;self.next_full=-math.inf
        self.prepared=prepare_restart_reader() if reader is None and detector is None else None

    def _find(self,io,roi,now):
        if self.detector is None:
            from .restart_vision import find_game_button
            from .platform.ocr import default_text_reader
            self.detector=find_game_button
            self._detector_kw={'game':self.game} if self.game else {}
            if self.reader is None:self.reader=default_text_reader()
        displays=getattr(io,'displays',lambda:[])()
        # Restrict the quick scan to the known game area. Full-screen fallback
        # additionally requires the game-over heading near the button.
        # The margins are CSS pixels of the page (macOS points); backends whose desktop units are physical
        # pixels (Windows, X11) scale them by the display's DPI scale.
        k=css_scale(io,roi)
        mx,mt,mb=round(20*k),round(35*k),round(70*k)
        candidates=[]
        for display in displays:
            dx,dy,dw,dh=map(round,(display.x,display.y,display.width,display.height))
            rx,ry,rw,rh=scan_roi(roi,(dx,dy,dw,dh),self.game)
            x=max(dx,rx-mx);y=max(dy,ry-mt)
            x1=min(dx+dw,rx+rw+mx);y1=min(dy+dh,ry+rh+mb)
            if x1>x and y1>y:
                bounds=(x,y,x1-x,y1-y)
                frame=io.capture(bounds,native=True)
                found=self.detector(frame,reader=self.reader,require_context=False,**self._detector_kw)
                if found is not None:candidates.append(self._target(found,frame,bounds))
        if len(candidates)==1:return candidates[0]
        if len(candidates)>1:return None
        if now<self.next_full and not self.gate.visible:return None
        self.next_full=now+2.
        for display in displays:
            bounds=tuple(round(v) for v in (display.x,display.y,display.width,display.height))
            frame=io.capture(bounds,native=True)
            found=self.detector(frame,reader=self.reader,require_context=True,**self._detector_kw)
            if found is not None:candidates.append(self._target(found,frame,bounds))
        return candidates[0] if len(candidates)==1 else None

    @staticmethod
    def _target(button,frame,bounds):
        text=getattr(button,'text',None)
        kind=None
        if isinstance(text,str):
            from .restart_vision import button_kind
            kind=button_kind(button)
        if kind is None:
            text='Începe din nou' if text is None else text
            # Injected test buttons may omit or loosely spell the label.
            kind='start' if str(text).casefold().strip().endswith('acum') else 'restart'
        return _Target(logical_target(button,frame.shape,bounds),kind)

    def tick(self,io,controller,roi,*,cancelled=lambda:False,now=None):
        now=time.monotonic() if now is None else now
        if cancelled() or io.emergency_pressed() or not io.frontmost():
            self.gate.interrupt();return RestartUpdate(True)
        board_ready=controller.state is not None and not controller.recovering
        if not controller.recovering and not self.gate.awaiting and not self.gate.visible:
            return RestartUpdate()
        if self.gate.awaiting and board_ready and self.gate.ready_without_scan():
            # the button is already gone (two empty scans) and the board is acquired: the new round has
            # started, do not hold the first key for the next OCR poll (live game starts: first key 0.45-0.6 s after
            # the first recognised frame, i.e. one poll_seconds wait).
            fresh=getattr(controller,'request_fresh_plan',None)
            if callable(fresh):
                fresh()
            else:
                controller.new_round(now=now)
            self.fast_ready+=1
            return RestartUpdate(True,message='New round detected · planning from the next frame')
        if now<self.next_scan:
            if (self.gate.awaiting and not self.gate.visible and self.gate.absences>=2
                    and getattr(controller,'recovering',False)):
                # the button is gone and the next board is not acquired yet (countdown): a recovering
                # runtime only emits countdown pre-keys (dispatch.should_send), let those through
                return RestartUpdate(False)
            return RestartUpdate(self.gate.visible or self.gate.awaiting)
        if not getattr(io,'displays',lambda:[])():
            return RestartUpdate(self.gate.visible or self.gate.awaiting)
        if self.prepared is not None:
            if not self.prepared.ready.is_set():
                return RestartUpdate(self.gate.visible or self.gate.awaiting,
                                     message='Preparing restart recognition')
            if self.prepared.error is not None:raise self.prepared.error
            self.reader=self.prepared.reader
            self.prepared=None
        self.next_scan=now+self.poll_seconds
        from .restart_vision import TextRecognitionError
        try:
            target=self._find(io,roi,now)
        except TextRecognitionError:
            self.gate.interrupt()
            return RestartUpdate(True,message='Restart recognition paused · retrying')
        was_visible=self.gate.visible
        action=self.gate.observe(target.point if target else None,now,board_ready=board_ready,
                                 stage=target.stage if target else self.gate.stage)
        if target is not None and not was_visible:
            controller.invalidate_view('Restart button detected',now)
        if action=='ready':
            # The click already started a genuine new round and the board has
            # been reacquired since. Do not reset or settle again: only ask for
            # a plan from the next captured frame, since decisions made while
            # the gate was awaiting were withheld.
            fresh=getattr(controller,'request_fresh_plan',None)
            if callable(fresh):
                fresh()
            else:
                controller.new_round(now=now)  # legacy controllers without the request
            return RestartUpdate(True,message='New round detected · planning from the next frame')
        if action=='exhausted':
            return RestartUpdate(True,message='Restart button did not respond · waiting for a new board')
        if target is not None and not self.enabled:
            label='Start' if target.stage=='start' else 'Restart'
            return RestartUpdate(True,message=f'{label} button recognized · preview only')
        if action=='click':
            # Recognition can take time: re-check cancellation and focus at the
            # last possible moment. Native click repeats the same guards.
            if cancelled() or io.emergency_pressed() or not io.frontmost():
                self.gate.interrupt();return RestartUpdate(True)
            io.release_all()
            if io.click(*target.point):
                self.gate.clicked(now)
                controller.new_round(now=now)
                label='Start' if target.stage=='start' else 'Restart'
                return RestartUpdate(True,True,f'{label} clicked · waiting for the next round')
            self.gate.interrupt()
            return RestartUpdate(True,message='Restart paused · input target changed')
        return RestartUpdate(self.gate.visible or self.gate.awaiting,
                             message='Confirming game button' if target is not None else '')
