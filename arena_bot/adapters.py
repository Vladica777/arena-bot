"""Factories and layout adaptation for the observed IQOS renderers."""
from __future__ import annotations
from dataclasses import replace
import cv2


def locate_iqos_maze(rgb):
    from .iqos_maze import locate_maze_board
    # Downsampling removes tiny desktop text components which otherwise compete
    # with the grid's gray wall squares in a full desktop capture.
    for scale in (1,.5,.25):
        image=rgb if scale==1 else cv2.resize(rgb,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        try:
            x,y,w,h=locate_maze_board(image)
        except ValueError:
            continue
        x0=max(0,round(x/scale));y0=max(0,round(y/scale))
        x1=min(rgb.shape[1],round((x+w)/scale));y1=min(rgb.shape[0],round((y+h)/scale))
        return x0,y0,x1-x0,y1-y0
    raise ValueError('Maze wall grid not found; select the board region manually')


def maze_capture_roi(board_rect,bounds=None,margin=.30,min_cells=3,cols=None):
    """Capture region for a located Maze board: the tight board rect padded per
    side by ``max(margin*size, min_cells cells)``, clipped to ``bounds``
    (x, y, w, h; e.g. the display). The recognizer finds the board anywhere in
    the frame, so a later stage whose board grows (more rows/cols at the same
    width, v8 diagnosis: 21x15 -> ~23x17 at level 4) stays fully visible.
    ``cols`` (if known) sets the cell size used by ``min_cells``."""
    x,y,w,h=(float(v) for v in board_rect)
    cell=w/cols if cols else min(w,h)/15
    px=max(margin*w,min_cells*cell);py=max(margin*h,min_cells*cell)
    x0,y0,x1,y1=x-px,y-py,x+w+px,y+h+py
    if bounds is not None:
        bx,by,bw,bh=(float(v) for v in bounds)
        x0,y0=max(x0,bx),max(y0,by);x1,y1=min(x1,bx+bw),min(y1,by+bh)
    x0,y0=int(round(x0)),int(round(y0))
    return [x0,y0,int(round(x1))-x0,int(round(y1))-y0]


class AdaptiveMazeTracker:
    """Maze recognizer that derives the grid (cols, rows, pitch, origin) from
    the pixels of every frame and re-acquires it across stage changes.

    v8: one adaptive ``IQOSMazeTracker`` (instead of rebuilding a fixed-size
    tracker on any single-frame size reading). A changed grid needs two
    consistent frames; ``geometry_epoch`` survives ``reset()`` (Controller resets
    and re-observes the same frame on a new board). Unknown attributes are
    delegated to the tracker (powerups, geometry_status, geometry_events ...).
    """
    def __init__(self,wrap=True):
        # A recorded 23×15 Maze frame sequence proves the open row-7 tunnel:
        # player (0,7) -> (22,7) in 36.8 ms (maze-replay.json, frame 387).
        from .iqos_maze import IQOSMazeTracker,IQOSMazeConfig
        self.wrap=wrap
        self.tracker=IQOSMazeTracker(IQOSMazeConfig(adaptive=True,wrap=wrap))
    def reset(self):
        self.tracker.reset()
    @property
    def grid(self):
        g=self.tracker._geometry
        return (g.cols,g.rows) if g is not None else None
    def observe(self,rgb,timestamp=None):
        return self.tracker.observe(rgb,timestamp=timestamp)
    @property
    def last_geometry(self):
        return self.tracker.last_geometry
    @property
    def player_position(self):
        return self.tracker.player_position
    def __getattr__(self,name):
        if name=='tracker' or name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.tracker,name)
