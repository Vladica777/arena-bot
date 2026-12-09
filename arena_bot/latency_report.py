"""Estimate physical-arrow to visible-turn latency from read-only recordings."""
from __future__ import annotations
import argparse,json,statistics
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def head_center(rgb):
    rgb=rgb.astype(np.int16)
    mask=((rgb[:,:,1]-rgb[:,:,0]>16)&(rgb[:,:,2]-rgb[:,:,0]>16)&(rgb[:,:,1]>65)).astype('uint8')
    # The board's cyan border and outlined body have thin strokes. The filled
    # head has the largest inscribed cyan region; reject weak/blurred matches.
    margin=max(4,round(min(mask.shape)*.018))
    mask[:margin]=0;mask[-margin:]=0;mask[:,:margin]=0;mask[:,-margin:]=0
    dist=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    _,radius,_,center=cv2.minMaxLoc(dist)
    if radius<max(2.5,min(mask.shape)*.009):
        return None
    region=dist>radius*.85
    ys,xs=np.where(region)
    if len(xs)==0:
        return None
    return float(np.mean(xs)),float(np.mean(ys))


def analyze(directory):
    directory=Path(directory)
    data=json.loads((directory/'recording.json').read_text())
    from .iqos_flow import IQOSFlowTracker
    tracker=IQOSFlowTracker()
    moves=[];turns=[];periods=[]
    previous=None;direction=None;last_move_time=None
    for f in data['frames']:
        if not f.get('board_visible',f.get('foreground',True)):
            previous=None;direction=None;last_move_time=None
            continue
        rgb=np.array(Image.open(directory/f['file']).convert('RGB'))
        t=(f['start']+f['end'])/2
        observation=tracker.observe(rgb,timestamp=t)
        state=observation.state
        if state is None or state.confidence<.8:
            continue
        heading=state.direction.value
        turn=direction is not None and heading!=direction
        event={'time':t,'start':f['start'],'end':f['end'],'direction':heading,'turn':turn}
        if turn:
            turns.append(event)
        if previous is not None and state.snake[0]!=previous.snake[0]:
            steps=abs(state.snake[0][0]-previous.snake[0][0])+abs(state.snake[0][1]-previous.snake[0][1])
            if 1<=steps<=3:
                moves.append(event)
                if last_move_time is not None:
                    period=1000*(t-last_move_time)/steps
                    if 25<period<700:
                        periods.append(period)
            last_move_time=t
        previous=state
        direction=heading
    keydowns=[k for k in data['keys'] if k['down']]
    matches=[]
    for i,k in enumerate(keydowns):
        next_time=keydowns[i+1]['time'] if i+1<len(keydowns) else data['duration']
        candidates=[m for m in turns if m['turn'] and m['direction']==k['direction'] and k['time']<=m['time']<min(next_time,k['time']+2)]
        if candidates:
            m=candidates[0]
            matches.append({'key':k['direction'],'key_time':round(k['time'],4),'visible_turn_time':round(m['time'],4),'delay_ms':round(1000*(m['time']-k['time']),1),'capture_window_ms':round(1000*(m['end']-m['start']),1)})
    delays=[m['delay_ms'] for m in matches]
    result={'matched_turns':len(matches),'physical_keydowns':len(keydowns),'observed_movements':len(moves),
            'median_input_to_visible_turn_ms':round(statistics.median(delays),1) if delays else None,
            'p90_input_to_visible_turn_ms':round(float(np.percentile(delays,90)),1) if delays else None,
            'estimated_movement_tick_ms':round(statistics.median(periods),1) if periods else None,
            'measurements':matches,'limitation':'End-to-end visual timing includes movement tick, rendering, capture window and 2 ms key polling. It does not isolate network/server delay. Fewer than 3 matched turns is insufficient for compensation.'}
    (directory/'latency-report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory');a=p.parse_args();analyze(a.directory)
