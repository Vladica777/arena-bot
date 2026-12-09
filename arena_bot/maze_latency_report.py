"""Read-only IQOS Maze physical-arrow to visible-motion measurement."""
from __future__ import annotations
import argparse,json,statistics
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def player_center(rgb):
    rgb=rgb.astype(np.int16)
    mask=((rgb[:,:,1]-rgb[:,:,0]>18)&(rgb[:,:,2]-rgb[:,:,0]>18)&(rgb[:,:,1]>75)).astype('uint8')
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    # The player is a large outlined cyan droplet. Collectibles are small diamonds.
    pitch=rgb.shape[1]/21
    candidates=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if .5*pitch<w<1.6*pitch and .5*pitch<h<1.6*pitch and area>.025*pitch*pitch:
            # The outlined player occupies roughly 25–40% of its box. Solid
            # cyan hearts/diamonds and floating score labels are much denser.
            density=area/(w*h)
            if .08<density<.48:
                candidates.append((float(density),i))
    if not candidates:
        return None
    candidates.sort()
    if len(candidates)>1 and candidates[1][0]-candidates[0][0]<.025:
        return None
    x,y,w,h,area=stats[candidates[0][1]]
    return float(x+w/2),float(y+h/2)


def analyze(directory):
    directory=Path(directory);record=json.loads((directory/'recording.json').read_text())
    from .adapters import AdaptiveMazeTracker
    tracker=AdaptiveMazeTracker(wrap=True)
    last=None;heading=None;turns=[];moves=[];valid=0;captures=[]
    for f in record['frames']:
        rgb=np.array(Image.open(directory/f['file']).convert('RGB'))
        t=(f['start']+f['end'])/2
        observation=tracker.observe(rgb,timestamp=t)
        state=observation.state
        center=tracker.player_position if state is not None else None
        if center is None:
            last=None;heading=None
            continue
        valid+=1
        t=(f['start']+f['end'])/2
        captures.append(1000*(f['end']-f['start']))
        pitch=1.0
        if last is not None:
            dx,dy=center[0]-last[0],center[1]-last[1]
            if state.wrap:
                if dx>state.width/2: dx-=state.width
                elif dx<-state.width/2: dx+=state.width
                if dy>state.height/2: dy-=state.height
                elif dy<-state.height/2: dy+=state.height
            distance=max(abs(dx),abs(dy))
            if distance>pitch*1.6:
                last=(*center,t);heading=None
                continue
            if distance>=pitch*.15:
                direction=('right' if dx>0 else 'left') if abs(dx)>abs(dy) else ('down' if dy>0 else 'up')
                event={'time':t,'start':f['start'],'end':f['end'],'direction':direction}
                moves.append(event)
                if heading is not None and direction!=heading:
                    turns.append(event)
                heading=direction
                last=(*center,t)
        else:
            last=(*center,t)
    keys=[k for k in record['keys'] if k['down']]
    measurements=[]
    for i,key in enumerate(keys):
        end=keys[i+1]['time'] if i+1<len(keys) else record['duration']
        matches=[t for t in turns if t['direction']==key['direction'] and key['time']<=t['time']<min(end,key['time']+1.5)]
        if matches:
            turn=matches[0]
            measurements.append({'direction':key['direction'],'key_time':round(key['time'],4),'visible_turn_time':round(turn['time'],4),
                                 'delay_ms':round(1000*(turn['time']-key['time']),1),'capture_window_ms':round(1000*(turn['end']-turn['start']),1)})
    delays=[m['delay_ms'] for m in measurements]
    result={'game':'IQOS Maze','physical_arrow_keydowns':len(keys),'recognized_player_frames':valid,'recorded_frames':len(record['frames']),
            'observed_turns':len(turns),'matched_turns':len(measurements),
            'median_input_to_visible_turn_ms':round(statistics.median(delays),1) if delays else None,
            'p90_input_to_visible_turn_ms':round(float(np.percentile(delays,90)),1) if delays else None,
            'range_ms':[min(delays),max(delays)] if delays else None,
            'median_capture_window_ms':round(statistics.median(captures),1) if captures else None,
            'measurements':measurements,
            'method':'Physical arrow key polling at 2 ms; first matching visible change of player motion before the next key press, using the calibrated Maze icon tracker and continuous player position. No automated game inputs.',
            'limits':'Includes input handling, waiting for a legal turn/intersection, game/server timing, display and capture. It is not pure network delay. Unmatched, reversed and blocked keys are excluded. Motion threshold and sampling add uncertainty.'}
    (directory/'latency-report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory');a=p.parse_args();analyze(a.directory)
