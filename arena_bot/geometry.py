"""Locate the visible flat gray IQOS Flow playfield from RGB pixels."""
import numpy as np
import cv2


ASPECT_MIN,ASPECT_MAX=1.15,1.60


def detect_flow_board(rgb):
    rgb=np.asarray(rgb)
    lo=rgb.min(axis=2);hi=rgb.max(axis=2)
    mask=((hi-lo<8)&(lo>=75)&(hi<=155)).astype('uint8')
    count,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    candidates=[]
    for x,y,w,h,area in stats[1:]:
        # flow-v1: Chrome board 456x304 (aspect 1.50, 21x14); IQOS CLUB app Flow preview 347x284 (1.22, 21x17)
        if w>=200 and h>=120 and ASPECT_MIN<w/h<ASPECT_MAX and area/(w*h)>.86:
            candidates.append((int(area),(int(x),int(y),int(w),int(h))))
    if not candidates:
        return None
    x,y,w,h=max(candidates)[1]
    # Keep the outline and rounded corners. The icon recognizer uses them to
    # distinguish a complete playfield from a clipped gray rectangle.
    x0=max(0,x-3);y0=max(0,y-3)
    x1=min(rgb.shape[1],x+w+3);y1=min(rgb.shape[0],y+h+3)
    return x0,y0,x1-x0,y1-y0
