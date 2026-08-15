import cv2
import numpy as np 

def points_to_mask(lanes,h_samples,img_shape,thiknesss=30):
    mask=np.zeros(shape=img_shape[0:2],dtype=np.uint8)
    for lane in lanes:
        pts=[(x,y) for x,y in zip(lane,h_samples) if x>= 0]
        for i in range(len(pts)-1):
            cv2.line(mask,pt1=pts[i],pt2=pts[i+1],color=255,thickness=thiknesss)
    return mask 