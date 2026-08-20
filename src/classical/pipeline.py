import cv2 
import numpy as np
import sys,os
sys.path.append(os.path.abspath(".."))

from .hough import average_lines
def process_frame(frame,roi_vertices):
    if frame is None:
        raise ValueError("frame must be a loaded image")

    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(blur,50,150)
    mask=np.zeros_like(edges)
    roi_vertices = np.asarray(roi_vertices, dtype=np.int32)
    if roi_vertices.ndim == 2:
        roi_vertices = roi_vertices[None, ...]
    cv2.fillPoly(mask, roi_vertices, color=255)
    masked_edges=cv2.bitwise_and(mask,edges)
    lines=cv2.HoughLinesP(
        masked_edges,rho=2 , theta=np.pi /180 ,
        threshold=50 , minLineLength=40 ,maxLineGap=150
    )
    left_line,right_line =average_lines(lines, frame.shape)
    return left_line,right_line 
    