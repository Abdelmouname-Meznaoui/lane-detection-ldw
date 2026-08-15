import cv2 
import numpy as np
from .hough import average_lines

def process_frame(frame,roi_vertices):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(blur,50.150)
    mask=np.zeros_like(edges)
    cv2.fillPoly(mask,[roi_vertices],color=0)
    masked_edges=cv2.bitwise_and(mask,edges)
    lines=cv2.HoughLinesP(
        masked_edges,rho=2 , theta=np.pi /180 ,
        threshold=50 , minLineLength=40 ,maxLineGap=150
    )
    left_line,right_line =average_lines (lines, frame.shape)
    return left_line,right_line 
    