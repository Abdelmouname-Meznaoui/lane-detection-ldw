import cv2 
import numpy as np
import sys,os
sys.path.append(os.path.abspath(".."))

from .hough import average_lines
def process_frame(frame, roi_vertices, config=None):
    if frame is None:
        raise ValueError("frame must be a loaded image")

    config = config or {}
    blur_config = config.get("preprocessing", {}).get("gaussian_blur", {})
    canny_config = config.get("canny", {})
    hough_config = config.get("hough", {})

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(
        gray,
        tuple(blur_config.get("kernel_size", (5, 5))),
        blur_config.get("sigma", 0),
    )
    edges = cv2.Canny(
        blur,
        canny_config.get("threshold1", 50),
        canny_config.get("threshold2", 150),
    )
    mask=np.zeros_like(edges)
    roi_vertices = np.asarray(roi_vertices, dtype=np.int32)
    if roi_vertices.ndim == 2:
        roi_vertices = roi_vertices[None, ...]
    cv2.fillPoly(mask, roi_vertices, color=255)
    masked_edges=cv2.bitwise_and(mask,edges)
    lines=cv2.HoughLinesP(
        masked_edges,
        rho=hough_config.get("rho", 2),
        theta=np.deg2rad(hough_config.get("theta_deg", 1)),
        threshold=hough_config.get("threshold", 50),
        minLineLength=hough_config.get("min_line_length", 40),
        maxLineGap=hough_config.get("max_line_gap", 150),
    )
    left_line, right_line = average_lines(
        lines,
        frame.shape,
        config.get("lane_fit"),
    )
    return left_line,right_line 
    