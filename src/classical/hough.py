
import numpy as np 



def average_lines(lines, frame_shape):
    height, width = frame_shape[:2]
    left_fits = []
    right_fits = []

    if lines is None:
        return None, None

    for line in lines:
        x1, y1, x2, y2 = np.asarray(line).reshape(-1)
        if x1 == x2:
            continue  # vertical line, undefined slope, skip it

        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)
        if np.isclose(slope, 0):
            continue

        if slope < 0:
            left_fits.append((slope, intercept))
        else:
            right_fits.append((slope, intercept))

    left_line = make_line(left_fits, height) if left_fits else None
    right_line = make_line(right_fits, height) if right_fits else None
    return left_line, right_line


def make_line(fits, height):
    slope, intercept = np.average(fits, axis=0)
    y1 = height              
    y2 = int(height * 0.6)   
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return (x1, y1, x2, y2)