
import numpy as np 



def average_lines(lines, frame_shape, lane_fit_config=None):
    height, width = frame_shape[:2]
    left_fits = []
    right_fits = []
    lane_fit_config = lane_fit_config or {}
    min_abs_slope = lane_fit_config.get("min_abs_slope", 0)

    if lines is None:
        return None, None

    for line in lines:
        x1, y1, x2, y2 = np.asarray(line).reshape(-1)
        if x1 == x2:
            continue  # vertical line, undefined slope, skip it

        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)
        if abs(slope) < min_abs_slope:
            continue

        if slope < 0:
            left_fits.append((slope, intercept))
        else:
            right_fits.append((slope, intercept))

    left_line = make_line(left_fits, height, lane_fit_config) if left_fits else None
    right_line = make_line(right_fits, height, lane_fit_config) if right_fits else None
    return left_line, right_line


def make_line(fits, height, lane_fit_config=None):
    slope, intercept = np.average(fits, axis=0)
    lane_fit_config = lane_fit_config or {}
    y1 = int(height * lane_fit_config.get("y_max_ratio", 1.0))
    y2 = int(height * lane_fit_config.get("y_min_ratio", 0.6))
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return (x1, y1, x2, y2)