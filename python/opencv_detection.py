import numpy as np
import cv2
from time import perf_counter


# 使用 OpenCV 完成平滑和圆检测，返回展示用边缘图、圆参数及单张耗时。
def opencv_circles(gray, min_radius=20, max_radius=150,
                   min_distance=80, vote_threshold=65, canny_high=100):
    #灰度图
    gray_uint8 = np.clip(gray, 0, 255).astype(np.uint8)
    #开始时间
    start = perf_counter()
    #高斯平滑
    blurred = cv2.GaussianBlur(gray_uint8, (5, 5), 1.4)
    # HoughCircles 内部包含边缘处理；param1 为高阈值，param2 为圆心投票阈值。
    detected = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT,
        dp=1, minDist=min_distance,
        param1=canny_high, param2=vote_threshold,
        minRadius=min_radius, maxRadius=max_radius,
    )
    #单张图检测总时间
    elapsed = perf_counter() - start
    # 这张边缘图仅用于展示，不重复计入圆检测耗时。
    edges = cv2.Canny(blurred, canny_high / 2, canny_high,
                      apertureSize=3, L2gradient=True)
    circles = []
    if detected is not None:
        for x, y, radius in detected[0]:
            circles.append({"x": float(x), "y": float(y), "r": float(radius)})

    return edges, circles, elapsed#边缘图，检测到的圆，检测时间
