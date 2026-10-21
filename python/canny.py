from collections import deque

import numpy as np

from image_utils import filter2d


# 根据核尺寸和标准差生成 x、y 方向的高斯一阶偏导核。
def gaussian_derivative_kernels(size=5, sigma=1.4):
    if size < 3 or size % 2 == 0:
        raise ValueError("高斯核尺寸必须是大于等于 3 的奇数")

    axis = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    gaussian = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    gaussian /= gaussian.sum()

    kernel_x = -(xx / sigma**2) * gaussian
    kernel_y = -(yy / sigma**2) * gaussian
    kernel_x -= kernel_x.mean()  # 消除离散误差，使常量区域响应为 0。
    kernel_y -= kernel_y.mean()

    kernel_x /= np.abs(kernel_x).sum()
    kernel_y /= np.abs(kernel_y).sum()
    return kernel_x, kernel_y


# 使用高斯一阶偏导核计算梯度分量、幅值和方向。
def image_gradient(image, kernel_size=5, sigma=1.4):
    kernel_x, kernel_y = gaussian_derivative_kernels(kernel_size, sigma)
    grad_x = filter2d(image, kernel_x)
    grad_y = filter2d(image, kernel_y)
    magnitude = np.hypot(grad_x, grad_y)
    direction = np.arctan2(grad_y, grad_x)
    return grad_x, grad_y, magnitude, direction


# 沿梯度方向执行非极大值抑制，把宽边缘压缩为单像素边缘。
def thin_edges(magnitude, direction):
    angle = (np.degrees(direction) + 180.0) % 180.0

    left = np.roll(magnitude, 1, axis=1)
    right = np.roll(magnitude, -1, axis=1)
    up = np.roll(magnitude, 1, axis=0)
    down = np.roll(magnitude, -1, axis=0)
    up_left = np.roll(left, 1, axis=0)
    down_right = np.roll(right, -1, axis=0)
    up_right = np.roll(right, 1, axis=0)
    down_left = np.roll(left, -1, axis=0)

    sector_0 = (angle < 22.5) | (angle >= 157.5)
    sector_45 = (angle >= 22.5) & (angle < 67.5)
    sector_90 = (angle >= 67.5) & (angle < 112.5)
    sector_135 = (angle >= 112.5) & (angle < 157.5)

    keep = np.zeros_like(magnitude, dtype=bool)
    keep |= sector_0 & (magnitude >= left) & (magnitude >= right)
    keep |= sector_45 & (magnitude >= up_left) & (magnitude >= down_right)
    keep |= sector_90 & (magnitude >= up) & (magnitude >= down)
    keep |= sector_135 & (magnitude >= up_right) & (magnitude >= down_left)

    keep[[0, -1], :] = False  # 排除 np.roll 在图像边界产生的循环邻居。
    keep[:, [0, -1]] = False
    return np.where(keep, magnitude, 0.0)


# 从强边缘出发连接八邻域中的弱边缘，并删除孤立响应。
def link_edges(thinned, low_ratio=0.08, high_ratio=0.18):
    peak = float(thinned.max())
    if peak == 0.0:
        return np.zeros_like(thinned, dtype=bool)

    weak = thinned >= peak * low_ratio
    strong = thinned >= peak * high_ratio
    result = strong.copy()
    queue = deque(map(tuple, np.argwhere(strong)))
    height, width = thinned.shape

    while queue:
        y, x = queue.popleft()
        y_start, y_end = max(0, y - 1), min(height, y + 2)
        x_start, x_end = max(0, x - 1), min(width, x + 2)

        for neighbor_y in range(y_start, y_end):
            for neighbor_x in range(x_start, x_end):
                if weak[neighbor_y, neighbor_x] and not result[neighbor_y, neighbor_x]:
                    result[neighbor_y, neighbor_x] = True
                    queue.append((neighbor_y, neighbor_x))

    return result


# 串联梯度计算、非极大值抑制和边缘连接，完成 Canny 检测。
def canny_edges(gray, kernel_size=5, sigma=1.4, low=0.08, high=0.18):
    grad_x, grad_y, magnitude, direction = image_gradient(gray, kernel_size, sigma)
    thinned = thin_edges(magnitude, direction)
    edges = link_edges(thinned, low, high)

    return {
        "grad_x": grad_x,
        "grad_y": grad_y,
        "magnitude": magnitude,
        "direction": direction,
        "thinned": thinned,
        "edges": edges,
    }
