import numpy as np

from image_utils import filter2d


# 从投票图中提取局部最高的候选圆心。
def find_peaks(score_map, threshold, window=7, limit=10):
    scores = score_map.copy()
    height, width = scores.shape
    half_window = window // 2
    peaks = []

    for _ in range(limit):
        highest_score = scores.max()  # 找出当前最高票数。
        if highest_score < threshold:
            break

        y, x = np.argwhere(scores == highest_score)[0]  # 找到最高票数所在的第一个位置。
        peaks.append((int(x), int(y), float(highest_score)))

        y_start, y_end = max(0, y - half_window), min(height, y + half_window + 1)
        x_start, x_end = max(0, x - half_window), min(width, x + half_window + 1)
        scores[y_start:y_end, x_start:x_end] = 0  # 清除峰值附近票数，避免同一圆心被重复选中。

    return peaks


# 沿边缘梯度的正反方向投票，生成候选圆。
def vote_centers(edges, direction, radii, vote_ratio=0.16, peaks_per_radius=8):
    edge_y, edge_x = np.nonzero(edges)
    if len(edge_x) == 0:
        return []

    edge_direction = direction[edge_y, edge_x]
    direction_x = np.cos(edge_direction)
    direction_y = np.sin(edge_direction)
    height, width = edges.shape
    candidates = []

    for radius in radii:
        center_votes = np.zeros((height, width), dtype=np.uint32)

        # 梯度可能指向圆内或圆外，因此沿正反两个方向寻找圆心。
        for sign in (-1, 1):
            center_x = np.rint(edge_x + sign * radius * direction_x).astype(np.int32)
            center_y = np.rint(edge_y + sign * radius * direction_y).astype(np.int32)
            # 只保留图像范围内的圆心坐标。
            inside = (center_x >= 0) & (center_x < width) & (center_y >= 0) & (center_y < height)
            valid_x = center_x[inside]
            valid_y = center_y[inside]

            # 每个有效圆心累加一票。
            for vote_x, vote_y in zip(valid_x, valid_y):
                center_votes[vote_y, vote_x] += 1

        # 把相邻位置的票数相加，减小坐标取整造成的投票分散。
        neighborhood = np.ones((3, 3), dtype=np.float32)
        merged_votes = filter2d(center_votes.astype(np.float32), neighborhood)

        circumference = 2.0 * np.pi * radius
        minimum_votes = max(6.0, vote_ratio * circumference)
        peaks = find_peaks(merged_votes, minimum_votes, window=7, limit=peaks_per_radius)

        # 记录该半径下的候选圆。
        for center_x, center_y, vote_count in peaks:
            candidates.append({
                "x": float(center_x),
                "y": float(center_y),
                "r": float(radius),
                "votes": vote_count,
            })

    return candidates


# 计算候选圆周得到的边缘与梯度方向支持率。
def circle_support(edges, direction, circle, tolerance=1, angle_threshold=0.90):
    center_x, center_y, radius = circle["x"], circle["y"], circle["r"]
    sample_count = max(36, round(2.0 * np.pi * radius))
    angles = np.linspace(0.0, 2.0 * np.pi, sample_count, endpoint=False)
    supported = np.zeros(sample_count, dtype=bool)
    height, width = edges.shape

    # 在候选半径前后少量像素内寻找方向一致的边缘点。
    for offset in range(-tolerance, tolerance + 1):
        sample_radius = radius + offset
        sample_x = np.rint(center_x + sample_radius * np.cos(angles)).astype(np.int32)
        sample_y = np.rint(center_y + sample_radius * np.sin(angles)).astype(np.int32)
        inside = (
            (sample_x >= 0) & (sample_x < width)
            & (sample_y >= 0) & (sample_y < height)
        )
        unchecked = np.flatnonzero(inside & ~supported)
        if len(unchecked) == 0:
            continue

        x = sample_x[unchecked]
        y = sample_y[unchecked]
        radius_direction = np.arctan2(y - center_y, x - center_x)
        direction_match = np.abs(
            np.cos(direction[y, x] - radius_direction)
        ) >= angle_threshold
        supported[unchecked] = edges[y, x] & direction_match

    return float(supported.mean())


# 只删除圆心和半径都十分接近的重复圆。
def remove_duplicates(circles, center_ratio=0.20, radius_ratio=0.15):
    high_score_first = sorted(circles, key=lambda circle: circle["votes"], reverse=True)
    selected = []

    for circle in high_score_first:
        is_duplicate = False

        for kept_circle in selected:
            center_distance = np.hypot(
                circle["x"] - kept_circle["x"],
                circle["y"] - kept_circle["y"],
            )
            smaller_radius = min(circle["r"], kept_circle["r"])
            larger_radius = max(circle["r"], kept_circle["r"])
            radius_difference = abs(circle["r"] - kept_circle["r"])

            center_close = center_distance < center_ratio * smaller_radius
            radius_close = radius_difference < radius_ratio * larger_radius
            if center_close and radius_close:
                is_duplicate = True
                break

        if not is_duplicate:
            selected.append(circle)

    return selected


# 投票生成候选，圆周验证，重复圆删除
def find_circles(edges, direction, min_radius, max_radius, radius_step=1,
                 vote_ratio=0.16, min_support=0.65,
                 angle_threshold=0.90):
    #投票生成候选
    radii = range(int(min_radius), int(max_radius) + 1, int(radius_step))
    candidates = vote_centers(edges, direction, radii, vote_ratio)
    valid_circles = []

    #圆周验证
    for circle in candidates:
        support = circle_support(
            edges,
            direction,
            circle,
            angle_threshold=angle_threshold,
        )
        if support >= min_support:
            circle["support"] = support
            valid_circles.append(circle)

    #重复原删除
    return remove_duplicates(valid_circles)
