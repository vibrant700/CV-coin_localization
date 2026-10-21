import numpy as np

from image_utils import filter2d


# 在二维得分图中寻找超过阈值的局部峰值。
def peak_points(score_map, threshold, window=7, limit=10):
    scores = score_map.copy()
    height, width = scores.shape
    half_window = window // 2
    peaks = []

    for _ in range(limit):
        highest_score = scores.max()
        if highest_score < threshold:
            break

        y, x = np.argwhere(scores == highest_score)[0]
        peaks.append((int(x), int(y), float(highest_score)))

        y_start = max(0, y - half_window)
        y_end = min(height, y + half_window + 1)
        x_start = max(0, x - half_window)
        x_end = min(width, x + half_window + 1)
        scores[y_start:y_end, x_start:x_end] = 0  # 清除邻域，避免重复选择同一峰值。

    return peaks


# 逐个半径沿梯度正反方向投票，生成圆心候选。
def hough_peaks(edges, direction, radii, vote_ratio=0.16, peaks_per_radius=8):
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

        # 梯度可能指向圆内或圆外，因此需要沿正反两个方向寻找圆心。
        for sign in (-1, 1):
            center_x = np.rint(edge_x + sign * radius * direction_x).astype(np.int32)
            center_y = np.rint(edge_y + sign * radius * direction_y).astype(np.int32)

            inside = (center_x >= 0) & (center_x < width) & (center_y >= 0) & (center_y < height)
            valid_x = center_x[inside]
            valid_y = center_y[inside]

            for vote_x, vote_y in zip(valid_x, valid_y):
                center_votes[vote_y, vote_x] += 1

        # 合并相邻位置的票数，减小圆心坐标取整造成的投票分散。
        neighborhood = np.ones((3, 3), dtype=np.float32)
        merged_votes = filter2d(center_votes.astype(np.float32), neighborhood)

        circumference = 2.0 * np.pi * radius
        minimum_votes = max(6.0, vote_ratio * circumference)
        peaks = peak_points(merged_votes, minimum_votes, window=7, limit=peaks_per_radius)

        for center_x, center_y, vote_count in peaks:
            candidates.append({
                "x": float(center_x),
                "y": float(center_y),
                "r": float(radius),
                "votes": vote_count,
                "score": vote_count / circumference,
            })

    return candidates


# 先合并相似圆，再删除包含在大圆内部的小圆。
def remove_nearby(circles, center_gap=18, radius_gap=10, contain_gap=5, limit=30):
    sorted_circles = sorted(circles, key=lambda circle: circle["votes"], reverse=True)
    unique_circles = []

    for circle in sorted_circles:
        is_similar = False

        for saved_circle in unique_circles:
            center_distance = np.hypot(
                circle["x"] - saved_circle["x"],
                circle["y"] - saved_circle["y"],
            )
            radius_difference = abs(circle["r"] - saved_circle["r"])

            if center_distance < center_gap and radius_difference < radius_gap:
                is_similar = True
                break

        if not is_similar:
            unique_circles.append(circle)

    # 从大圆开始检查，保证内部小圆不会先于钱币外圆被保留。
    large_first = sorted(unique_circles, key=lambda circle: circle["r"], reverse=True)
    selected = []

    for circle in large_first:
        is_inside = False

        for large_circle in selected:
            center_distance = np.hypot(
                circle["x"] - large_circle["x"],
                circle["y"] - large_circle["y"],
            )

            if center_distance + circle["r"] <= large_circle["r"] + contain_gap:
                is_inside = True
                break

        if not is_inside:
            selected.append(circle)

    selected.sort(key=lambda circle: circle["votes"], reverse=True)
    return selected[:limit]


# 完成圆候选生成和重复圆删除。
def find_circles(edges, direction, min_radius, max_radius, radius_step=1,
                 vote_ratio=0.16, center_gap=18, radius_gap=10, contain_gap=5):
    if min_radius <= 0 or max_radius < min_radius:
        raise ValueError("半径范围设置错误")
    if radius_step <= 0:
        raise ValueError("半径步长必须大于 0")

    radii = range(int(min_radius), int(max_radius) + 1, int(radius_step))
    candidates = hough_peaks(edges, direction, radii, vote_ratio)
    return remove_nearby(
        candidates,
        center_gap=center_gap,
        radius_gap=radius_gap,
        contain_gap=contain_gap,
        limit=50,
    )
