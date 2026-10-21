import numpy as np

from image_utils import filter2d


# 在二维得分图中寻找超过阈值的局部峰值。
def peak_points(score_map, threshold, window=7, limit=10):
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

        y_start = max(0, y - half_window)
        y_end = min(height, y + half_window + 1)
        x_start = max(0, x - half_window)
        x_end = min(width, x + half_window + 1)
        scores[y_start:y_end, x_start:x_end] = 0  # 清除峰值附近票数，避免同一圆心被重复选中。

    return peaks


# 逐个半径进行梯度方向的霍夫投票，返回圆心候选。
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

        # 梯度可能指向圆内或圆外，因此沿正反两个方向寻找圆心。
        for sign in (-1, 1):
            center_x = np.rint(edge_x + sign * radius * direction_x).astype(np.int32)
            center_y = np.rint(edge_y + sign * radius * direction_y).astype(np.int32)
            #eg:
            #edge_x = np.array([20, 50, 80, 95])
            #edge_y = np.array([30, 40, 60, 75])
            #去除图片之外的圆心
            inside = (center_x >= 0) & (center_x < width) & (center_y >= 0) & (center_y < height)
            valid_x = center_x[inside]
            valid_y = center_y[inside]

            #验证过保留下来的圆心记票
            for vote_x, vote_y in zip(valid_x, valid_y):
                center_votes[vote_y, vote_x] += 1

        # 把相邻位置的票数相加，减小坐标取整造成的投票分散。
        neighborhood = np.ones((3, 3), dtype=np.float32)
        merged_votes = filter2d(center_votes.astype(np.float32), neighborhood)

        #取局部极大值
        circumference = 2.0 * np.pi * radius
        minimum_votes = max(6.0, vote_ratio * circumference)
        peaks = peak_points(merged_votes, minimum_votes, window=7, limit=peaks_per_radius)

        #记录该半径下的各个圆心的票数
        for center_x, center_y, vote_count in peaks:
            candidates.append({
                "x": float(center_x),
                "y": float(center_y),
                "r": float(radius),
                "votes": vote_count,
                "score": vote_count / circumference,
            })

    return candidates#记录所有候选圆情况


# 先合并相似圆，再删除包含在大圆内部的小圆。
def remove_nearby(circles):
    # 从大圆开始检查，保证内部小圆不会先于钱币外圆被保留。
    large_first = sorted(circles, key=lambda circle: circle["r"], reverse=True)
    selected = []

    for circle in large_first:
        is_inside = False

        for large_circle in selected:
            center_distance = np.hypot(
                circle["x"] - large_circle["x"],
                circle["y"] - large_circle["y"],
            )

            if center_distance <= large_circle["r"]:
                is_inside = True
                break

        if not is_inside:
            selected.append(circle)

    selected.sort(key=lambda circle: circle["votes"], reverse=True)
    return selected


# 完成圆候选生成和重复圆删除。
def find_circles(edges, direction, min_radius, max_radius, radius_step=1,
                 vote_ratio=0.16):
    radii = range(int(min_radius), int(max_radius) + 1, int(radius_step))
    candidates = hough_peaks(edges, direction, radii, vote_ratio)
    return remove_nearby(candidates)
