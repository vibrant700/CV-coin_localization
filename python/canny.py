from collections import deque

import numpy as np

from image_utils import filter2d


# 根据核尺寸和标准差生成 x、y 方向的高斯一阶偏导核。
def gaussian_derivative_kernels(size=5, sigma=1.4):
    if size < 3 or size % 2 == 0:
        raise ValueError("高斯核尺寸必须是大于等于 3 的奇数")
    #使用奇数是为了让卷积核有中心位置,更适合构造关于原点对称或反对称的滤波核。
    axis = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)#eg:axis=[-2,-1,0,1,2]
    xx, yy = np.meshgrid(axis, axis)#可以理解为广播,x:(1,n)->(n,n),y:(n,1)->(n,n)
    gaussian = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))#点积：各位置上的平方
    gaussian /= gaussian.sum()  # 普通高斯核归一化后总和为 1。

    kernel_x = -(xx / sigma**2) * gaussian  # Gx = -(x/sigma^2)G，左右两侧符号相反。
    kernel_y = -(yy / sigma**2) * gaussian  # Gy = -(y/sigma^2)G，上下两侧符号相反。
    kernel_x -= kernel_x.mean()  # 消除误差，确保常量区域的响应严格为 0。
    kernel_y -= kernel_y.mean()

    kernel_x /= np.abs(kernel_x).sum()  #使用核元素绝对值之和进行归一化
    kernel_y /= np.abs(kernel_y).sum()  #统一两个核的响应尺度，便于设置相对阈值。
    return kernel_x, kernel_y


# 使用两个高斯一阶偏导核计算梯度分量、幅值和方向。
def image_gradient(image, kernel_size=5, sigma=1.4):
    kernel_x, kernel_y = gaussian_derivative_kernels(kernel_size, sigma)
    gx = filter2d(image, kernel_x)#x方向梯度
    gy = filter2d(image, kernel_y)#y方向梯度
    magnitude = np.hypot(gx, gy) #逐元素计算梯度幅值
    direction = np.arctan2(gy, gx)  # arctan2 能保留完整象限，结果范围为 [-pi, pi]。
    return gx, gy, magnitude, direction


# 沿梯度方向执行非极大值抑制，把宽边缘压缩为单像素边缘。
def thin_edges(magnitude, direction):
    angle = (np.degrees(direction) + 180.0) % 180.0  # 梯度正反方向等价，因此映射到 [0, 180)。

    #记录当前位置的邻居值（与平移方向相反）
    left, right = np.roll(magnitude, 1, 1), np.roll(magnitude, -1, 1)#左邻居，右邻居
    up, down = np.roll(magnitude, 1, 0), np.roll(magnitude, -1, 0)#上邻居，下邻居
    up_left = np.roll(left, 1, 0)#左上邻居
    down_right = np.roll(right, -1, 0)#右下邻居
    up_right = np.roll(right, 1, 0)#右上邻居
    down_left = np.roll(left, -1, 0)#左下邻居
    #根据梯度辐角划分角度
    sector_0 = (angle < 22.5) | (angle >= 157.5)
    sector_45 = (angle >= 22.5) & (angle < 67.5)
    sector_90 = (angle >= 67.5) & (angle < 112.5)
    sector_135 = (angle >= 112.5) & (angle < 157.5)

    keep = np.zeros_like(magnitude, dtype=bool)#初始值全设为False
    #|=表示逻辑或，也就是说四个条件式满足一个即可，满足即可变为True，即梯度方向的极大值
    keep |= sector_0 & (magnitude >= left) & (magnitude >= right)
    keep |= sector_45 & (magnitude >= up_left) & (magnitude >= down_right)
    keep |= sector_90 & (magnitude >= up) & (magnitude >= down)
    keep |= sector_135 & (magnitude >= up_right) & (magnitude >= down_left)

    #把np.roll()在边界产生的循环邻居全部排除，显然我们不得不让最外围元素全为非极大值
    keep[[0, -1], :] = False
    keep[:, [0, -1]] = False
    #如果 keep[y, x] 为 True：输出 magnitude[y, x]
    #否则：输出 0.0
    return np.where(keep, magnitude, 0.0)
#最后保留下来式所有的梯度方向的极大值元素


# 从强边缘出发连接八邻域中的弱边缘，并删除孤立响应。
def link_edges(thinned, low_ratio=0.08, high_ratio=0.18):
    peak = float(thinned.max())
    if peak == 0.0:
        return np.zeros_like(thinned, dtype=bool)

    weak = thinned >= peak * low_ratio
    strong = thinned >= peak * high_ratio
    result = strong.copy()
    queue = deque(map(tuple, np.argwhere(strong)))
    #deque([(0, 1), (1, 2)])，每个元素是强边缘点的索引
    #将所有强边缘像素的坐标放入队列，作为边缘搜索的起点
    height, width = thinned.shape

    #边缘连接
    #邻域指的是以该强边缘点为中心的九宫格即八邻域
    while queue:
        y, x = queue.popleft()#popleft() 符合先进先出的规则，因此是广度优先搜索BFS
        #处理边界情况
        y_start = max(0, y - 1)
        y_end = min(height, y + 2)
        x_start = max(0, x - 1)
        x_end = min(width, x + 2)

        #遍历
        for ny in range(y_start, y_end):
            for nx in range(x_start, x_end):
                if weak[ny, nx] and not result[ny, nx]:  #循环也会访问当前像素自身，但当前像素已经在 result 中，不会重复加入
                    result[ny, nx] = True
                    queue.append((ny, nx))

    return result


# 串联高斯偏导、非极大值抑制和双阈值，返回 Canny 的各阶段结果。
def canny_edges(gray, kernel_size=5, sigma=1.4, low=0.08, high=0.18):
    #高斯偏导
    gx, gy, magnitude, direction = image_gradient(gray, kernel_size, sigma)
    #非极大值抑制
    thinned = thin_edges(magnitude, direction)
    #双阈值
    edges = link_edges(thinned, low, high)

    return {
        "grad_x": gx,
        "grad_y": gy,
        "magnitude": magnitude,
        "direction": direction,
        "thinned": thinned,
        "edges": edges,
    }
