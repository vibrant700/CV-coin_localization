import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 使用支持中文的微软雅黑字体。
plt.rcParams["axes.unicode_minus"] = False  # 避免负号显示成方框。


# 在图像上绘制圆边界和圆心十字。
def mark_circles(image, circles):
    canvas = Image.fromarray(image.astype(np.uint8)).copy()
    draw = ImageDraw.Draw(canvas)
    line_width = max(2, round(min(image.shape[:2]) / 250))

    for circle in circles:
        x, y, radius = circle["x"], circle["y"], circle["r"]
        box = (x - radius, y - radius, x + radius, y + radius)
        draw.ellipse(box, outline=(255, 50, 50), width=line_width)
        draw.line((x - 5, y, x + 5, y), fill=(60, 220, 80), width=line_width)
        draw.line((x, y - 5, x, y + 5), fill=(60, 220, 80), width=line_width)
    return canvas


# 按原图尺寸打印每个钱币的圆心、半径和圆周支持率。
def print_circles(circles, scale=1.0):
    if not circles:
        print("未检测到满足条件的钱币圆。")
        return
    print(f"检测到 {len(circles)} 个圆：")
    for index, circle in enumerate(circles, start=1):
        x = circle["x"] / scale  # 检测在缩放图上完成，输出时恢复为原图坐标。
        y = circle["y"] / scale
        radius = circle["r"] / scale
        print(f"  {index:>2}. 圆心=({x:.2f}, {y:.2f}), 半径={radius:.2f}, "
              f"圆周支持率={circle['support']:.3f}")


# 将两种方法的边缘图和定位结果排列成四宫格，返回整张对比图。
def show_comparison(image, image_name, own_edges, own_circles,
                    cv_edges, cv_circles):
    own_result = mark_circles(image, own_circles)
    cv_result = mark_circles(image, cv_circles)

    figure, plots = plt.subplots(2, 2, figsize=(14, 10))
    plots[0, 0].imshow(own_edges, cmap="gray")
    plots[0, 0].set_title("自实现 Canny")
    plots[0, 1].imshow(own_result)
    plots[0, 1].set_title(f"自实现圆检测：{len(own_circles)} 个圆")
    plots[1, 0].imshow(cv_edges, cmap="gray")
    plots[1, 0].set_title("OpenCV Canny")
    plots[1, 1].imshow(cv_result)
    plots[1, 1].set_title(f"OpenCV 圆检测：{len(cv_circles)} 个圆")
    for plot in plots.flat:
        plot.axis("off")
    figure.suptitle(f"算法对比：{image_name}")
    figure.tight_layout()
    return figure


# 统一完成对比图绘制、自实现圆参数打印和单张检测耗时输出。
def draw_result(image, image_name, own_edges, own_circles,
                cv_edges, cv_circles, own_time, cv_time, scale=1.0):
    figure = show_comparison(
        image, image_name, own_edges, own_circles, cv_edges, cv_circles,
    )
    print("自实现检测结果：")
    print_circles(own_circles, scale)
    print(f"自实现单张图检测耗时：{own_time:.4f} s")
    print(f"OpenCV 单张图检测耗时：{cv_time:.4f} s")
    return figure  # 返回整个 Figure，便于保存完整对比图。
