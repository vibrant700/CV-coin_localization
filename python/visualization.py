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


# 并排展示 Canny 边缘和最终的钱币定位结果。
def show_result(edges, result_image):
    figure, plots = plt.subplots(1, 2, figsize=(14, 6))

    plots[0].imshow(edges, cmap="gray")
    plots[0].set_title("Canny 边缘")
    plots[1].imshow(result_image)
    plots[1].set_title("钱币定位结果")

    for plot in plots:
        plot.axis("off")

    figure.tight_layout()
    plt.show()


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
        print(
            f"  {index:>2}. 圆心=({x:.2f}, {y:.2f}), 半径={radius:.2f}, "
            f"圆周支持率={circle['support']:.3f}"
        )


# 统一完成圆绘制、结果展示和检测数据打印。
def draw_result(image, edges, circles, scale=1.0):
    result_image = mark_circles(image, circles)
    show_result(edges, result_image)
    print_circles(circles, scale)
    return result_image
