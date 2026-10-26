from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from canny import canny_edges
from hough_circle import find_circles
from image_utils import prepare_images
from opencv_detection import opencv_circles
from visualization import draw_result


np.set_printoptions(precision=3, suppress=True)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 输入图片文件时进行单测，输入图片目录时进行全测。
INPUT_PATH = PROJECT_ROOT / "dataset/images/coin6.jpeg"
OUTPUT_DIR = PROJECT_ROOT / "results"


# 按输入路径运行两种检测方法，打印圆参数并保存对比图。
def main():
    # 第一阶段：数据处理，收集图片、读取缩放并转换为灰度图。
    image_data = prepare_images(INPUT_PATH, max_side=1000)

    if not image_data:
        print(f"没有找到可检测的图片：{INPUT_PATH.resolve()}")
    else:
        test_mode = "单测" if INPUT_PATH.is_file() else "全测"
        print(f"{test_mode}模式，共 {len(image_data)} 张图片。")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        for image_path, image, gray, resize_scale in image_data:
            print(f"\n正在检测：{image_path.name}")

            # 第二阶段：自实现 Canny 边缘检测，开始记录单张图检测时间。
            start = perf_counter()
            own_edges = canny_edges(
                gray,
                kernel_size=5,  # 高斯一阶偏导核尺寸，必须为大于等于 3 的奇数。
                sigma=1.4,
                low=0.14,
                high=0.28,
            )

            # 第三阶段：自实现 Hough 圆检测，耗时包含 Canny 和后续圆检测。
            own_circles = find_circles(
                own_edges["edges"],
                own_edges["direction"],
                min_radius=20,
                max_radius=150,
                radius_step=2,
                vote_ratio=0.14,  # 越大越严格。
                min_support=0.65,
            )
            own_time = perf_counter() - start

            # 第四阶段：OpenCV 检测，使用同一张灰度图和相同的半径范围。
            cv_edges, cv_circles, cv_time = opencv_circles(
                gray,
                min_radius=20,
                max_radius=150,
                min_distance=80,
                vote_threshold=65,
                canny_high=100,
            )

            # 第五阶段：绘制对比图，打印自实现的圆心、半径和两种方法的耗时。
            figure = draw_result(
                image, image_path.name, own_edges["edges"], own_circles,
                cv_edges, cv_circles, own_time, cv_time, resize_scale,
            )

            # 第六阶段：保存并展示同一张对比图，随后关闭画布释放内存。
            output_path = OUTPUT_DIR / f"{image_path.stem}_comparison.png"
            figure.savefig(output_path, dpi=150, bbox_inches="tight")
            print(f"结果已保存到：{output_path.resolve()}")
            plt.show()
            plt.close(figure)


if __name__ == "__main__":
    main()
