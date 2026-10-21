from pathlib import Path

import numpy as np

from canny import canny_edges
from hough_circle import find_circles
from image_utils import load_rgb, rgb_to_gray
from visualization import mark_circles, print_circles, show_result


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 输入图片文件时进行单测，输入图片目录时进行全测。
INPUT_PATH = PROJECT_ROOT / "dataset/images"
OUTPUT_DIR = PROJECT_ROOT / "results"

CANNY_ARGS = dict(
    kernel_size=5,  # 高斯一阶偏导核尺寸，必须为大于等于 3 的奇数
    sigma=1.4,
    low=0.08,
    high=0.18,
)

HOUGH_ARGS = dict(
    min_radius=20,
    max_radius=150,
    radius_step=2,
    vote_ratio=0.14,  # 越大越严格
)


# 组织完整的钱币检测流程，并集中返回中间图像与最终结果。
def detect_coins(image, canny_args, hough_args):
    gray = rgb_to_gray(image)
    edge_data = canny_edges(
        gray,
        kernel_size=canny_args["kernel_size"],
        sigma=canny_args["sigma"],
        low=canny_args["low"],
        high=canny_args["high"],
    )

    circles = find_circles(
        edge_data["edges"],
        edge_data["direction"],
        min_radius=hough_args["min_radius"],
        max_radius=hough_args["max_radius"],
        radius_step=hough_args["radius_step"],
        vote_ratio=hough_args["vote_ratio"],
    )

    result = edge_data.copy()
    result["gray"] = gray
    result["circles"] = circles
    result["result"] = mark_circles(image, circles)
    return result


# 根据输入路径收集待检测图片。
def collect_images(input_path):
    image_types = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    #如果是文件即单张图片
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in image_types else []
    #如果是路径即文件夹
    if input_path.is_dir():
        return sorted(
            path for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in image_types
        )
    return []


# 根据输入路径选择单测或全测，并依次保存检测结果。
def main():
    image_paths = collect_images(INPUT_PATH)

    if not image_paths:
        print(f"没有找到可检测的图片：{INPUT_PATH.resolve()}")
        return

    test_mode = "单测" if INPUT_PATH.is_file() else "全测"
    print(f"{test_mode}模式，共 {len(image_paths)} 张图片。")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        print(f"\n正在检测：{image_path.name}")
        image, resize_scale = load_rgb(image_path, max_side=1000)
        run = detect_coins(image, CANNY_ARGS, HOUGH_ARGS)

        show_result(run["edges"], np.asarray(run["result"]))
        print_circles(run["circles"], resize_scale)

        output_path = OUTPUT_DIR / f"{image_path.stem}_detection.png"
        run["result"].save(output_path)
        print(f"结果已保存到：{output_path.resolve()}")


if __name__ == "__main__":
    main()
