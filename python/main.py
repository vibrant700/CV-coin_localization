from pathlib import Path

from canny import canny_edges
from hough_circle import find_circles
from image_utils import load_rgb, rgb_to_gray
from visualization import mark_circles, print_circles, show_result


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = PROJECT_ROOT/ "dataset/images/coin9.jpg"
OUTPUT_PATH = PROJECT_ROOT/ "results/coin_detection.png"

CANNY_ARGS = {
    "kernel_size": 5,  # 高斯一阶偏导核尺寸，必须为大于等于 3 的奇数。
    "sigma": 1.4,
    "low": 0.08,
    "high": 0.18,
}

HOUGH_ARGS = {
    "min_radius": 20,  # 钱币外圆最小半径
    "max_radius": 200,
    "radius_step": 2,
    "vote_ratio": 0.12,
    "center_gap": 20,  # 判断两个候选圆的圆心是否接近。
    "radius_gap": 10,  # 判断两个候选圆的半径是否接近。
    "contain_gap": 10,  # 判断小圆是否基本包含在大圆内。
}


# 依次完成灰度化、Canny 边缘检测和霍夫圆检测。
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
        center_gap=hough_args["center_gap"],
        radius_gap=hough_args["radius_gap"],
        contain_gap=hough_args["contain_gap"],
    )

    return {
        "edges": edge_data["edges"],
        "circles": circles,
        "result": mark_circles(image, circles),
    }


# 读取输入图片、运行检测、保存结果并显示图像。
def main():
    if not IMAGE_PATH.exists():
        print(f"尚未找到图片：{IMAGE_PATH.resolve()}")
        print("请修改 main.py 中的 IMAGE_PATH 后重新运行。")
        return

    image, resize_scale = load_rgb(IMAGE_PATH, max_side=1000)
    detection = detect_coins(image, CANNY_ARGS, HOUGH_ARGS)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    detection["result"].save(OUTPUT_PATH)

    print_circles(detection["circles"], resize_scale)
    print(f"结果已保存到：{OUTPUT_PATH.resolve()}")
    show_result(detection["edges"], detection["result"])


if __name__ == "__main__":
    main()
