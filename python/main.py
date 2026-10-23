from pathlib import Path

from canny import canny_edges
from hough_circle import find_circles
from image_utils import prepare_images
from visualization import draw_result


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 输入图片文件时进行单测，输入图片目录时进行全测。
INPUT_PATH = PROJECT_ROOT / "dataset/images"
OUTPUT_DIR = PROJECT_ROOT / "results"


# 根据输入路径选择单测或全测，并依次保存检测结果。
def main():
    #第一阶段：数据处理
    image_data = prepare_images(INPUT_PATH, max_side=1000)

    if not image_data:
        print(f"没有找到可检测的图片：{INPUT_PATH.resolve()}")
        return

    test_mode = "单测" if INPUT_PATH.is_file() else "全测"
    print(f"{test_mode}模式，共 {len(image_data)} 张图片。")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for image_path, image, gray, resize_scale in image_data:
        #第二阶段：Canny边缘检测
        print(f"\n正在检测：{image_path.name}")
        edge_data = canny_edges(
            gray,
            kernel_size=5,  # 高斯一阶偏导核尺寸，必须为大于等于 3 的奇数
            sigma=1.4,
            low=0.08,
            high=0.18,
        )
        #第三阶段：Hough变换检测圆
        circles = find_circles(
            edge_data["edges"],
            edge_data["direction"],
            min_radius=20,
            max_radius=150,
            radius_step=2,
            vote_ratio=0.14,  # 越大越严格
        )

        #第四阶段：打印
        result_image = draw_result(image, edge_data["edges"], circles, resize_scale)

        output_path = OUTPUT_DIR / f"{image_path.stem}_detection.png"
        result_image.save(output_path)
        print(f"结果已保存到：{output_path.resolve()}")


if __name__ == "__main__":
    main()
