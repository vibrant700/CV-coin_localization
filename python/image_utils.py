import numpy as np
from PIL import Image


# 根据输入路径收集待检测图片。
def collect_images(input_path):
    image_types = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # 输入是图片文件时进行单测。
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in image_types else []

    # 输入是文件夹时收集其中的所有图片。
    if input_path.is_dir():
        return sorted(
            path for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in image_types
        )

    return []


# 读取 RGB 图像，并在图像过大时按比例缩小以控制计算量。
def load_rgb(path, max_side=1000):
    image = Image.open(path).convert("RGB")
    scale = min(1.0, max_side / max(image.size))  # scale 同时用于把检测坐标还原到原图。
    if scale < 1.0:
        size = tuple(round(v * scale) for v in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(image), scale


# 将 RGB 图像转换为单通道灰度图。
def rgb_to_gray(image):
    image = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    #这组权重来自ITU-R BT.601亮度模型，权重分别×[R,G,B],不是随意设置的
    return image


# 统一完成图片收集、读取缩放和灰度化。
def prepare_images(input_path, max_side=1000):
    processed_images = []

    for image_path in collect_images(input_path):
        image, scale = load_rgb(image_path, max_side)
        gray = rgb_to_gray(image)
        processed_images.append((image_path, image, gray, scale))

    return processed_images


# 对二维图像执行卷积
def filter2d(image, kernel):
    kernel_height, kernel_width = kernel.shape
    height, width = image.shape
    pad_y, pad_x = kernel_height // 2, kernel_width // 2
    padded = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x)), mode="reflect")
    flipped = kernel[::-1, ::-1]  # 数学卷积需要将卷积核在两个方向翻转。
    result = np.zeros((height, width), dtype=np.float32)

    #卷积
    for row in range(kernel_height):
        for column in range(kernel_width):
            image_part = padded[row:row + height, column:column + width]
            result += flipped[row, column] * image_part

    return result
