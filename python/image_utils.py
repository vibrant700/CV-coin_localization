import numpy as np
from PIL import Image


# 读取 RGB 图像，并在尺寸过大时等比例缩小。
def load_rgb(path, max_side=1000):
    image = Image.open(path).convert("RGB")
    scale = min(1.0, max_side / max(image.size))

    if scale < 1.0:
        new_size = tuple(round(length * scale) for length in image.size)
        image = image.resize(new_size, Image.Resampling.LANCZOS)

    return np.asarray(image), scale


# 将 RGB 图像转换为单通道灰度图。
def rgb_to_gray(image):
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return image.astype(np.float32) @ weights  # 使用 ITU-R BT.601 亮度权重。


# 对二维图像执行卷积。
def filter2d(image, kernel):
    kernel_height, kernel_width = kernel.shape
    height, width = image.shape
    pad_y = kernel_height // 2
    pad_x = kernel_width // 2

    padded = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x)), mode="reflect")
    flipped = kernel[::-1, ::-1]  # 数学卷积需要把核上下、左右翻转。
    result = np.zeros((height, width), dtype=np.float32)

    for row in range(kernel_height):
        for column in range(kernel_width):
            image_part = padded[row:row + height, column:column + width]
            result += flipped[row, column] * image_part

    return result
