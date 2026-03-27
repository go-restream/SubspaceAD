"""
创建简单的测试图像用于验证 SubspaceAD 流程
"""
import os
from PIL import Image, ImageDraw
import numpy as np

def create_normal_image(size=(256, 256), color=(200, 200, 200)):
    """创建正常图像（灰色背景）"""
    img = Image.new('RGB', size, color)
    draw = ImageDraw.Draw(img)
    # 画一个简单的圆形
    draw.ellipse([50, 50, 206, 206], fill=(150, 150, 150))
    return img

def create_anomaly_image(size=(256, 256), color=(200, 200, 200)):
    """创建异常图像（带红色标记）"""
    img = Image.new('RGB', size, color)
    draw = ImageDraw.Draw(img)
    # 画一个圆形
    draw.ellipse([50, 50, 206, 206], fill=(150, 150, 150))
    # 添加红色异常区域
    draw.ellipse([100, 100, 156, 156], fill=(255, 0, 0))
    return img

def create_ground_truth_mask(size=(256, 256)):
    """创建ground truth mask"""
    img = Image.new('L', size, 0)  # 黑色背景
    draw = ImageDraw.Draw(img)
    # 白色区域表示异常
    draw.ellipse([100, 100, 156, 156], fill=255)
    return img

# 创建目录结构
os.makedirs('test_data/bottle/train/good', exist_ok=True)
os.makedirs('test_data/bottle/test/good', exist_ok=True)
os.makedirs('test_data/bottle/test/broken_large', exist_ok=True)
os.makedirs('test_data/bottle/ground_truth/broken_large', exist_ok=True)

# 创建训练图片（正常样本）
for i in range(3):
    img = create_normal_image()
    img.save(f'test_data/bottle/train/good/{i:03d}.png')
    print(f"Created: test_data/bottle/train/good/{i:03d}.png")

# 创建测试图片（正常样本）
for i in range(2):
    img = create_normal_image()
    img.save(f'test_data/bottle/test/good/{i:03d}.png')
    print(f"Created: test_data/bottle/test/good/{i:03d}.png")

# 创建测试图片（异常样本）
for i in range(2):
    img = create_anomaly_image()
    img.save(f'test_data/bottle/test/broken_large/{i:03d}.png')
    
    # 创建对应的ground truth mask
    mask = create_ground_truth_mask()
    mask.save(f'test_data/bottle/ground_truth/broken_large/{i:03d}_mask.png')
    print(f"Created: test_data/bottle/test/broken_large/{i:03d}.png")
    print(f"Created: test_data/bottle/ground_truth/broken_large/{i:03d}_mask.png")

print("\n✓ 测试数据创建完成！")
print("  - 3 张正常训练图片")
print("  - 2 张正常测试图片")
print("  - 2 张异常测试图片（带 ground truth）")
