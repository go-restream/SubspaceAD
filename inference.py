"""
使用保存的 SubspaceAD 模型进行推理
"""
import os
import json
import pickle
import argparse
import logging
from pathlib import Path
from typing import List, Union

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2

from src.subspacead.config import parse_layer_indices, parse_grouped_layers
from src.subspacead.core.extractor import FeatureExtractor
from src.subspacead.post_process.scoring import calculate_anomaly_scores

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SubspaceADModel:
    """SubspaceAD 推理模型"""
    
    def __init__(self, model_path):
        self.model_path = Path(model_path)

        # 加载配置
        config_path = self.model_path / "config.json"
        with open(config_path, "r") as f:
            self.config = json.load(f)

        # 加载 PCA 参数
        pca_path = self.model_path / "pca_params.pkl"
        with open(pca_path, "rb") as f:
            self.pca_params = pickle.load(f)

        # 初始化 DINOv2 特征提取器
        logging.info(f"Loading DINOv2 model: {self.config['model_ckpt']}")
        self.extractor = FeatureExtractor(self.config["model_ckpt"])

        # 解析参数
        self.layers = parse_layer_indices(self.config["layers"])
        self.grouped_layers = (
            parse_grouped_layers(self.config.get("grouped_layers", ""))
            if self.config["agg_method"] == "group" else []
        )

        # 获取阈值
        self.threshold_img = self.config.get("threshold_img", None)
        self.threshold_px = self.config.get("threshold_px", None)

        logging.info(f"✓ Model loaded from {model_path}")
        logging.info(f"  - PCA components: {self.pca_params['k']}")
        logging.info(f"  - Image threshold: {self.threshold_img}")
        logging.info(f"  - K-shot: {self.config['k_shot']}")
    
    def preprocess(self, image_path):
        """预处理图片"""
        img = Image.open(image_path).convert("RGB")
        return img
    
    def extract_features(self, pil_img):
        """提取 DINOv2 特征"""
        tokens, (h_p, w_p), _ = self.extractor.extract_tokens(
            [pil_img],
            self.config["image_res"],
            self.layers,
            self.config["agg_method"],
            self.grouped_layers,
            self.config["docrop"],
            use_clahe=self.config["use_clahe"],
            dino_saliency_layer=self.config["dino_saliency_layer"],
        )
        return tokens, (h_p, w_p)
    
    def compute_anomaly_score(self, tokens):
        """计算异常分数"""
        b, _, _, c = tokens.shape
        tokens_reshaped = tokens.reshape(b * -1, c)
        
        scores = calculate_anomaly_scores(
            tokens_reshaped,
            self.pca_params,
            self.config["score_method"],
            self.config["drop_k"],
        )
        return scores
    
    def post_process(self, anomaly_map, target_size):
        """后处理异常图"""
        # 调整大小
        anomaly_map_resized = cv2.resize(
            anomaly_map, (target_size[1], target_size[0]), 
            interpolation=cv2.INTER_LINEAR
        )
        # 高斯模糊
        sigma = 4.0
        k_size = 3
        anomaly_map_blurred = cv2.GaussianBlur(
            anomaly_map_resized, (k_size, k_size), sigma
        )
        return anomaly_map_blurred
    
    def predict(self, image_path, return_visualization=False):
        """
        对单张图片进行异常检测
        
        返回:
            dict: {
                "is_anomaly": bool,
                "anomaly_score": float,
                "anomaly_map": np.ndarray,
                "threshold": float
            }
        """
        # 预处理
        pil_img = self.preprocess(image_path)
        original_size = pil_img.size
        
        # 提取特征
        tokens, (h_p, w_p) = self.extract_features(pil_img)
        
        # 计算异常分数
        scores = self.compute_anomaly_score(tokens)
        anomaly_map = scores.reshape(h_p, w_p)
        
        # 后处理
        anomaly_map_final = self.post_process(anomaly_map, original_size)

        # 归一化用于可视化
        anomaly_map_norm = (anomaly_map_final - anomaly_map_final.min()) / \
                          (anomaly_map_final.max() - anomaly_map_final.min() + 1e-8)

        # 计算图片级分数（使用与训练一致的方法）
        if self.config["img_score_agg"] == "max":
            img_score = float(np.max(anomaly_map_final))
        elif self.config["img_score_agg"] == "p99":
            img_score = float(np.percentile(anomaly_map_final, 99))
        elif self.config["img_score_agg"] == "mtop5":
            img_score = float(np.mean(np.sort(anomaly_map_final.flatten())[-5:]))
        elif self.config["img_score_agg"] == "mtop1p":
            from src.subspacead.utils.common import topk_mean
            img_score = float(topk_mean(anomaly_map_final, frac=0.01))
        else:  # default: mean
            img_score = float(np.mean(anomaly_map_final))
        
        # 判断是否异常
        is_anomaly = False
        if self.threshold_img is not None:
            is_anomaly = img_score > self.threshold_img
        else:
            # 如果没有阈值，使用启发式
            is_anomaly = img_score > np.percentile([img_score], 50)  # 简单示例
        
        result = {
            "is_anomaly": is_anomaly,
            "anomaly_score": img_score,
            "anomaly_map": anomaly_map_final,
            "anomaly_map_normalized": anomaly_map_norm,
            "threshold": self.threshold_img,
        }
        
        # 可视化
        if return_visualization:
            result["visualization"] = self._create_visualization(
                pil_img, anomaly_map_norm, anomaly_map_final, is_anomaly, img_score
            )
        
        return result
    
    def _create_visualization(self, pil_img, anomaly_map_norm, anomaly_map_final, is_anomaly, score):
        """创建可视化结果"""
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        # 原图
        axes[0].imshow(pil_img)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        # 异常热力图
        im = axes[1].imshow(anomaly_map_norm, cmap="jet", vmin=0, vmax=1)
        axes[1].set_title(f"Anomaly Map (Score: {score:.2f})")
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1])

        # 叠加图 + 红线框标识异常区域
        axes[2].imshow(pil_img)
        axes[2].imshow(anomaly_map_norm, cmap="jet", alpha=0.5, vmin=0, vmax=1)

        # 用红线框出异常区域
        if is_anomaly:
            # 找到异常区域（使用阈值二值化）
            binary_map = (anomaly_map_norm > 0.3).astype(np.uint8) * 255

            # 形态学操作清理噪声
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            binary_map = cv2.morphologyEx(binary_map, cv2.MORPH_CLOSE, kernel)
            binary_map = cv2.morphologyEx(binary_map, cv2.MORPH_OPEN, kernel)

            # 查找轮廓并画框
            contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # 转换为图片坐标（因为 anomaly_map_norm 可能被 resize 过）
            h, w = anomaly_map_norm.shape
            scale_x = pil_img.width / w
            scale_y = pil_img.height / h

            # 过滤小区域并计算面积和异常分数
            valid_contours = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area >= 100:
                    # 计算该区域的异常分数
                    mask = np.zeros_like(binary_map)
                    cv2.fillPoly(mask, [contour], 255)
                    region_scores = anomaly_map_final[mask > 0]
                    local_score = float(np.max(region_scores))
                    valid_contours.append((contour, area, local_score))

            # 按面积降序排序，取TOP3
            valid_contours.sort(key=lambda x: x[1], reverse=True)
            top3_area = valid_contours[:3]

            # 从面积TOP3中，再按异常分数排序，取TOP1
            top3_area.sort(key=lambda x: x[2], reverse=True)
            top_contours = top3_area[:1]

            # 输出异常位置信息
            print("\n" + "=" * 50)
            total_count = len(valid_contours)
            if total_count > 3:
                print(f"异常区域检测结果（共 {total_count} 个，从面积 TOP 3 中选异常分数最高的 TOP 1）")
            else:
                print(f"异常区域检测结果（共 {total_count} 个，标注异常分数最高的 TOP 1）")
            print("=" * 50)

            bbox_count = 0
            for contour, area, local_score in top_contours:
                # 获取边界框
                x, y, w_box, h_box = cv2.boundingRect(contour)

                # 缩放到原图坐标
                x1 = int(x * scale_x)
                y1 = int(y * scale_y)
                x2 = int((x + w_box) * scale_x)
                y2 = int((y + h_box) * scale_y)

                bbox_count += 1

                # 打印异常位置信息
                print(f"异常区域 #{bbox_count}:")
                print(f"  - 位置: ({x1}, {y1}) → ({x2}, {y2})")
                print(f"  - 尺寸: {x2 - x1} × {y2 - y1} 像素")
                print(f"  - 面积: {area:.1f}")
                print(f"  - 异常分数: {local_score:.4f}")

                # 画红色矩形框，线宽 3
                rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                   fill=False, edgecolor="red", linewidth=3)
                axes[2].add_patch(rect)

                # 添加序号标签文字
                label_text = f"#{bbox_count}"
                # 计算标签位置（优先放在框的右下角外部）
                img_h = pil_img.height
                label_x = x2 + 2  # 框的右侧
                label_y = min(y2 + 2, img_h - 1)  # 框的下侧

                # 如果右侧超出图片宽度，则放在左上角外部
                if label_x > pil_img.width - 15:
                    label_x = max(x1 - 15, 0)
                    label_y = max(y1 - 8, 0)
                    va = "bottom"
                else:
                    va = "top"

                # 绘制文字（小尺寸，简洁样式）
                axes[2].text(label_x, label_y, label_text,
                           color="yellow", fontsize=7, fontweight="bold",
                           bbox=dict(boxstyle="square,pad=0.5",
                                   facecolor="red",
                                   edgecolor="none",
                                   alpha=0),
                           verticalalignment=va)

            print(f"共标注 {bbox_count} 个异常区域（面积 TOP 3 中异常分数最高的区域）")
            if total_count > 1:
                print(f"另有 {total_count - 1} 个异常区域未显示")
            print("=" * 50 + "\n")

        status = "ANOMALY" if is_anomaly else "NORMAL"
        color = "red" if is_anomaly else "green"
        axes[2].set_title(f"Overlay: {status}", color=color, fontsize=14, fontweight="bold")
        axes[2].axis("off")

        plt.tight_layout()
        return fig


def collect_image_paths(image_path: Union[str, Path]) -> List[Path]:
    """
    收集图片路径列表
    - 如果是文件: 返回包含该文件的列表
    - 如果是目录: 返回目录下所有 png/bmp/jpg 文件
    """
    path = Path(image_path)

    if path.is_file():
        return [path]
    elif path.is_dir():
        # 支持的图片格式
        valid_extensions = {'.png', '.bmp', '.jpg', '.jpeg'}
        image_files = []

        for ext in valid_extensions:
            image_files.extend(path.glob(f"*{ext}"))
            image_files.extend(path.glob(f"*{ext.upper()}"))

        # 去重并排序
        image_files = sorted(set(image_files))
        return image_files
    else:
        raise ValueError(f"路径不存在: {image_path}")


def main():
    parser = argparse.ArgumentParser(description="SubspaceAD Inference")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to saved model directory")
    parser.add_argument("--image_path", type=str, required=True,
                       help="Path to image or directory for inference (supports png/bmp/jpg)")
    parser.add_argument("--output_dir", type=str, default="inference_results",
                       help="Directory to save results")
    parser.add_argument("--visualize", action="store_true",
                       help="Create and save visualization")
    parser.add_argument("--save_summary", action="store_true",
                       help="Save summary results to JSON file")

    args = parser.parse_args()

    # 设置日志
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # 加载模型
    model = SubspaceADModel(args.model_path)

    # 收集图片路径
    image_paths = collect_image_paths(args.image_path)

    if len(image_paths) == 0:
        logging.warning(f"未找到任何图片文件: {args.image_path}")
        return

    is_batch = len(image_paths) > 1
    if is_batch:
        logging.info(f"找到 {len(image_paths)} 张图片，开始批量推理...")

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 存储所有结果用于汇总
    all_results = []
    anomaly_count = 0

    # 遍历处理每张图片
    for i, image_path in enumerate(image_paths, 1):
        if is_batch:
            logging.info(f"[{i}/{len(image_paths)}] Processing: {image_path.name}")
        else:
            logging.info(f"Processing: {image_path}")

        result = model.predict(str(image_path), return_visualization=args.visualize)

        # 打印结果
        print("\n" + "="*50)
        print("检测结果")
        print("="*50)
        print(f"图片: {image_path}")
        print(f"状态: {'🔴 异常' if result['is_anomaly'] else '✅ 正常'}")
        print(f"异常分数: {result['anomaly_score']:.4f}")
        print(f"阈值: {result['threshold']}")
        print("="*50)

        if result['is_anomaly']:
            anomaly_count += 1

        # 保存结果
        # 保存异常图
        output_path = Path(args.output_dir) / image_path.stem
        np.save(f"{output_path}_anomaly_map.npy", result["anomaly_map"])
        logging.info(f"✓ 异常图已保存: {output_path}_anomaly_map.npy")

        # 保存可视化
        if args.visualize and "visualization" in result:
            viz_path = f"{output_path}_result.png"
            result["visualization"].savefig(viz_path, dpi=150, bbox_inches="tight")
            plt.close(result["visualization"])
            logging.info(f"✓ 可视化已保存: {viz_path}")

        # 记录结果用于汇总
        all_results.append({
            "image": str(image_path),
            "is_anomaly": result["is_anomaly"],
            "anomaly_score": result["anomaly_score"],
            "threshold": result["threshold"]
        })

    # 打印批量处理汇总
    if is_batch:
        print("\n" + "="*60)
        print("批量推理汇总")
        print("="*60)
        print(f"总处理图片数: {len(image_paths)}")
        print(f"异常图片数: {anomaly_count}")
        print(f"正常图片数: {len(image_paths) - anomaly_count}")
        print(f"异常率: {anomaly_count / len(image_paths) * 100:.2f}%")
        print("="*60)

        # 保存汇总结果
        if args.save_summary:
            summary_path = Path(args.output_dir) / "inference_summary.json"
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump({
                    "total_images": len(image_paths),
                    "anomaly_count": anomaly_count,
                    "normal_count": len(image_paths) - anomaly_count,
                    "anomaly_rate": anomaly_count / len(image_paths),
                    "results": all_results
                }, f, indent=2, ensure_ascii=False)
            logging.info(f"✓ 汇总结果已保存: {summary_path}")


if __name__ == "__main__":
    main()
