"""
保存 SubspaceAD 模型（PCA 参数 + 配置）
"""
import os
import json
import pickle
import argparse
import logging
from pathlib import Path
import glob

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.subspacead.config import get_args, parse_layer_indices, parse_grouped_layers
from src.subspacead.core.extractor import FeatureExtractor
from src.subspacead.core.pca import PCAModel, KernelPCAModel
from src.subspacead.data.datasets import get_dataset_handler
from src.subspacead.data.transforms import get_augmentation_transform

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_args_with_train_dir():
    """扩展的参数解析，支持自定义训练图片目录"""
    parser = argparse.ArgumentParser(
        description="SubspaceAD Model Saver - Save PCA parameters for inference"
    )
    parser.add_argument(
        "--train_dir",
        type=str,
        default=None,
        help="训练图片目录或数据集根目录。"
             "如果指定包含 train/ 子目录的路径，会自动使用 train/ 作为训练目录，"
             "并查找同级的 val/ 目录作为验证集。"
             "示例: --train_dir path/to/datasets（会使用 datasets/train/ 和 datasets/val/）"
     )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="mvtec_ad",
        help="数据集名称（用于默认训练路径）"
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="test_data",
        help="数据集根路径"
    )
    parser.add_argument(
        "--categories",
        type=str,
        nargs="+",
        default=None,
        help="指定类别"
    )
    parser.add_argument(
        "--model_ckpt",
        type=str,
        default="facebook/dinov2-with-registers-large",
        help="DINOv2 模型 checkpoint"
    )
    parser.add_argument(
        "--image_res",
        type=int,
        default=256,
        help="图片分辨率"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="批处理大小"
    )
    parser.add_argument(
        "--k_shot",
        type=int,
        default=4,
        help="使用的训练图片数量"
    )
    parser.add_argument(
        "--aug_count",
        type=int,
        default=30,
        help="数据增强倍数"
    )
    parser.add_argument(
        "--aug_list",
        type=str,
        nargs="+",
        default=["rotate"],
        help="数据增强类型列表"
    )
    parser.add_argument(
        "--pca_dim",
        type=int,
        default=None,
        help="PCA 维度（与 pca_ev 二选一）"
    )
    parser.add_argument(
        "--pca_ev",
        type=float,
        default=0.99,
        help="PCA 解释方差比"
    )
    parser.add_argument(
        "--whiten",
        action="store_true",
        help="PCA 白化"
    )
    parser.add_argument(
        "--use_kernel_pca",
        action="store_true",
        help="使用核 PCA"
    )
    parser.add_argument(
        "--kernel_pca_kernel",
        type=str,
        default="rbf",
        help="核 PCA 核函数类型"
    )
    parser.add_argument(
        "--kernel_pca_gamma",
        type=float,
        default=None,
        help="核 PCA gamma 参数"
    )
    parser.add_argument(
        "--score_method",
        type=str,
        default="reconstruction",
        choices=["reconstruction", "mahalanobis", "euclidean", "cosine"],
        help="异常评分方法"
    )
    parser.add_argument(
        "--drop_k",
        type=int,
        default=0,
        help="丢弃前 k 个主成分"
    )
    parser.add_argument(
        "--img_score_agg",
        type=str,
        default="mtop1p",
        choices=["max", "p99", "mtop5", "mtop1p", "mean"],
        help="图片级分数聚合方法"
    )
    parser.add_argument(
        "--layers",
        type=str,
        default="-12,-13,-14,-15,-16,-17,-18",
        help="使用的 DINOv2 层索引"
    )
    parser.add_argument(
        "--agg_method",
        type=str,
        default="mean",
        choices=["concat", "mean", "group"],
        help="特征聚合方法"
    )
    parser.add_argument(
        "--grouped_layers",
        type=str,
        default=None,
        help="分组层聚合参数"
    )
    parser.add_argument(
        "--docrop",
        action="store_true",
        help="使用中心裁剪"
    )
    parser.add_argument(
        "--use_clahe",
        action="store_true",
        help="使用 CLAHE 增强"
    )
    parser.add_argument(
        "--dino_saliency_layer",
        type=int,
        default=6,
        help="DINO 显著性层"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="models",
        help="模型保存目录"
    )
    return parser.parse_args()


def save_model(args, pca_params, extractor, threshold_img=None, threshold_px=None, save_dir="models", category_name=None):
    """保存模型参数到磁盘"""
    os.makedirs(save_dir, exist_ok=True)

    # 确定类别名称
    if category_name:
        cat_name = category_name
    elif args.categories:
        cat_name = args.categories[0]
    else:
        cat_name = "custom"

    model_name = f"{args.dataset_name}_{cat_name}_k{args.k_shot}"
    model_path = os.path.join(save_dir, model_name)
    os.makedirs(model_path, exist_ok=True)

    # 1. 保存 PCA 参数
    pca_path = os.path.join(model_path, "pca_params.pkl")
    with open(pca_path, "wb") as f:
        pickle.dump(pca_params, f)
    logging.info(f"✓ PCA 参数已保存: {pca_path}")

    # 2. 保存配置
    config_path = os.path.join(model_path, "config.json")
    config_dict = vars(args)

    # 添加阈值信息（如果有）
    if threshold_img is not None:
        config_dict["threshold_img"] = float(threshold_img)
    if threshold_px is not None:
        config_dict["threshold_px"] = float(threshold_px)

    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)
    logging.info(f"✓ 配置已保存: {config_path}")

    # 3. 保存训练图片列表（用于复现）
    train_images_path = os.path.join(model_path, "train_images.txt")
    # 注意：这里不保存实际图片，只保存路径信息

    model_info = {
        "model_name": model_name,
        "model_path": model_path,
        "pca_params_path": pca_path,
        "config_path": config_path,
        "dino_model": args.model_ckpt,
        "k_shot": args.k_shot,
        "aug_count": args.aug_count,
        "pca_components": pca_params["k"],
        "threshold_img": float(threshold_img) if threshold_img else None,
        "threshold_px": float(threshold_px) if threshold_px else None,
    }

    info_path = os.path.join(model_path, "model_info.json")
    with open(info_path, "w") as f:
        json.dump(model_info, f, indent=2)
    logging.info(f"✓ 模型信息已保存: {info_path}")

    return model_path


def main():
    args = get_args_with_train_dir()

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )

    # 解析 layer 参数
    layers = parse_layer_indices(args.layers)
    grouped_layers = (
        parse_grouped_layers(args.grouped_layers) if args.agg_method == "group" else []
    )

    # 初始化模型
    extractor = FeatureExtractor(args.model_ckpt)

    # 获取训练图片
    if args.train_dir:
        train_dir_path = Path(args.train_dir)

        # 检查是否是包含 train/ 子目录的数据集根目录
        if (train_dir_path / "train").exists() and (train_dir_path / "train").is_dir():
            # 使用标准的 train/ 目录
            actual_train_dir = train_dir_path / "train"
            logging.info(f"检测到标准目录结构，使用: {actual_train_dir}")
            parent_dir = train_dir_path  # val/ 在数据集根目录下
        else:
            # 直接使用指定的目录作为训练目录
            actual_train_dir = train_dir_path
            parent_dir = train_dir_path.parent

        logging.info(f"使用训练目录: {actual_train_dir}")

        # 递归查找训练目录下的所有图片（支持子目录结构）
        train_paths = sorted(glob.glob(str(actual_train_dir / "**" / "*.png"), recursive=True) +
                            glob.glob(str(actual_train_dir / "**" / "*.jpg"), recursive=True))

        if not train_paths:
            logging.error(f"在 {actual_train_dir} 中未找到任何图片")
            return

        # 从训练目录名推断类别名
        category_name = actual_train_dir.name
        categories = [category_name]

        # 尝试在父目录级别查找 val/ 目录
        val_paths = []
        val_dir = parent_dir / "val"
        print(f"[INFO] 检查验证集目录: {val_dir}, 存在: {val_dir.exists()}")
        if val_dir.exists() and val_dir.is_dir():
            # 递归查找 val/ 目录下的所有图片（支持子目录结构）
            val_paths = sorted(glob.glob(str(val_dir / "**" / "*.png"), recursive=True) +
                             glob.glob(str(val_dir / "**" / "*.jpg"), recursive=True))
            print(f"[INFO] ✓ 找到验证集目录: {val_dir}, 共 {len(val_paths)} 张图片")
            if len(val_paths) > 0:
                print(f"[INFO]   示例验证图片: {val_paths[:3]}")
        else:
            print(f"[WARNING] 未找到验证集目录: {val_dir}")
    else:
        # 使用数据集默认路径
        if args.categories:
            categories = args.categories
        else:
            categories = sorted([
                f.name for f in Path(args.dataset_path).iterdir()
                if f.is_dir() and f.name != "split_csv" and f.name != "ground_truth_val"
            ])

    for category in categories:
        logging.info(f"--- Processing Category: {category} ---")

        # 如果没有使用自定义训练目录，从数据集获取路径
        if not args.train_dir:
            handler = get_dataset_handler(args.dataset_name, args.dataset_path, category)
            train_paths = handler.get_train_paths()
            val_paths = handler.get_validation_paths()
        
        if not train_paths:
            logging.warning(f"No training images found for {category}. Skipping.")
            continue
        
        # K-shot 采样
        if args.k_shot is not None:
            import random
            random.shuffle(train_paths)
            train_paths = train_paths[:args.k_shot]
        
        # 数据增强
        aug_transform = None
        if args.k_shot is not None and args.aug_count > 0 and args.aug_list:
            aug_transform = get_augmentation_transform(args.aug_list, args.image_res)
        
        # 拟合 PCA
        temp_img = Image.open(train_paths[0]).convert("RGB")
        temp_tokens, (h_p, w_p), _ = extractor.extract_tokens(
            [temp_img], args.image_res, layers, args.agg_method, 
            grouped_layers, args.docrop, use_clahe=args.use_clahe,
            dino_saliency_layer=args.dino_saliency_layer,
        )
        feature_dim = temp_tokens.shape[-1]
        num_aug_multiplier = (1 + args.aug_count) if aug_transform else 1
        total_train_images = len(train_paths) * num_aug_multiplier
        total_tokens = total_train_images * h_p * w_p
        num_batches = args.batch_size
        
        def feature_generator_full():
            all_imgs_to_process = []
            for path in train_paths:
                pil_img = Image.open(path).convert("RGB")
                all_imgs_to_process.append(pil_img)
                if aug_transform:
                    for _ in range(args.aug_count):
                        all_imgs_to_process.append(aug_transform(pil_img))
            
            for i in range(0, len(all_imgs_to_process), args.batch_size):
                img_batch = all_imgs_to_process[i:i + args.batch_size]
                tokens, _, _ = extractor.extract_tokens(
                    img_batch, args.image_res, layers, args.agg_method,
                    grouped_layers, args.docrop, use_clahe=args.use_clahe,
                    dino_saliency_layer=args.dino_saliency_layer,
                )
                tokens_flat = tokens.reshape(-1, feature_dim)
                yield tokens_flat
        
        pca_model = PCAModel(k=args.pca_dim, ev=args.pca_ev, whiten=args.whiten)
        pca_params = pca_model.fit(
            feature_generator_full, feature_dim, total_tokens, num_batches
        )
        
        # 如果有验证集，计算阈值
        threshold_img, threshold_px = None, None
        print(f"[INFO] 验证集检查: val_paths 长度 = {len(val_paths) if val_paths else 0}")
        if val_paths and len(val_paths) > 0:
            print(f"[INFO] 开始计算验证集阈值，共 {len(val_paths)} 张图片...")
            val_img_scores = []
            val_px_scores = []

            for path in val_paths[:20]:  # 限制数量加快速度
                print(f"[INFO]   处理验证图片: {path}")
                pil_img = Image.open(path).convert("RGB")
                is_anomaly = "good" not in path and "Normal" not in path

                tokens, _, _ = extractor.extract_tokens(
                    [pil_img], args.image_res, layers, args.agg_method,
                    grouped_layers, args.docrop, use_clahe=args.use_clahe,
                    dino_saliency_layer=args.dino_saliency_layer,
                )
                tokens_flat = tokens.reshape(-1, feature_dim)

                # 使用与推理一致的评分方法
                from subspacead.post_process.scoring import calculate_anomaly_scores
                scores = calculate_anomaly_scores(
                    tokens_flat, pca_params, args.score_method, args.drop_k
                )

                # 图片级分数（使用与 main.py 一致的方法）
                if args.img_score_agg == "max":
                    img_score = float(np.max(scores))
                elif args.img_score_agg == "p99":
                    img_score = float(np.percentile(scores, 99))
                elif args.img_score_agg == "mtop5":
                    img_score = float(np.mean(np.sort(scores)[-5:]))
                elif args.img_score_agg == "mtop1p":
                    from subspacead.utils.common import topk_mean
                    img_score = float(topk_mean(scores, frac=0.01))
                else:  # default: mean
                    img_score = float(np.mean(scores))

                val_img_scores.append({
                    "path": path,
                    "score": img_score,
                    "is_anomaly": is_anomaly
                })

            # 使用正常样本的 95% 分位数作为阈值
            normal_scores = [x["score"] for x in val_img_scores if not x["is_anomaly"]]
            anomaly_scores = [x["score"] for x in val_img_scores if x["is_anomaly"]]

            print(f"\n{'='*70}")
            print(f"[VALIDATION RESULTS]")
            print(f"{'='*70}")
            print(f"Score Method: {args.score_method}")
            print(f"Image Score Aggregation: {args.img_score_agg}")
            print(f"Total validation images: {len(val_img_scores)}")
            print(f"  - Normal samples: {len(normal_scores)}")
            print(f"  - Anomaly samples: {len(anomaly_scores)}")
            print(f"")

            # 样本分数表格
            normal_items = [x for x in val_img_scores if not x["is_anomaly"]]
            anomaly_items = [x for x in val_img_scores if x["is_anomaly"]]

            # 正常样本表格
            if normal_items:
                print(f"Normal samples scores:")
                print(f"┌{'─'*40}┬{'─'*12}┐")
                print(f"│{'Image':^40}│{'Score':^12}│")
                print(f"├{'─'*40}┼{'─'*12}┤")
                for item in normal_items:
                    name = Path(item['path']).parent.name + "/" + Path(item['path']).name
                    print(f"│{name:^40}│{item['score']:>10.4f} │")
                print(f"├{'─'*40}┼{'─'*12}┤")
                print(f"│{'Range':^40}│[{min(normal_scores):.4f}, {max(normal_scores):.4f}]│")
                print(f"│{'Mean':^40}│{np.mean(normal_scores):>10.4f} │")
                print(f"│{'Std':^40}│{np.std(normal_scores):>10.4f} │")
                print(f"└{'─'*40}┴{'─'*12}┘")
                print("")

            # 异常样本表格
            if anomaly_items:
                print(f"Anomaly samples scores:")
                print(f"┌{'─'*40}┬{'─'*12}┐")
                print(f"│{'Image':^40}│{'Score':^12}│")
                print(f"├{'─'*40}┼{'─'*12}┤")
                for item in anomaly_items:
                    name = Path(item['path']).parent.name + "/" + Path(item['path']).name
                    print(f"│{name:^40}│{item['score']:>10.4f} │")
                print(f"├{'─'*40}┼{'─'*12}┤")
                print(f"│{'Range':^40}│[{min(anomaly_scores):.4f}, {max(anomaly_scores):.4f}]│")
                print(f"│{'Mean':^40}│{np.mean(anomaly_scores):>10.4f} │")
                print(f"│{'Std':^40}│{np.std(anomaly_scores):>10.4f} │")
                print(f"└{'─'*40}┴{'─'*12}┘")
                print("")

            if normal_scores:
                threshold_img = np.percentile(normal_scores, 95)
                print(f"Threshold (95th percentile of normal): {threshold_img:.4f}")
                print("")

                # 使用阈值进行分类并计算指标
                y_true = [1 if x["is_anomaly"] else 0 for x in val_img_scores]
                y_pred = [1 if x["score"] >= threshold_img else 0 for x in val_img_scores]
                y_scores = [x["score"] for x in val_img_scores]

                from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix, accuracy_score

                # 计算 AUROC
                try:
                    auroc = roc_auc_score(y_true, y_scores)
                except:
                    auroc = None

                # 基于 F1 阈值的指标
                try:
                    f1 = f1_score(y_true, y_pred)
                    precision = precision_score(y_true, y_pred, zero_division=0)
                    recall = recall_score(y_true, y_pred, zero_division=0)
                    accuracy = accuracy_score(y_true, y_pred)
                except:
                    f1 = precision = recall = accuracy = None

                # 混淆矩阵
                try:
                    cm = confusion_matrix(y_true, y_pred)
                except:
                    cm = None

                # 指标表格
                print(f"Validation Metrics (threshold={threshold_img:.4f}):")
                print(f"┌{'─'*20}┬{'─'*12}┐")
                print(f"│{'Metric':^20}│{'Value':^12}│")
                print(f"├{'─'*20}┼{'─'*12}┤")
                if auroc is not None:
                    print(f"│{'AUROC':^20}│{auroc:^10.4f} │")
                if f1 is not None:
                    print(f"│{'F1 Score':^20}│{f1:^10.4f} │")
                    print(f"│{'Precision':^20}│{precision:^10.4f} │")
                    print(f"│{'Recall':^20}│{recall:^10.4f} │")
                    print(f"│{'Accuracy':^20}│{accuracy:^10.4f} │")
                print(f"└{'─'*20}┴{'─'*12}┘")
                print("")

                # 混淆矩阵表格
                if cm is not None:
                    print(f"Confusion Matrix:")
                    print(f"┌{'─'*20}┬{'─'*18}┬{'─'*18}┐")
                    print(f"│{'':^20}│{'Predicted Normal':^18}│{'Predicted Anomaly':^18}│")
                    print(f"├{'─'*20}┼{'─'*18}┼{'─'*18}┤")
                    print(f"│{'Actual Normal':^20}│{str(cm[0,0]):^18}│{str(cm[0,1]):^18}│")
                    print(f"│{'Actual Anomaly':^20}│{str(cm[1,0]):^18}│{str(cm[1,1]):^18}│")
                    print(f"└{'─'*20}┴{'─'*18}┴{'─'*18}┘")
                    print("")

            print(f"{'='*70}\n")

        # 保存模型
        print(f"\n{'='*60}")
        print(f"[SAVING MODEL]")
        print(f"{'='*60}")
        print(f"Model will be saved with:")
        print(f"  - score_method: {args.score_method}")
        print(f"  - img_score_agg: {args.img_score_agg}")
        print(f"  - threshold_img: {threshold_img:.4f}" if threshold_img else "  - threshold_img: None")
        print(f"{'='*60}\n")

        model_path = save_model(args, pca_params, extractor, threshold_img, threshold_px, category_name=category)
        print(f"\n✓ 模型已保存到: {model_path}")


if __name__ == "__main__":
    main()
