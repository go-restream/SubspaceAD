# SubspaceAD Model Saving and Inference Guide

## 📁 New Files

```
SubspaceAD/
├── save_model.py      # Save trained model
├── inference.py        # Perform inference using saved model
└── INFERENCE_GUIDE.md  # This document
```

---

## 🚀 Step 1: Save Model

Fit PCA using training images and save model parameters:

### Method 1: Use Dataset Default Path

```bash
# Activate virtual environment
source .venv/bin/activate

# 1-shot model
python save_model.py \
    --dataset_name mvtec_ad \
    --train_dir datasets/mvtec_ad \
    --categories bottle \
    --model_ckpt facebook/dinov3-vitl16-pretrain-lvd1689m \
    --image_res 256 \
    --k_shot 1 \
    --aug_count 30 \
    --aug_list rotate \
    --pca_ev 0.99 \
    --score_method reconstruction \
    --img_score_agg mtop1p

# 4-shot model
python save_model.py \
    --dataset_name mvtec_ad \
    --train_dir datasets/mvtec_ad \
    --model_ckpt facebook/dinov3-vitl16-pretrain-lvd1689m\
    --image_res 256 \
    --k_shot 4 \
    --aug_count 30 \
    --aug_list rotate \
    --pca_ev 0.99 \
    --score_method reconstruction \
    --img_score_agg mtop1p
```

### Method 2: Use Custom Training Image Directory

If your training images are not in the standard `train/good/` directory structure, you can use the `--train_dir` parameter to directly specify the training image directory:

```bash
# Use custom training directory
python save_model.py \
    --train_dir path/to/your/training_images \
    --model_ckpt facebook/dinov3-vitl16-pretrain-lvd1689m \
    --image_res 256 \
    --k_shot 4 \
    --aug_count 30 \
    --aug_list rotate \
    --pca_ev 0.99 \
    --score_method reconstruction \
    --img_score_agg mtop1p \
    --save_dir models
```

**Training Directory Requirements**:
- The directory should contain normal (defect-free) sample images
- Supported image formats: `.png`, `.jpg`
- Images will be automatically shuffled, then the number specified by `--k_shot` parameter will be used for training

**Validation Set Support**:
If you need to use a validation set to calculate detection thresholds in a custom directory, you can create a `val/` directory at the same level as the training directory:

```
your_datasets/
├── train/    # Training images (normal samples)
│   ├── 001.png
│   ├── 002.png
│   └── ...
└── val/                    # Validation set (optional)
    ├── good/               # Normal samples (used for threshold calculation)
    │   ├── 001.png
    │   └── ...
    └── defect/             # Anomaly samples (optional)
        └── ...
```

Purpose of validation set:
- Use normal samples from `val/good/` to calculate detection threshold (95% percentile of normal sample scores)
- Anomaly samples in `val/defect/` are for reference only and do not affect threshold calculation
- If no validation set is available, the threshold will be `None`, and heuristic judgment will be used during inference

### 📦 Saved Contents

```
models/mvtec_ad_bottle_k4/
├── pca_params.pkl        # PCA parameters (mean, principal components, eigenvalues, etc.) ~8MB
├── config.json           # Model configuration (including threshold)
└── model_info.json       # Model metadata
```

### ⚙️ Parameter Description

| Parameter | Description | Default Value |
|------|------|--------|
| `--train_dir` | Custom training image directory path | None (use dataset default path) |
| `--dataset_name` | Dataset name | mvtec_ad |
| `--dataset_path` | Dataset root path | test_data |
| `--categories` | Specify category | None (all categories) |
| `--k_shot` | Number of samples used for training | 4 |
| `--aug_count` | Data augmentation multiplier | 30 |
| `--aug_list` | Augmentation type (rotate) | rotate |
| `--pca_ev` | PCA explained variance ratio | 0.99 |
| `--score_method` | Scoring method (reconstruction/mahalanobis) | reconstruction |
| `--img_score_agg` | Image-level score aggregation method (max/p99/mtop5/mtop1p/mean) | mtop1p |
| `--save_dir` | Model save directory | models |

---

## 🔍 Step 2: Use Model for Inference

### Single Image Inference

```bash
python inference.py \
    --model_path models/mvtec_ad_train_k4 \
    --image_path test_data/bottle/test/broken_large/005.png \
    --output_dir results/inference \
    --visualize
```

### Batch Directory Inference

The `--image_path` parameter supports directory paths and will automatically iterate through all image files in the directory (supports `.png`, `.bmp`, `.jpg` formats):

```bash
# Infer the entire test directory
python inference.py \
    --model_path models/mvtec_ad_train_k4 \
    --image_path test_data/bottle/test/broken_large/ \
    --output_dir results/inference \
    --visualize \
    --save_summary

# Infer all test categories
python inference.py \
    --model_path models/mvtec_ad_train_k4 \
    --image_path test_data/bottle/test/ \
    --output_dir results/inference \
    --visualize \
    --save_summary
```

### New Parameters

| Parameter | Description |
|------|------|
| `--image_path` | Image path or directory path (supports png/bmp/jpg) |
| `--save_summary` | Save batch inference summary results to JSON file |

### Batch Inference Output

```
INFO: Found 20 images, starting batch inference...
INFO: [1/20] Processing: 000.png
...
INFO: [20/20] Processing: 019.png

============================================================
Batch Inference Summary
============================================================
Total images processed: 20
Anomalous images: 15
Normal images: 5
Anomaly rate: 75.00%
============================================================
INFO: ✓ Summary results saved: results/inference/inference_summary.json
```

### Output Results

```
INFO: ✓ Model loaded from models/mvtec_ad_bottle_k4
INFO:   - PCA components: 575
INFO:   - Image threshold: 3.3821823120117185
INFO:   - K-shot: 4
INFO: Processing: test_data/bottle/test/broken_large/005.png

==================================================
Detection Result
==================================================
Image: test_data/bottle/test/broken_large/005.png
Status: 🔴 Anomaly
Anomaly Score: 5.8023
Threshold: 3.3821823120117185
==================================================

✓ Anomaly map saved: results/inference/005_anomaly_map.npy
✓ Visualization saved: results/inference/005_result.png
```

### 📊 Visualization Description

When `--visualize` is enabled, a visualization result containing 3 subplots will be generated:

| Subplot | Content |
|------|------|
| Left | Original image |
| Middle | Anomaly heatmap (jet color map, red = high anomaly) |
| Right | Overlay + red rectangle boxes marking anomaly regions |

**Red Box Detection Logic**:
1. Binarize the anomaly heatmap (threshold 0.3)
2. Morphological operations (closing, opening) to remove noise
3. Find contours and filter small regions (area < 100)
4. Draw red rectangle boxes (line width 3)

---

## 💻 Python API Usage

```python
from inference import SubspaceADModel

# Load model
model = SubspaceADModel("models/mvtec_ad_bottle_k4")

# Inference
result = model.predict(
    "test_data/bottle/test/broken_large/005.png",
    return_visualization=True
)

# View results
print(f"Is Anomaly: {result['is_anomaly']}")
print(f"Anomaly Score: {result['anomaly_score']:.4f}")
print(f"Detection Threshold: {result['threshold']:.4f}")

# Get anomaly map
anomaly_map = result['anomaly_map']          # Original anomaly map (H, W)
anomaly_map_norm = result['anomaly_map_normalized']  # Normalized to 0-1

# Save visualization
if 'visualization' in result:
    result['visualization'].savefig("result.png", dpi=150, bbox_inches='tight')
```

### Return Value Structure

```python
{
    "is_anomaly": bool,              # Whether it's an anomaly
    "anomaly_score": float,          # Image-level anomaly score
    "anomaly_map": np.ndarray,       # Pixel-level anomaly map
    "anomaly_map_normalized": np.ndarray,  # Normalized anomaly map (0-1)
    "threshold": float,              # Detection threshold
    "visualization": plt.Figure      # Visualization chart (only when return_visualization=True)
}
```

---

## 📊 Model Information

View saved model information:

```bash
cat models/mvtec_ad_bottle_k4/model_info.json
```

示例输出：

```json
{
  "model_name": "mvtec_ad_bottle_k4",
  "model_path": "models/mvtec_ad_bottle_k4",
  "dino_model": "facebook/dinov2-with-registers-large",
  "k_shot": 4,
  "aug_count": 30,
  "pca_components": 575,
  "threshold_img": 3.3821823120117185,
  "threshold_px": null
}
```

---

## 🔄 Complete Workflow

```
1. Training Phase
   ┌─────────────────────────────────┐
   │ python save_model.py           │
   │ --k_shot 4                     │
   │ --aug_count 30                 │
   │ --img_score_agg mtop1p         │
   └─────────────────────────────────┘
              ↓
   Generate model files
   models/mvtec_ad_bottle_k4/
   ├── pca_params.pkl (~8MB)
   ├── config.json (includes threshold)
   └── model_info.json

2. Deployment Phase
   ┌─────────────────────────────────┐
   │ Copy model files to production  │
   │ - pca_params.pkl                │
   │ - config.json                   │
   │ - model_info.json               │
   └─────────────────────────────────┘
              ↓
   Production server loads model

3. Inference Phase
   ┌─────────────────────────────────┐
   │ python inference.py             │
   │ --model_path ...                │
   │ --image_path ...                │
   │ --visualize                     │
   └─────────────────────────────────┘
              ↓
   Output: Is anomaly + anomaly map + visualization (with red boxes)
```

---

## 🎯 Real Deployment Example

### Batch Detect Folder

```python
from pathlib import Path
from inference import SubspaceADModel
import matplotlib.pyplot as plt

model = SubspaceADModel("models/mvtec_ad_bottle_k4")
test_images = Path("test_data/bottle/test").rglob("*.png")

results = {
    "normal": [],
    "anomaly": []
}

for img_path in test_images:
    result = model.predict(str(img_path), return_visualization=True)

    if result["is_anomaly"]:
        print(f"⚠️  {img_path.name}: Anomaly (score: {result['anomaly_score']:.2f})")
        results["anomaly"].append({
            "path": str(img_path),
            "score": result["anomaly_score"]
        })
        # Save visualization
        output_path = f"results/anomaly/{img_path.stem}_result.png"
        result["visualization"].savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(result["visualization"])
    else:
        print(f"✅ {img_path.name}: Normal (score: {result['anomaly_score']:.2f})")
        results["normal"].append({
            "path": str(img_path),
            "score": result["anomaly_score"]
        })

print(f"\nStatistics: {len(results['normal'])} normal, {len(results['anomaly'])} anomaly")
```

### Web API Wrapper (Flask)

```python
from flask import Flask, request, jsonify, send_file
from inference import SubspaceADModel
import io
from PIL import Image
import tempfile
import os

app = Flask(__name__)
model = SubspaceADModel("models/mvtec_ad_bottle_k4")

@app.route("/predict", methods=["POST"])
def predict():
    """Detect single image and return JSON result"""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    img = Image.open(io.BytesIO(file.read()))

    # Save temporary file
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img.save(tmp.name)
        tmp_path = tmp.name

    try:
        # Inference
        result = model.predict(tmp_path, return_visualization=False)

        return jsonify({
            "is_anomaly": result["is_anomaly"],
            "score": float(result["anomaly_score"]),
            "threshold": float(result["threshold"]),
            "status": "ANOMALY" if result["is_anomaly"] else "NORMAL"
        })
    finally:
        os.unlink(tmp_path)

@app.route("/predict_viz", methods=["POST"])
def predict_with_visualization():
    """Detect image and return visualization result"""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    img = Image.open(io.BytesIO(file.read()))

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img.save(tmp.name)
        tmp_path = tmp.name

    try:
        result = model.predict(tmp_path, return_visualization=True)

        # Save visualization to memory
        buf = io.BytesIO()
        result["visualization"].savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close(result["visualization"])

        return send_file(buf, mimetype='image/png')
    finally:
        os.unlink(tmp_path)

@app.route("/health", methods=["GET"])
def health():
    """Health check"""
    return jsonify({"status": "healthy", "model": "SubspaceAD"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
```

Usage:

```bash
# Simple prediction
curl -X POST -F "file=@test.png" http://localhost:5000/predict

# Get visualization result
curl -X POST -F "file=@test.png" http://localhost:5000/predict_viz --output result.png
```

---

## 📌 Notes

### 1. DINOv2 Model Download
On first run, the DINOv2 model (~1.3 GB) will be automatically downloaded from HuggingFace. If network is restricted, you can set a mirror:

```python
# 在代码中添加
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
```

### 2. Threshold Calculation
- If using `--train_dir`, it will look for `val/` directory at the same level as the training directory as validation set
- If using dataset default path, it will look for the dataset's validation set directory
- If there is a validation set, the 95% percentile of normal samples will be automatically used as the threshold
- When there is no validation set, the threshold is `None` and needs to be manually set

### 3. Image Size
Images will be automatically resized to the training resolution (default 256×256) during inference. Anomaly maps will be resized back to original size.

### 4. CPU/GPU Support
- Model automatically detects and uses available GPU
- CPU inference is also available but slower

### 5. Red Box Parameter Adjustment
To adjust red box detection sensitivity, you can modify parameters in `inference.py`:

```python
# Line 186
binary_map = (anomaly_map > 0.3).astype(np.uint8) * 255  # Adjust threshold

# Line 203
if cv2.contourArea(contour) < 100:  # Adjust minimum area filter

# Line 216
rect = plt.Rectangle(..., linewidth=3)  # Adjust line width
```

---

## 🧪 Test Results

| Image Type | Anomaly Score | Threshold | Detection Result |
|---------|---------|------|---------|
| Normal image (good/005.png) | 1.81 | 3.38 | ✅ Normal |
| Broken (broken_large/005.png) | 5.80 | 3.38 | 🔴 Anomaly |
| Broken (broken_large/006.png) | 5.76 | 3.38 | 🔴 Anomaly |
| Contamination (contamination/005.png) | 7.14 | 3.38 | 🔴 Anomaly |

---

## 🚀 Quick Start

### Method 1: Use Dataset Default Path

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Save model (4-shot)
python save_model.py \
    --dataset_name mvtec_ad \
    --dataset_path test_data \
    --categories bottle \
    --k_shot 4 \
    --aug_count 30 \
    --pca_ev 0.99 \
    --score_method reconstruction \
    --img_score_agg mtop1p

# 3. Inference test (with visualization)
python inference.py \
    --model_path models/mvtec_ad_bottle_k4 \
    --image_path test_data/bottle/test/broken_large/005.png \
    --visualize

# Done! Check results/inference_test/ directory
```

### Method 2: Use Custom Training Directory

```bash
# 1. Prepare training image directory (containing normal samples)
mkdir train
# Copy normal sample images to train/

# (Optional) Create validation set directory for automatic threshold calculation
mkdir -p val/good val/defect
# Copy some normal samples to val/good/
# Copy some anomaly samples to val/defect/ (optional)

# 2. Save model
python save_model.py \
    --train_dir train \
    --k_shot 4 \
    --aug_count 30 \
    --pca_ev 0.99 \
    --score_method reconstruction \
    --img_score_agg mtop1p

# 3. Inference test
python inference.py \
    --model_path/mvtec_ad_train_k4 \
    --image_path test_image.png \
    --visualize
```

**Directory Structure Example**:
```
project/
├── train/                   # Training images (required, normal samples)
│   ├── 001.png
│   ├── 002.png
│   └── ...
├── val/                     # Validation set (optional)
│   ├── good/                # Normal samples (used for threshold calculation)
│   │   ├── 001.png
│   │   └── ...
│   └── defect/              # Anomaly samples (optional, for reference only)
│       └── ...
└── test_image.png           # Image to be tested
```

---

## 📚 More Information

- **Paper**: SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Analysis (CVPR 2026)
- **MVTec-AD**: https://www.mvtec.com/company/research/datasets/mvtec-ad
