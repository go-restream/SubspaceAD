# Save model for DINOv3-ViTL16-Large
python save_model.py \
    --dataset_name phone_screen \
    --train_dir datasets/phone_screen \
    --model_ckpt DINO/dinov3-vitl16-pretrain-lvd1689m \
    --image_res 1024 \
    --k_shot 10 \
    --layers="-7,-8,-9,-10" \
    --aug_count 10 \
    --aug_list rotate hflip vflip affine \
    --pca_ev 0.99 \
    --score_method reconstruction \
    --img_score_agg mtop1p


# Save model for DINOv3-ViTL16-Base
python save_model.py \
    --dataset_name phone_screen \
    --train_dir datasets/phone_screen \
    --model_ckpt DINO/dinov3-vitb16-pretrain-lvd1689m \
    --image_res 768 \
    --k_shot 10 \
    --layers="-4,-5" \
    --aug_count 10 \
    --aug_list rotate hflip vflip affine \
    --pca_ev 0.99 \
    --score_method reconstruction \
    --img_score_agg mtop1p


# inference model
python inference.py \
    --model_path models/phone_screen_train_k10 \
    --image_path datasets/phone_screen/val/defect_croped \
    --output_dir results/inference \
    --visualize \
    --save_summary