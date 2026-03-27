usage: main.py [-h] --dataset_name {mvtec_ad,mvtec_ad2,visa} --dataset_path
               DATASET_PATH [--categories CATEGORIES [CATEGORIES ...]]
               [--model_ckpt MODEL_CKPT] [--image_res IMAGE_RES]
               [--patch_size PATCH_SIZE] [--patch_overlap PATCH_OVERLAP]
               [--batch_size BATCH_SIZE] [--k_shot K_SHOT]
               [--agg_method {concat,mean,group}] [--layers LAYERS]
               [--grouped_layers GROUPED_LAYERS] [--docrop] [--use_clahe]
               [--aug_count AUG_COUNT] [--aug_list AUG_LIST [AUG_LIST ...]]
               [--no_aug_categories NO_AUG_CATEGORIES [NO_AUG_CATEGORIES ...]]
               [--pca_dim PCA_DIM] [--pca_ev PCA_EV] [--whiten]
               [--use_kernel_pca]
               [--kernel_pca_kernel {rbf,linear,poly,sigmoid,cosine}]
               [--kernel_pca_gamma KERNEL_PCA_GAMMA]
               [--score_method {reconstruction,mahalanobis,cosine,euclidean}]
               [--drop_k DROP_K] [--img_score_agg {max,mean,p99,mtop5,mtop1p}]
               [--pro_integration_limit PRO_INTEGRATION_LIMIT]
               [--bg_mask_method {None,dino_saliency,pca_normality}]
               [--mask_threshold_method {percentile,otsu}]
               [--percentile_threshold PERCENTILE_THRESHOLD]
               [--dino_saliency_layer DINO_SALIENCY_LAYER]
               [--use_specular_filter] [--specular_tau SPECULAR_TAU]
               [--specular_size_threshold_factor SPECULAR_SIZE_THRESHOLD_FACTOR]
               [--outdir OUTDIR] [--vis_count VIS_COUNT]
               [--save_intro_overlays] [--no_log_file]
               [--debug_limit DEBUG_LIMIT] [--batched_zero_shot]

Unified Anomaly Detection Benchmark Framework

options:
  -h, --help            show this help message and exit

Dataset Arguments:
  --dataset_name {mvtec_ad,mvtec_ad2,visa}
                        Name of the dataset to use.
  --dataset_path DATASET_PATH
                        Root path to the dataset.
  --categories CATEGORIES [CATEGORIES ...]
                        Specify categories to run, e.g., 'bottle screw'. If
                        None, runs all.

Model & Feature Extraction Arguments:
  --model_ckpt MODEL_CKPT
                        HuggingFace model checkpoint for feature extraction.
  --image_res IMAGE_RES
                        Image resolution for the model.
  --patch_size PATCH_SIZE
                        Size of the square patches. If None, process in full
                        resolution.
  --patch_overlap PATCH_OVERLAP
                        Overlap ratio between patches.
  --batch_size BATCH_SIZE
                        Batch size for feature extraction.
  --k_shot K_SHOT       Number of 'good' training images to use (k-shot). If
                        None, all are used.
  --agg_method {concat,mean,group}
                        Feature aggregation method across layers.
  --layers LAYERS       Comma-separated layer indices for 'concat' or 'mean'
                        aggregation.
  --grouped_layers GROUPED_LAYERS
                        Layer groups for 'group' agg. Format: '-1,-2:-3,-4'.
  --docrop              Apply center cropping during preprocessing.
  --use_clahe           Apply CLAHE to the images.

Augmentation Arguments (for k-shot):
  --aug_count AUG_COUNT
                        Number of augmented samples to generate per k-shot
                        image. Only active if --k_shot is set.
  --aug_list AUG_LIST [AUG_LIST ...]
                        List of augmentations to apply. Choices: hflip, vflip,
                        rotate, color_jitter, affine.
  --no_aug_categories NO_AUG_CATEGORIES [NO_AUG_CATEGORIES ...]
                        List of categories for which augmentations should be
                        disabled.

Anomaly Detection (PCA) Arguments:
  --pca_dim PCA_DIM     Number of principal components to keep. Overrides
                        --pca_ev.
  --pca_ev PCA_EV       Explained variance to retain for PCA. Used if
                        --pca_dim is None.
  --whiten              Apply whitening in PCA.
  --use_kernel_pca      Use Kernel PCA instead of standard PCA.
  --kernel_pca_kernel {rbf,linear,poly,sigmoid,cosine}
                        Kernel to use for Kernel PCA.
  --kernel_pca_gamma KERNEL_PCA_GAMMA
                        Gamma for rbf, poly and sigmoid kernels. If None, it's
                        set to 1/n_features.

Scoring & Evaluation Arguments:
  --score_method {reconstruction,mahalanobis,cosine,euclidean}
                        Anomaly scoring method.
  --drop_k DROP_K       Number of initial principal components to drop during
                        reconstruction scoring.
  --img_score_agg {max,mean,p99,mtop5,mtop1p}
                        Aggregation for image-level scores from pixel maps.
  --pro_integration_limit PRO_INTEGRATION_LIMIT
                        Integration limit for AU-PRO calculation.

Background Removal (Saliency) Arguments:
  --bg_mask_method {None,dino_saliency,pca_normality}
                        Method to use for background masking.
  --mask_threshold_method {percentile,otsu}
                        How to binarize the saliency/normality map.
  --percentile_threshold PERCENTILE_THRESHOLD
                        Percentile threshold (0.0-1.0) for 'percentile'
                        method.
  --dino_saliency_layer DINO_SALIENCY_LAYER
                        Which transformer layer's attention to use for
                        'dino_saliency' mask (0-indexed).

Specular Reflection Filter Arguments:
  --use_specular_filter
                        Enable the specular reflection filter as a post-
                        processing step.
  --specular_tau SPECULAR_TAU
                        Binarization threshold for the specular mask.
  --specular_size_threshold_factor SPECULAR_SIZE_THRESHOLD_FACTOR
                        Size threshold factor for filtering specular
                        anomalies.

Logistics:
  --outdir OUTDIR       Directory to save results, logs, and visualizations.
  --vis_count VIS_COUNT
                        Number of anomalous examples to visualize per
                        category.
  --save_intro_overlays
                        Save clean overlay images for the introductory figure.
  --no_log_file         Do not save a log file to the output directory.
  --debug_limit DEBUG_LIMIT
                        Run in debug mode on a subset of N images.
  --batched_zero_shot   Run in batched zero-shot mode, fitting PCA on the test
                        set.