import argparse
import logging
import sys
import gc
import os
import cv2
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Tuple, Any, Dict

# --- LaserAttention imports ---
try:
    from laserattention.pipelines.laserattention import LaserAttention
    from laserattention.pipelines.words2contact import Words2ContactPipeline
    from laserattention.pipelines.robopoint_pipeline import RoboPointPipeline
    from laserattention.core.interfaces import CoordinateFormat, ModelPrediction, KeypointSample
    from laserattention.metrics.error_metrics import EuclideanDistanceMetric
    from laserattention.utils.point_cloud import get_nearest_pixel_from_point
except ImportError:
    # Fallback for dev mode
    sys.path.append(os.getcwd())
    from laserattention.pipelines.laserattention import LaserAttention
    from laserattention.pipelines.words2contact import Words2ContactPipeline
    from laserattention.pipelines.robopoint_pipeline import RoboPointPipeline
    from laserattention.core.interfaces import CoordinateFormat, ModelPrediction, KeypointSample
    from laserattention.metrics.error_metrics import EuclideanDistanceMetric
    from laserattention.utils.point_cloud import get_nearest_pixel_from_point

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("LaserAttention")


def load_data(img_path: str, pcd_path: str, mask_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    """
    Loads image, point cloud, and corresponding mask.
    If mask_path is None, looks for mask_<id>.png next to the image
    (CONTACT60 instead lists the mask of each instruction in index.csv).
    Returns: (img, pc_np, mask_img, sample_id)
    """
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    # Load Image
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    # Extract ID from filename (assuming assets/image_0000.png -> 0000)
    filename = os.path.basename(img_path)
    sample_id = filename.split("_")[-1].split(".")[0] # '0000'

    # Load Mask: explicit path, or the convention mask_0000.png next to the image
    if mask_path is None:
        mask_path = os.path.join(os.path.dirname(img_path), f"mask_{sample_id}.png")

    mask_img = None
    if os.path.exists(mask_path):
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        logger.info(f"Loaded GT Mask: {mask_path}")
    else:
        logger.warning(f"GT Mask not found at {mask_path}. Evaluation will be skipped.")

    # Load PCD
    if os.path.exists(pcd_path):
        pcd = o3d.io.read_point_cloud(pcd_path)
        points = np.asarray(pcd.points)
        try:
            pc_np = points.reshape((H, W, 3))
        except ValueError:
            logger.warning(f"Point cloud shape {points.shape} mismatch. Creating dummy PC.")
            pc_np = np.zeros((H, W, 3))
    else:
        logger.warning(f"PCD not found at {pcd_path}. Using dummy zeros.")
        pc_np = np.zeros((H, W, 3))

    return img, pc_np, mask_img, sample_id


def visualize_prediction(img: np.ndarray, prediction: ModelPrediction, pc_np: np.ndarray, mask: Optional[np.ndarray], metric_result: Dict, pipeline_name: str):
    """
    Plots the image, prediction, and optional GT mask/error info.
    """
    if prediction.pred_keypoints.ndim == 2:
        coords = prediction.pred_keypoints[0]
    else:
        coords = prediction.pred_keypoints.copy()
    fmt = prediction.coord_format

    # 1. Determine Pixel Coordinates
    px, py = 0, 0

    if fmt == CoordinateFormat.XYZ_POS:
        # 3D -> 2D Projection
        px, py, dist = get_nearest_pixel_from_point(coords, pc_np)
        label_text = f"3D Pred: ({coords[0]:.2f}, {coords[1]:.2f}, {coords[2]:.2f})"
    elif fmt == CoordinateFormat.YX_PIXEL:
        py, px = int(coords[0]), int(coords[1])
        label_text = f"2D Pred: ({px}, {py})"
    else:
        px, py = int(coords[0]), int(coords[1])
        label_text = f"2D Pred: ({px}, {py})"

    # 2. Plotting
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(img)

    # Overlay Mask (if exists)
    if mask is not None:
        # Create semi-transparent overlay
        # Mask where value > 0 (or 128)
        binary_mask = mask > 0
        masked_region = np.zeros_like(img)
        masked_region[binary_mask] = [0, 255, 0] # Green for GT
        ax.imshow(masked_region, alpha=0.3)

    # Draw Prediction Point
    ax.plot(px, py, 'o', markersize=12, markeredgecolor='white', markerfacecolor='red', markeredgewidth=2, label='Pred')
    ax.plot(px, py, 'x', markersize=8, markeredgecolor='white', markeredgewidth=2)

    # Title with Error Info
    title = f"Pipeline: {pipeline_name.upper()}\n{label_text}"
    if metric_result:
        err = metric_result.get('min_error', 0.0) # Closest distance to mask
        success = metric_result.get('success_rate', 0) == 1.0
        status = "SUCCESS" if success else "FAIL"
        title += f"\nError: {err:.4f}m | Status: {status}"

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    output_path = f"result_{pipeline_name}_{prediction.sample_id}.png"
    plt.savefig(output_path)
    logger.info(f"Visualization saved to {output_path}")

    # if "ipykernel" in sys.modules:
    #     plt.show()
    plt.close(fig)


def run_pipeline(args):
    logger.info(f"--- Starting Inference: {args.pipeline.upper()} ---")

    # Load Data with Mask
    img, pc_np, mask_img, sample_id = load_data(args.image_path, args.pcd_path, args.mask_path)

    pipeline_instance = None
    prediction = None

    try:
        # 1. INIT PIPELINE
        if args.pipeline == "laserattention":
            logger.info(f"Initializing LaserAttention with {args.vlm_id}...")
            pipeline_instance = LaserAttention(
                vlm_id=args.vlm_id,
                segmenter_id=args.segmenter_id,
                is_project=args.project,
                is_parser=args.parser,
                debug=args.debug,
                device=args.device,
                cache_dir=args.cache_dir
            )
            prediction = pipeline_instance.predict_callback(
                prompt=args.prompt,
                img_cv=img,
                point_cloud_np=pc_np,
                low_vram=args.low_vram
            )

        elif args.pipeline == "words2contact":
            logger.info(f"Initializing Words2Contact...")
            pipeline_instance = Words2ContactPipeline(
                vlm_id=args.vlm_id,
                yello_vlm=args.yello_id,
                segmenter_id=args.segmenter_id,
                device=args.device,
                cache_dir=args.cache_dir
            )
            prediction = pipeline_instance.predict(
                prompt=args.prompt,
                img_cv=img
            )

        elif args.pipeline == "robopoint":
            logger.info(f"Initializing RoboPoint with {args.vlm_id}...")
            pipeline_instance = RoboPointPipeline(
                model_path=args.vlm_id,
                device=args.device,
                debug=args.debug,
                cache_dir=args.cache_dir
            )
            prediction = pipeline_instance.predict(
                prompt=args.prompt,
                img_cv=img,
                is_random_sampling=False
            )
        else:
            raise ValueError(f"Unknown pipeline: {args.pipeline}")

        # 2. EVALUATE & VISUALIZE
        metric_result = {}

        if prediction:
            print("\n" + "="*50)
            print(f"RESULTS: {args.pipeline.upper()}")
            print("="*50)

            # --- Calculate Metrics if Mask Exists ---
            if mask_img is not None:
                gt_sample = KeypointSample(
                    image_id=sample_id,
                    image=img,
                    gt_mask=mask_img, # Critical for 2D/3D eval
                    point_cloud=pc_np, # Critical for 3D eval
                    text_prompt=args.prompt
                )

                # Metric calculates Euclidean distance (handling 3D lookup internally)
                metric = EuclideanDistanceMetric(success_threshold=0.05) # 5cm threshold
                metric.update(prediction, gt_sample)
                metric_result = metric.compute()

                print(f"Distance Error: {metric_result.get('min_error', -1):.4f} m")
                print(f"Success Status: {'PASS' if metric_result.get('success_rate')==1.0 else 'FAIL'}")
            else:
                logger.info("No GT Mask found. Skipping metric calculation.")

            # --- Visualize ---
            visualize_prediction(img, prediction, pc_np, mask_img, metric_result,
                                 getattr(args, "run_name", args.pipeline))

            # Print Prediction Info
            if prediction.pred_keypoints.ndim == 2:
                coords = prediction.pred_keypoints[0]
            else:
                coords = prediction.pred_keypoints.copy()

            fmt = prediction.coord_format
            if fmt == CoordinateFormat.XYZ_POS :
                print(f"Target Coords : X={coords[0]:.2f}, Y={coords[1]:.2f}, Z={coords[2]:.2f}")
            elif fmt == CoordinateFormat.YX_PIXEL:
                print(f"Target Coords : X={coords[1]:.2f}, Y={coords[0]:.2f} (Pixel)")
            else:
                print(f"Target Coords : X={coords[0]:.2f}, Y={coords[1]:.2f} (Pixel)")

            print("="*50 + "\n")
        else:
            logger.error("Pipeline returned None.")

    except Exception as e:
        logger.error(f"Inference failed: {e}")
        import traceback
        traceback.print_exc()

    finally:
        if hasattr(pipeline_instance, "unload_models"):
            try:
                pipeline_instance.unload_models(["all"])
            except:
                pass
        del pipeline_instance
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

def run_ablation(args):
    """Run LaserAttention on one sample with every on/off combination of
    geometric projection and arithmetic parsing (the ablation of the paper)."""
    if args.pipeline != "laserattention":
        raise SystemExit("--run_ablation only applies to --pipeline laserattention")
    for project in (True, False):
        for use_parser in (True, False):
            run_args = argparse.Namespace(**vars(args))
            run_args.project, run_args.parser = project, use_parser
            run_args.run_name = (f"laserattention_proj-{'on' if project else 'off'}"
                                 f"_parser-{'on' if use_parser else 'off'}")
            run_pipeline(run_args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LaserAttention runner")

    # Select Pipeline
    parser.add_argument("--pipeline", type=str, default="laserattention",
                        choices=["laserattention", "words2contact", "robopoint"],
                        help="Pipeline to run (default: laserattention)")

    # Model Configs
    parser.add_argument("--vlm_id", type=str, default="google/gemma-3-4b-it",
                        help="VLM: Hugging Face ID, or an API model name without '/' (default: google/gemma-3-4b-it)")
    parser.add_argument("--segmenter_id", type=str, default="GroundedSAM",
                        help="Segmentation backend (default: GroundedSAM)")
    parser.add_argument("--yello_id", type=str, default="GroundingDINO",
                        help="[Words2Contact] Detection backend (default: GroundingDINO)")

    # Input
    parser.add_argument("--prompt", type=str, default="Place your hand 10 cm below the book.",
                        help="Natural-language instruction")
    parser.add_argument("--image_path", type=str, default="assets/image_0000.png",
                        help="RGB image (default: assets/image_0000.png)")
    parser.add_argument("--pcd_path", type=str, default="assets/pcd_0000.ply",
                        help="Depth-aligned point cloud, .ply (default: assets/pcd_0000.ply)")
    parser.add_argument("--mask_path", type=str, default=None,
                        help="Ground-truth mask (default: mask_<id>.png next to the image)")

    # System Configs
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda)")
    parser.add_argument("--cache_dir", type=str, default="./weights/RoboPoint",
                        help="Where downloaded model weights are stored (default: ./weights/RoboPoint)")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=True,
                        help="Save intermediate outputs (--no-debug to disable)")
    parser.add_argument("--low_vram", action="store_true", help="Aggressively unload models")

    # LaserAttention Specific
    parser.add_argument("--project", action=argparse.BooleanOptionalAction, default=True,
                        help="[LaserAttention] Geometric projection onto the contact surface (--no-project to ablate)")
    parser.add_argument("--parser", action=argparse.BooleanOptionalAction, default=True,
                        help="[LaserAttention] Arithmetic parsing of the LLM output (--no-parser to ablate)")
    parser.add_argument("--run_ablation", action="store_true",
                        help="[LaserAttention] Run all four projection/parser combinations")

    args = parser.parse_args()

    if args.run_ablation:
        run_ablation(args)
    else:
        run_pipeline(args)