import gc
import json
import logging
import datetime
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple

import cv2
import numpy as np

# --- LaserAttention imports ---
from laserattention.models.vlm_backend import VLMBackend
from laserattention.core.interfaces import ModelPrediction, CoordinateFormat
from laserattention.models.saygment import Saygment
from laserattention.prompts.loader import PromptRegistry, TaskType, ConversationBuilder, PROMPTS_DIR
from laserattention.utils.parsing import extract_first_json, get_pos_from_llm_response
from laserattention.utils.geom import (
    RealPoint,
    get_dims_and_pos,
    plane_fitting,
    project_point_to_plane
)
from laserattention.utils.point_cloud import (
    store_seg_point_cloud,
    load_pc_as_array
)

logger = logging.getLogger(__name__)

class LaserAttention:
    def __init__(
        self,
        vlm_id: str = "gemini-2.5-flash",
        segmenter_id: str = "GroundedSAM",
        is_project: bool = True,
        is_parser: bool = True,
        debug: bool = True,
        device: str = "cuda",
        cache_dir: str = "./models_cache"
    ) -> None:
        """
        Initialize LaserAttention (full pipeline).

        Args:
            vlm_id: Model ID for the VQA Agent (Scene understanding).
            segmenter_id: 'GroundedSAM', in our pape we used GroundedSAM for segmentation.
            is_project: Whether to project points onto surfaces. (for abblation, default: True)
            is_parser: Whether to use LLM parsing for geometry reasoning. (for abblation, default: True)
            debug: Whether to save debug outputs.
            device: Device to run models on. (needed for local models)
            cache_dir: Directory to cache model weights.
        """
        self.debug = debug
        self.is_project = is_project
        self.is_parser = is_parser
        self.device = device

        # Store IDs for lazy loading
        self.vlm_id = vlm_id
        self.segmenter_id = segmenter_id

        # Models
        self.vlm: Optional[VLMBackend] = None
        self.segmenter: Optional[Saygment] = None

        # State
        self.previous_point: Optional[RealPoint] = None
        self.previous_surface: Optional[str] = None
        self.current_surface: Optional[str] = None
        self.interaction_cnt: int = 0
        self.history: List[Dict] = [] # Chat history for context
        self.cache_dir = cache_dir

        # Debug Setup
        self.debug_path: Optional[Path] = None
        # if self.debug:
        self._setup_debug_path()

        self.prompt_registry = PromptRegistry(prompts_path=PROMPTS_DIR / "prompts_laserattention.json")
        self.conv_builder = ConversationBuilder(registry=self.prompt_registry)


        self.load_models()
    def _setup_debug_path(self) -> None:
        base = Path("debug_runs")
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")
        self.session_path = base / timestamp
        self.session_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Debug session: {self.session_path}")

    def _get_step_path(self) -> Path:
        path = self.session_path / str(self.interaction_cnt)
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ----------------------------------------------------------------------
    # Model Management (Lazy Loading to save VRAM)
    # ----------------------------------------------------------------------
    def load_models(self, components: List[str] = ["all"]) -> None:
        """
        Args: components: list containing 'vqa', 'sam', 'llm', or 'all'
        """
        if "all" in components or "vqa" in components:
            if not self.vlm:
                logger.info(f"Loading VQA: {self.vlm_id}")
                self.vlm = VLMBackend(model_id=self.vlm_id, device=self.device, cache_dir=self.cache_dir)

        if "all" in components or "sam" in components:
            if not self.segmenter:
                logger.info(f"Loading Segmenter: {self.segmenter_id}")
                self.segmenter = Saygment(vlm=self.segmenter_id, device=self.device, debug=self.debug, cache_dir=self.cache_dir)

    def unload_models(self, components: List[str]) -> None:
        """Manual memory management for low-VRAM environments."""
        if "vqa" in components and self.vlm:
            del self.vlm
            self.vlm = None
        if "sam" in components and self.segmenter:
            del self.segmenter
            self.segmenter = None

        import torch
        torch.cuda.empty_cache()

    # ----------------------------------------------------------------------
    # Core Logic
    # ----------------------------------------------------------------------
    def predict_callback(self, prompt: str, img_cv: np.ndarray, point_cloud_np: np.ndarray, low_vram: bool = False) -> Optional[ModelPrediction]:
        """
        Pipeline: VQA (Analyze) -> SAM (Segment) -> LLM (Calculate) -> Geom (Project)
        """
        self.interaction_cnt += 1
        current_debug_path = self._get_step_path()

        if self.debug:
            cv2.imwrite(str(current_debug_path / "input.jpg"), cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR))

        # 1. Human-Intent Extraction (VQA)
        self.load_models(["vqa"])

        self.conv_builder.task_type = TaskType.INFORMATION_RETRIEVAL
        ir_prompts = self.conv_builder.build(user_text=prompt, include_examples=True, history=None)
        response_text = self.vlm.generate(ir_prompts, img_np=img_cv)
        ir_data = extract_first_json(response_text)
        # let's parse the response

        if low_vram: self.unload_models(["vqa"])

        # 2. Segmentation (Saygment)
        objects_to_find = ir_data.get("objects_specified", [])
        obj_dims_str = ""

        if objects_to_find:
            self.load_models(["sam"])

            # Saygment returns list of masks. We need 3D segmentation.
            # We assume Saygment here is wrapping the detection + segmentation logic.
            # Note: Saygment returns masks. We need to map these masks to the Point Cloud.

            masks = self.segmenter.predict(img_cv, objects_to_find)
            # Ensure output is list
            if not isinstance(masks, list): masks = [masks]

            descriptions = []
            for i, mask in enumerate(masks):
                obj_name = objects_to_find[min(i, len(objects_to_find)-1)]

                # Apply mask to Point Cloud
                # Mask is (H, W), PC is (H, W, 3)
                if mask.shape != point_cloud_np.shape[:2]:
                    # Resize mask if needed (Saygment usually returns correct size)
                    pass

                # Extract 3D points where mask == 1
                valid_indices = mask > 0
                if not np.any(valid_indices):
                    continue

                obj_pc = point_cloud_np[valid_indices]

                # Get Geometric Properties
                dims, pos = get_dims_and_pos(obj_pc)
                descriptions.append(self._format_obj_desc(obj_name, dims, pos))

                # Save 3D debug
                if self.debug:
                    store_seg_point_cloud(obj_pc, f"obj_{i}_{obj_name}", str(current_debug_path))

            obj_dims_str = " ".join(descriptions)
            if low_vram: self.unload_models(["sam"])

        # 3. Reasoning (LLM): Note that we reuse VQA backend for LLM calls, we use the term llm here
        # to refer to prompting a vlm for text-only response.
        if low_vram: self.load_models(["vqa"])


        # Construct Context
        context_str = f"Scene Objects: {obj_dims_str}. User Request: {prompt}."
        if self.previous_point:
            context_str += f" Previous target was at ({self.previous_point.x:.2f}, {self.previous_point.y:.2f}, {self.previous_point.z:.2f})."

        self.conv_builder.task_type = TaskType.KEYPOINT_PREDICTION if self.is_parser else TaskType.KEYPOINT_PREDICTION_NO_PARSING

        llm_messages = self.conv_builder.build(
            user_text=context_str,
            include_examples=True,
            history=None
        )

        llm_resp_text = self.vlm.generate(llm_messages, img_np=img_cv)
        llm_resp = extract_first_json(llm_resp_text)

        pos_dict = get_pos_from_llm_response(llm_resp)
        x, y, z = pos_dict.get("x", 0.0), pos_dict.get("y", 0.0), pos_dict.get("z", 0.0)



        # 4. Geometric Projection (Snap to Surface)
        final_point = RealPoint(x, y, z)

        if self.is_project:
            surface_name = ir_data.get("contact_surface", None)
            if surface_name and self.segmenter:
                projected_pt = self._project_to_surface(
                    target_point=final_point,
                    surface_name=surface_name,
                    img_cv=img_cv,
                    point_cloud_np=point_cloud_np,
                    debug_path=current_debug_path
                )
                self.current_surface = surface_name
                if projected_pt:
                    final_point = projected_pt

        self.previous_point = final_point

        # replace this with your IK reachability check (robot-specific), this should be a syncronous call
        is_reachable = True

        # 5. HRI response (what the robot should say) (intent expression)
        # combine the chain of thought of all the previous responses
        thought_process = f"Your thought process so far was: {ir_data.get('chain_of_thought')} {llm_resp.get('chain_of_thought')}"
        summary_prompt = f"Task : {ir_data.get('task_type')}, Surface: {self.current_surface}, End Effector: {ir_data.get('end_effector')}, Reachability: {is_reachable}"

        hri_user_text = f"{thought_process} User said:{[prompt]}  Metadata: {summary_prompt}."
        self.conv_builder.task_type = TaskType.HRI
        hri_messages = self.conv_builder.build(
            user_text=hri_user_text,
            include_examples=True,
            history=None
        )

        hri_response_text = self.vlm.generate(hri_messages)

        if low_vram: self.unload_models(["vqa"])

        # 6. Prepare ModelPrediction
        prediction = ModelPrediction(
            sample_id=f"interaction_{self.interaction_cnt}",
            pred_keypoints=np.array([[final_point.x, final_point.y, final_point.z]]),
            coord_format=CoordinateFormat.XYZ_POS,
            raw_text_output=llm_resp_text,
            response_to_human=hri_response_text
        )

        return prediction

    # ----------------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------------
    def _project_to_surface(self,
                            target_point: RealPoint,
                            surface_name: str,
                            img_cv: np.ndarray,
                            point_cloud_np: np.ndarray,
                            debug_path: Path) -> Optional[RealPoint]:
        """
        1. Segments the surface (2D).
        2. Extracts 3D points.
        3. Fits a plane (RANSAC).
        4. Projects the target point onto that plane.
        """
        self.load_models(["sam"])

        # A. Get 2D Mask
        masks = self.segmenter.predict(img_cv, [surface_name])
        if not masks:
            logger.warning(f"Could not segment surface: {surface_name}")
            return None

        # Take the first/best mask
        surface_mask = masks[0]

        # B. Extract 3D Point Cloud Segment
        # surface_mask is (H, W), point_cloud_np is (H, W, 3)
        if surface_mask.shape != point_cloud_np.shape[:2]:
            logger.warning("Mask shape mismatch, skipping projection.")
            return None

        # valid_indices is a boolean mask
        valid_indices = surface_mask > 0
        surface_3d_seg = point_cloud_np[valid_indices] # Shape (N, 3)

        if surface_3d_seg.shape[0] < 10:
            logger.warning("Not enough points on surface to fit plane.")
            return None

        # C. Plane Fitting (RANSAC)
        try:
            # plane_points is for visualization, best_eq is [A, B, C, D]
            plane_vis_points, best_eq = plane_fitting(surface_3d_seg)

            # Debug Visualization
            if self.debug and debug_path:
                store_seg_point_cloud(
                    plane_vis_points,
                    f"plane_{surface_name}",
                    str(debug_path),
                    color=[0.78, 0.96, 0.93] # Light blue
                )
        except Exception as e:
            logger.error(f"Plane fitting failed: {e}")
            return None

        # D. Project Point
        projected_pt = project_point_to_plane(target_point, best_eq)

        return projected_pt

    def _format_obj_desc(self, name: str, dims: np.ndarray, pos: np.ndarray) -> str:
        return (f"{name}: Center({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}), "
                f"Bounds(X:{dims[0]}~{dims[1]}, Y:{dims[2]}~{dims[3]}, Z:{dims[4]}~{dims[5]}).")

    def clear_history(self):
        self.history = []
        self.previous_point = None


def cleanup():
    """Forces garbage collection to avoid OOM on GPU."""
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Standalone Test
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    for vlm_id in ["google/gemma-3-4b-it"]:
        for is_parser in [True, False]:
            for is_project in [True, False]:
                print(f"Testing LaserAttention with is_parser={is_parser}, is_project={is_project}")

                pipeline = LaserAttention(vlm_id=vlm_id, segmenter_id="GroundedSAM", cache_dir="./weights/VQAs", is_parser=is_parser, is_project=is_project)

                img = cv2.imread("assets/image_0000.png")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                H, W = img.shape[:2]
                pc_np = load_pc_as_array("assets/pcd_0000.ply", H, W)


                print(pipeline.predict_callback("Place your hand 10 cm below the book.", img, pc_np, low_vram=False))
                pipeline.unload_models(["all"])
                del pipeline
                cleanup()
