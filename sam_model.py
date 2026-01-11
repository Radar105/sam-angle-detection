"""
SAM Model Wrapper for Angle Measurement System
Handles model loading, initialization, and inference
"""
import numpy as np
import torch
from typing import Tuple, Optional
import logging

try:
    from segment_anything import sam_model_registry, SamPredictor
except ImportError:
    raise ImportError("segment_anything not installed. Run: pip install git+https://github.com/facebookresearch/segment-anything.git")

from config import SAM_MODEL_TYPE, SAM_CHECKPOINT_PATH, DEVICE

logger = logging.getLogger(__name__)


class SAMAngleModel:
    """Wrapper for Segment Anything Model optimized for angle measurement"""

    def __init__(self, model_type: str = SAM_MODEL_TYPE,
                 checkpoint_path: str = str(SAM_CHECKPOINT_PATH),
                 device: str = DEVICE):
        """
        Initialize SAM model for angle measurement

        Args:
            model_type: SAM model variant (vit_h, vit_l, vit_b)
            checkpoint_path: Path to model checkpoint
            device: Device to run on (cuda:0 or cpu)
        """
        self.model_type = model_type
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.sam = None
        self.predictor = None

        logger.info(f"Initializing SAM model: {model_type} on {device}")
        self._load_model()

    def _load_model(self):
        """Load SAM model and create predictor"""
        try:
            self.sam = sam_model_registry[self.model_type](checkpoint=self.checkpoint_path)
            self.sam.to(device=self.device)
            self.predictor = SamPredictor(self.sam)
            logger.info("SAM model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load SAM model: {e}")
            raise

    def set_image(self, image: np.ndarray):
        """
        Set image for segmentation

        Args:
            image: RGB numpy array of shape (H, W, 3)
        """
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Image must be RGB with shape (H, W, 3), got {image.shape}")

        self.predictor.set_image(image)
        logger.debug(f"Image set: {image.shape}")

    def predict_mask(self,
                     point_coords: np.ndarray,
                     point_labels: Optional[np.ndarray] = None,
                     multimask_output: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict segmentation mask from point prompt

        Args:
            point_coords: Point coordinates as (N, 2) array [[x, y], ...]
            point_labels: Point labels (1=foreground, 0=background), defaults to all foreground
            multimask_output: Whether to return multiple masks

        Returns:
            masks: (N, H, W) boolean array of masks
            scores: (N,) array of mask quality scores
            logits: (N, H, W) array of mask logits
        """
        if point_labels is None:
            point_labels = np.ones(point_coords.shape[0], dtype=np.int32)

        masks, scores, logits = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=multimask_output
        )

        logger.debug(f"Generated {len(masks)} masks with scores: {scores}")
        return masks, scores, logits

    def get_best_mask(self,
                      point_coords: np.ndarray,
                      point_labels: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Get the best mask from a point prompt

        Args:
            point_coords: Point coordinates as (N, 2) array
            point_labels: Point labels (optional)

        Returns:
            Best mask as (H, W) boolean array
        """
        masks, scores, _ = self.predict_mask(point_coords, point_labels)

        # Return mask with highest score
        best_idx = np.argmax(scores)
        return masks[best_idx]

    @property
    def is_cuda(self) -> bool:
        """Check if model is on CUDA"""
        return self.device.startswith('cuda')

    def __repr__(self):
        return f"SAMAngleModel(type={self.model_type}, device={self.device})"


if __name__ == "__main__":
    # Test model loading
    logging.basicConfig(level=logging.INFO)
    model = SAMAngleModel()
    print(model)
    print(f"CUDA: {model.is_cuda}")
