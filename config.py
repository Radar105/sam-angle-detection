"""
Configuration module for SAM Angle Measurement System
"""
import os
import torch
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# SAM Model Configuration
SAM_MODEL_TYPE = "vit_h"  # Options: vit_h, vit_l, vit_b
SAM_CHECKPOINT_PATH = MODELS_DIR / "sam_vit_h_4b8939.pth"

# Device Configuration
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
USE_CUDA = torch.cuda.is_available()

# Image Processing Parameters
DEFAULT_PARAMS = {
    "morph_kernel_size": 5,      # Morphological closing kernel size
    "canny_low_threshold": 50,   # Canny edge detection low threshold
    "canny_high_threshold": 150, # Canny edge detection high threshold
    "bottom_margin": 30,         # Pixels from bottom to exclude
    "percentile": 80,            # Top percentile of points to keep
}

# Angle Calculation Parameters
FAILSAFE_THRESHOLD = 5.0  # Degrees of asymmetry before failsafe triggers
MIN_ANGLE = 0.0
MAX_ANGLE = 180.0

# GUI Configuration (optional)
GUI_CONFIG = {
    "window_title": "SAM Angle Measurement - Jetson Edition",
    "min_window_width": 1000,
    "min_window_height": 700,
    "dark_bg": "#2c2c2c",
    "dark_gradient_top": "#222222",
    "dark_gradient_bottom": "#111111",
}

# API Configuration (for headless mode)
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "debug": False,
}

# Logging
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

def validate_config():
    """Validate configuration and check for required files"""
    if not SAM_CHECKPOINT_PATH.exists():
        print(f"WARNING: SAM checkpoint not found at {SAM_CHECKPOINT_PATH}")
        print(f"Download from: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth")
        return False

    print(f"Device: {DEVICE}")
    print(f"CUDA Available: {USE_CUDA}")
    print(f"SAM Model: {SAM_MODEL_TYPE}")
    return True

if __name__ == "__main__":
    validate_config()
