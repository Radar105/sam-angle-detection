#!/usr/bin/env python3
"""
Main entry point for SAM Angle Measurement System
Demonstrates modular usage
"""
import logging
import numpy as np
from pathlib import Path
from PIL import Image

from config import validate_config, LOG_LEVEL, LOG_FORMAT
from sam_model import SAMAngleModel
from image_processor import ImageProcessor
from angle_calculator import AngleCalculator


def setup_logging():
    """Configure logging"""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=LOG_FORMAT
    )


def measure_angle_from_image(image_path: str, prompt_point: tuple) -> dict:
    """
    Complete angle measurement pipeline

    Args:
        image_path: Path to image file
        prompt_point: (x, y) coordinate for SAM prompt

    Returns:
        Dictionary with measurement results
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Processing image: {image_path}")

    # Load image
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    logger.info(f"Image loaded: {image_np.shape}")

    # Initialize components
    sam_model = SAMAngleModel()
    processor = ImageProcessor()
    calculator = AngleCalculator()

    # Step 1: SAM Segmentation
    logger.info(f"Running SAM at point {prompt_point}")
    sam_model.set_image(image_np)

    point_coords = np.array([prompt_point], dtype=np.float32)
    mask = sam_model.get_best_mask(point_coords)
    logger.info(f"Mask generated: {mask.shape}, coverage: {mask.sum() / mask.size * 100:.1f}%")

    # Step 2: Image Processing
    logger.info("Processing mask and extracting edges")
    processed_data = processor.process_full_pipeline(mask, prompt_x=prompt_point[0])

    left_points = processed_data['left_points']
    right_points = processed_data['right_points']
    logger.info(f"Points extracted: left={len(left_points)}, right={len(right_points)}")

    # Step 3: Angle Calculation
    logger.info("Calculating angle")
    angle_result = calculator.calculate_angle_from_points(left_points, right_points)

    # Combine results
    result = {
        'image_path': image_path,
        'image_size': image_np.shape[:2],
        'prompt_point': prompt_point,
        'mask_coverage': float(mask.sum() / mask.size),
        **angle_result,
    }

    logger.info(f"Measurement complete: {angle_result['angle']:.2f}° "
                f"(failsafe: {'ON' if angle_result['failsafe_triggered'] else 'OFF'})")

    return result


def print_results(result: dict):
    """Pretty print measurement results"""
    print("\n" + "=" * 60)
    print("SAM ANGLE MEASUREMENT RESULTS")
    print("=" * 60)
    print(f"Image: {result['image_path']}")
    print(f"Size: {result['image_size']}")
    print(f"Prompt: {result['prompt_point']}")
    print(f"Mask Coverage: {result['mask_coverage']*100:.1f}%")
    print("-" * 60)

    if result['failsafe_triggered']:
        print(f"⚠️  FAILSAFE TRIGGERED (asymmetry: {result['asymmetry']:.1f}°)")

        if result['failsafe_active'] and result['failsafe_data']:
            fs_data = result['failsafe_data']
            print(f"\nOriginal Angle: {result['angle']:.2f}°")
            print(f"Failsafe Angle: {fs_data['angle']:.2f}°")
            print(f"\nUsing FAILSAFE measurement")
        else:
            print(f"\nAngle: {result['angle']:.2f}°")
    else:
        print(f"✓ Symmetric measurement")
        print(f"\nAngle: {result['angle']:.2f}°")

    print("-" * 60)
    print(f"Left line: y = {result['m1']:.4f}x + {result['c1']:.2f} ({result['angle1']:.1f}°)")
    print(f"Right line: y = {result['m2']:.4f}x + {result['c2']:.2f} ({result['angle2']:.1f}°)")
    print(f"Apex: ({result['apex'][0]:.1f}, {result['apex'][1]:.1f})")
    print("=" * 60 + "\n")


def main():
    """Main entry point for testing"""
    setup_logging()
    logger = logging.getLogger(__name__)

    # Validate configuration
    if not validate_config():
        logger.error("Configuration validation failed")
        logger.error("Download SAM model: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth")
        return

    # Example usage (requires an image and prompt point)
    # Uncomment and modify for your use case:

    # image_path = "data/sample_angle.jpg"
    # prompt_point = (512, 384)  # Click point on the V-shaped object
    #
    # result = measure_angle_from_image(image_path, prompt_point)
    # print_results(result)

    logger.info("SAM Angle Measurement System initialized")
    logger.info("Modular components ready:")
    logger.info("  - SAMAngleModel: Model inference")
    logger.info("  - ImageProcessor: Mask processing and edge detection")
    logger.info("  - AngleCalculator: Angle computation with failsafe")
    logger.info("\nUse measure_angle_from_image(image_path, prompt_point) to measure angles")


if __name__ == "__main__":
    main()
