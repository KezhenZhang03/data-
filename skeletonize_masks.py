"""Convert crack mask images into skeleton images."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert crack mask images to skeleton images.",
    )
    parser.add_argument(
        "--input-dir",
        default=r"D:\dataset\crack dataset",
        help="Input directory containing crack mask images.",
    )
    parser.add_argument(
        "--output-dir",
        default=r"D:\dataset\skeleton",
        help="Output directory for skeleton images.",
    )
    return parser.parse_args()


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def skeletonize_mask(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(image, 0, 1, cv2.THRESH_BINARY)
    skeleton = skeletonize(binary.astype(bool))
    return (skeleton.astype(np.uint8) * 255)


def process_directory(input_dir: Path, output_dir: Path) -> None:
    for root, _, files in os.walk(input_dir):
        root_path = Path(root)
        for filename in files:
            file_path = root_path / filename
            if not is_image_file(file_path):
                continue

            relative_path = file_path.relative_to(input_dir)
            output_path = output_dir / relative_path
            output_path.parent.mkdir(parents=True, exist_ok=True)

            image = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Failed to read image: {file_path}")

            skeleton = skeletonize_mask(image)
            cv2.imwrite(str(output_path), skeleton)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    process_directory(input_dir, output_dir)


if __name__ == "__main__":
    main()
