#!/usr/bin/env python3
"""
Dental X-Ray Image Enhancement Pipeline

Enhances 16-bit grayscale dental x-ray images via unsharp masking,
NLM + bilateral denoising, and levels adjustment.

Usage:
    python main.py <image.tiff> [image2.tiff ...]

    # Override defaults:
    python main.py image.tiff --sigma 9.5 --amount 4.5 --nlm-h 3
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def levels(
    img: np.ndarray,
    in_black: int,
    in_white: int,
    in_gamma: float,
    out_black: int = 0,
    out_white: int = 65535,
) -> np.ndarray:
    """Apply levels adjustment to a 16-bit image."""
    max_val = 65535 if img.dtype == np.uint16 else 255
    img = img.astype("float32")
    img = np.clip((img - in_black) / (in_white - in_black), 0, 1)
    img = (img ** (1 / in_gamma)) * (out_white - out_black) + out_black
    return np.clip(img, 0, max_val).astype(np.uint16)


def enhance_dental_xray(
    img: np.ndarray,
    *,
    unsharp_sigma: float = 9.5,
    unsharp_amount: float = 4.5,
    nlm_h: int = 3,
    nlm_template: int = 7,
    nlm_search: int = 21,
    bilateral_d: int = 5,
    bilateral_sigma_color: float = 10,
    bilateral_sigma_space: float = 10,
    levels_black: float = 46,
    levels_white: float = 100,
    levels_gamma: float = 0.92,
) -> np.ndarray:
    """
    Enhance a 16-bit grayscale dental x-ray image.

    Parameters
    ----------
    img : np.ndarray
        Input 16-bit grayscale image (uint16).
    unsharp_sigma : float
        Gaussian sigma for unsharp mask (controls detail scale).
    unsharp_amount : float
        Strength of the unsharp mask.
    nlm_h : int
        NLM filter strength (0 to disable). Higher = more denoising.
    nlm_template : int
        NLM template window size (must be odd).
    nlm_search : int
        NLM search window size (must be odd).
    bilateral_d : int
        Bilateral filter diameter (0 to disable).
    bilateral_sigma_color : float
        Bilateral filter color sigma.
    bilateral_sigma_space : float
        Bilateral filter spatial sigma.
    levels_black : float
        Input black point as percentage of full range (0-100).
    levels_white : float
        Input white point as percentage of full range (0-100).
    levels_gamma : float
        Gamma correction value.

    Returns
    -------
    np.ndarray
        Enhanced 16-bit grayscale image (uint16).
    """
    img = img.copy()

    # some of the max-range pixels seem to be invalid
    img[img == 65535] = int(np.mean(img))

    # normalize
    eq = cv2.normalize(img, None, 0, 65535, cv2.NORM_MINMAX)

    # unsharp mask
    eq_float = (eq / 65535.0).astype("float32")
    blurred = gaussian_filter(eq_float, sigma=unsharp_sigma)
    mask = eq_float - blurred
    sharp = np.clip(eq_float + mask * unsharp_amount, 0.0, 1.0)

    # texture-preserve denoise
    if nlm_h > 0:
        sharp_8 = (sharp * 255).astype(np.uint8)
        denoised_8 = cv2.fastNlMeansDenoising(
            sharp_8, h=nlm_h, templateWindowSize=nlm_template, searchWindowSize=nlm_search
        )
        denoised = denoised_8.astype("float32") / 255.0
    else:
        denoised = sharp

    # additional smoothing for denoise
    if bilateral_d > 0:
        smoothed = cv2.bilateralFilter(
            denoised, bilateral_d, bilateral_sigma_color, bilateral_sigma_space
        )
    else:
        smoothed = denoised

    # final levels
    smoothed_16 = (smoothed * 65535).astype(np.uint16)
    result = levels(
        smoothed_16,
        in_black=int((levels_black / 100) * 65535),
        in_white=int((levels_white / 100) * 65535),
        in_gamma=levels_gamma,
    )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhance dental x-ray images")
    parser.add_argument("images", nargs="+", help="Input TIFF image(s)")
    parser.add_argument(
        "--sigma", type=float, default=9.5, help="Unsharp mask sigma (default: 9.5)"
    )
    parser.add_argument(
        "--amount", type=float, default=4.5, help="Unsharp mask amount (default: 4.5)"
    )
    parser.add_argument(
        "--nlm-h", type=int, default=0, help="NLM filter strength, 0=off (default: 0)"
    )
    parser.add_argument(
        "--levels-black", type=float, default=46, help="Levels black point %% (default: 46)"
    )
    parser.add_argument(
        "--levels-white", type=float, default=100, help="Levels white point %% (default: 100)"
    )
    parser.add_argument(
        "--levels-gamma", type=float, default=0.92, help="Levels gamma (default: 0.92)"
    )
    parser.add_argument(
        "--suffix", default="_processed", help="Output filename suffix (default: _processed)"
    )
    args = parser.parse_args()

    for img_path in args.images:
        path = Path(img_path)
        if not path.exists():
            print(f"File not found: {path}", file=sys.stderr)
            continue

        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Failed to read: {path}", file=sys.stderr)
            continue

        print(f"Processing {path} ({img.shape}, {img.dtype})...")
        result = enhance_dental_xray(
            img,
            unsharp_sigma=args.sigma,
            unsharp_amount=args.amount,
            nlm_h=args.nlm_h,
            levels_black=args.levels_black,
            levels_white=args.levels_white,
            levels_gamma=args.levels_gamma,
        )

        out_path = path.parent / (path.stem + args.suffix + path.suffix)
        cv2.imwrite(str(out_path), result)
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
