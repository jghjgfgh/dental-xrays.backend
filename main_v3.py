#!/usr/bin/env python3
"""
Dental X-Ray Enhancement with NLM Noise-Extraction Denoising

Pipeline:
  1. Normalize + unsharp mask (existing approach)
  2. Strong NLM -> over-smoothed "cartoon" (intermediate only)
  3. original - cartoon = residual (noise + lost detail)
  4. Sigmoid classifies residual: small diffs = noise, large = detail
  5. Subtract only the noise from original -> clean without cartoon look
  6. Levels adjustment

Usage:
    python main.py image.tiff
    python main.py image.tiff --nlm-h 12 --noise-atten 0.7 --detail-thresh 0.08
    python main.py image.tiff --debug   # saves intermediate images
"""

import argparse, sys
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def levels(img, in_black, in_white, in_gamma, out_black=0, out_white=65535):
    max_val = 65535 if img.dtype == np.uint16 else 255
    img = img.astype("float32")
    img = np.clip((img - in_black) / (in_white - in_black), 0, 1)
    img = (img ** (1 / in_gamma)) * (out_white - out_black) + out_black
    return np.clip(img, 0, max_val).astype(np.uint16)


def nlm_noise_extraction_denoise(
    img_float, *, nlm_h=12, nlm_template=7, nlm_search=21,
    noise_attenuation=0.7, detail_threshold=0.08, sigmoid_steepness=60.0,
):
    """
    Denoise via NLM noise extraction -- removes noise without cartoon look.

    Uses a strong NLM only to *estimate* what the noise is, then does a
    controlled subtraction from the original, preserving texture and edges.

    Parameters
    ----------
    img_float         : float32 image in [0, 1]
    nlm_h             : NLM filter strength (8-25). Higher = more cartoon intermediate
    nlm_template      : NLM template window (odd)
    nlm_search        : NLM search window (odd)
    noise_attenuation : 0.0-1.0, fraction of estimated noise to remove
    detail_threshold  : residuals above this are detail, not noise (0.04-0.15)
    sigmoid_steepness : sharpness of noise/detail boundary
    """
    # Step 1: Strong NLM -> cartoon (intermediate only, NOT the output)
    img_8 = (np.clip(img_float, 0, 1) * 255).astype(np.uint8)
    cartoon_8 = cv2.fastNlMeansDenoising(
        img_8, h=nlm_h,
        templateWindowSize=nlm_template, searchWindowSize=nlm_search,
    )
    cartoon_f = cartoon_8.astype(np.float32) / 255.0

    # Step 2: Residual = original - cartoon
    # Contains BOTH noise AND fine detail that NLM destroyed
    residual = img_float - cartoon_f

    # Step 3: Sigmoid classification of the residual
    #   Small magnitude -> likely noise (confidence ~1.0) -> remove it
    #   Large magnitude -> likely real detail NLM obliterated (confidence ~0.0) -> keep it
    abs_residual = np.abs(residual)
    noise_confidence = 1.0 / (
        1.0 + np.exp(sigmoid_steepness * (abs_residual - detail_threshold))
    )

    # Step 4: Remove only the noise-classified portion, attenuated
    noise_to_remove = residual * noise_confidence * noise_attenuation
    denoised = img_float - noise_to_remove
    return np.clip(denoised, 0.0, 1.0).astype(np.float32)


def enhance_dental_xray(
    img, *, unsharp_sigma=9.5, unsharp_amount=4.5,
    nlm_h=12, nlm_template=7, nlm_search=21,
    noise_attenuation=0.7, detail_threshold=0.08, sigmoid_steepness=60.0,
    bilateral_d=0, bilateral_sigma_color=100, bilateral_sigma_space=100,
    levels_black=46, levels_white=100, levels_gamma=0.92,
):
    """Enhance a 16-bit grayscale dental x-ray image."""
    img = img.copy()
    img[img == 65535] = int(np.mean(img))
    eq = cv2.normalize(img, None, 0, 65535, cv2.NORM_MINMAX)

    # Unsharp mask
    eq_float = (eq / 65535.0).astype("float32")
    blurred = gaussian_filter(eq_float, sigma=unsharp_sigma)
    mask = eq_float - blurred
    sharp = np.clip(eq_float + mask * unsharp_amount, 0.0, 1.0)

    # NLM noise-extraction denoising
    if nlm_h > 0:
        denoised = nlm_noise_extraction_denoise(
            sharp, nlm_h=nlm_h, nlm_template=nlm_template, nlm_search=nlm_search,
            noise_attenuation=noise_attenuation, detail_threshold=detail_threshold,
            sigmoid_steepness=sigmoid_steepness,
        )
    else:
        denoised = sharp

    # Optional bilateral (off by default since noise extraction handles it)
    if bilateral_d > 0:
        smoothed = cv2.bilateralFilter(
            denoised, bilateral_d, bilateral_sigma_color, bilateral_sigma_space
        )
    else:
        smoothed = denoised

    # Levels
    smoothed_16 = (smoothed * 65535).astype(np.uint16)
    return levels(
        smoothed_16,
        in_black=int((levels_black / 100) * 65535),
        in_white=int((levels_white / 100) * 65535),
        in_gamma=levels_gamma,
    )


def save_debug_panels(
    img, output_dir, stem, *, unsharp_sigma=9.5, unsharp_amount=4.5,
    nlm_h=12, nlm_template=7, nlm_search=21,
    detail_threshold=0.08, sigmoid_steepness=60.0, noise_attenuation=0.7,
):
    """
    Save intermediate debug images for visual parameter tuning.

    Outputs (all 16-bit TIFF):
      {stem}_1_normalized.tiff   - After normalization
      {stem}_2_sharpened.tiff    - After unsharp mask
      {stem}_3_cartoon_nlm.tiff  - The NLM cartoon (what we DON'T use directly)
      {stem}_4_residual.tiff     - Noise+detail residual (mid-gray=zero, 4x amplified)
      {stem}_5_noise_conf.tiff   - Sigmoid mask (white=noise, black=detail)
      {stem}_6_noise_removed.tiff - Actual noise subtracted (mid-gray=zero, 4x amplified)
      {stem}_7_denoised.tiff     - Final denoised (before levels)
    """
    img = img.copy()
    img[img == 65535] = int(np.mean(img))
    eq = cv2.normalize(img, None, 0, 65535, cv2.NORM_MINMAX)
    eq_float = (eq / 65535.0).astype("float32")

    blurred = gaussian_filter(eq_float, sigma=unsharp_sigma)
    sharp = np.clip(eq_float + (eq_float - blurred) * unsharp_amount, 0.0, 1.0)

    img_8 = (sharp * 255).astype(np.uint8)
    cartoon_8 = cv2.fastNlMeansDenoising(
        img_8, h=nlm_h,
        templateWindowSize=nlm_template, searchWindowSize=nlm_search,
    )
    cartoon_f = cartoon_8.astype(np.float32) / 255.0

    residual = sharp - cartoon_f
    abs_residual = np.abs(residual)
    noise_confidence = 1.0 / (
        1.0 + np.exp(sigmoid_steepness * (abs_residual - detail_threshold))
    )
    noise_to_remove = residual * noise_confidence * noise_attenuation
    denoised = np.clip(sharp - noise_to_remove, 0, 1)

    def save(name, arr, shift_mid=False):
        vis = np.clip(arr * 4 + 0.5, 0, 1) if shift_mid else np.clip(arr, 0, 1)
        path = output_dir / f"{stem}_{name}.tiff"
        cv2.imwrite(str(path), (vis * 65535).astype(np.uint16))
        print(f"  Debug: {path}")

    save("1_normalized", eq_float)
    save("2_sharpened", sharp)
    save("3_cartoon_nlm", cartoon_f)
    save("4_residual", residual, shift_mid=True)
    save("5_noise_conf", noise_confidence)
    save("6_noise_removed", noise_to_remove, shift_mid=True)
    save("7_denoised", denoised)


def main():
    p = argparse.ArgumentParser(description="Dental x-ray enhancement with NLM noise extraction")
    p.add_argument("images", nargs="+", help="Input TIFF image(s)")
    p.add_argument("--sigma", type=float, default=9.5, help="Unsharp sigma (default: 9.5)")
    p.add_argument("--amount", type=float, default=4.5, help="Unsharp amount (default: 4.5)")
    p.add_argument("--nlm-h", type=int, default=12,
                   help="NLM strength for noise estimation, 0=off (default: 12)")
    p.add_argument("--noise-atten", type=float, default=0.7,
                   help="Noise removal strength 0-1 (default: 0.7)")
    p.add_argument("--detail-thresh", type=float, default=0.08,
                   help="Detail preservation threshold in [0,1] (default: 0.08)")
    p.add_argument("--sigmoid-steep", type=float, default=60.0,
                   help="Sigmoid steepness (default: 60)")
    p.add_argument("--bilateral-d", type=int, default=0,
                   help="Bilateral diameter, 0=off (default: 0)")
    p.add_argument("--levels-black", type=float, default=46,
                   help="Levels black %% (default: 46)")
    p.add_argument("--levels-white", type=float, default=100,
                   help="Levels white %% (default: 100)")
    p.add_argument("--levels-gamma", type=float, default=0.92,
                   help="Levels gamma (default: 0.92)")
    p.add_argument("--suffix", default="_processed",
                   help="Output suffix (default: _processed)")
    p.add_argument("--debug", action="store_true",
                   help="Save intermediate debug images")
    args = p.parse_args()

    for img_path in args.images:
        path = Path(img_path)
        if not path.exists():
            print(f"File not found: {path}", file=sys.stderr); continue
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Failed to read: {path}", file=sys.stderr); continue

        print(f"Processing {path} ({img.shape}, {img.dtype})...")
        print(f"  Unsharp: sigma={args.sigma}, amount={args.amount}")
        print(f"  NLM noise extraction: h={args.nlm_h}, "
              f"atten={args.noise_atten}, thresh={args.detail_thresh}")

        if args.debug and args.nlm_h > 0:
            save_debug_panels(
                img, path.parent, path.stem,
                unsharp_sigma=args.sigma, unsharp_amount=args.amount,
                nlm_h=args.nlm_h, detail_threshold=args.detail_thresh,
                sigmoid_steepness=args.sigmoid_steep,
                noise_attenuation=args.noise_atten,
            )

        result = enhance_dental_xray(
            img, unsharp_sigma=args.sigma, unsharp_amount=args.amount,
            nlm_h=args.nlm_h, noise_attenuation=args.noise_atten,
            detail_threshold=args.detail_thresh,
            sigmoid_steepness=args.sigmoid_steep,
            bilateral_d=args.bilateral_d,
            levels_black=args.levels_black, levels_white=args.levels_white,
            levels_gamma=args.levels_gamma,
        )

        out_path = path.parent / (path.stem + args.suffix + path.suffix)
        cv2.imwrite(str(out_path), result)
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
