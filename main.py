#!/usr/bin/env python3

from matplotlib import pyplot as plt  # isort:skip

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter, minimum_filter


def levels(
    img: np.ndarray, in_black: int, in_white: int, in_gamma: float, out_black: int, out_white: int
) -> np.ndarray:
    dt = img.dtype
    max_val = 255 if dt == np.uint8 else 65535
    img = img.astype("float32")
    img = np.clip((img - in_black) / (in_white - in_black), 0, max_val)
    img = (img ** (1 / in_gamma)) * (out_white - out_black) + out_black
    img = np.clip(img, 0, max_val).astype(dt)
    return img


def main() -> None:
    for img_name in ["img_3540.tiff", "img_3829.tiff", "img_3828-1.tiff"]:
        img = cv2.imread(img_name, -1)
        img8 = cv2.convertScaleAbs(img, alpha=(255.0 / 65535.0))
        # eq = cv2.equalizeHist(img8)
        # print(img[-1, :])
        # print(np.mean(img))
        img[img == 65535] = np.mean(img)
        # img[img == 65535] = np.max(img)
        # img[img == 65535] = np.min(img)
        # print(img[-1, :])

        eq = cv2.normalize(img, None, 0, (2**16) - 1, cv2.NORM_MINMAX)

        low_thresh = np.percentile(eq, 50)
        high_thresh = np.percentile(eq, 90)

        base = np.zeros(img.shape, img.dtype)
        low_base = eq.copy()
        mid_base = eq.copy()
        high_base = eq.copy()

        # eq[eq < low_thresh] = np.mean(eq)

        low_base[low_base > low_thresh] = 0
        mid_base[(mid_base <= low_thresh) | (mid_base >= high_thresh)] = 0
        high_base[high_base < high_thresh] = 0

        base += low_base  # (0.2 * low_base).astype("uint16")
        # base += (0.5 * mid_base).astype("uint16")
        # base += (1.0 * high_base).astype("uint16")

        print((eq / 65535.0).dtype)
        denoise = cv2.bilateralFilter((eq / 65535.0).astype("float32"), 5, 100, 100)

        clahe = cv2.createCLAHE(clipLimit=30, tileGridSize=(15, 15))

        eq2 = cv2.normalize(denoise, None, 0, (2**16) - 1, cv2.NORM_MINMAX)

        # leveled = levels(
        #     eq,  # (denoise * 65535).astype("uint16"),
        #     int((16.87 / 100) * 65535),
        #     int((94.79 / 100) * 65535),
        #     0.44,
        #     0,
        #     65535,
        # )

        leveled = levels(
            eq,  # (denoise * 65535).astype("uint16"),
            int((31.27 / 100) * 65535),
            int((90.07 / 100) * 65535),
            0.28,
            0,
            65535,
        )

        # plt.hist(eq.ravel(), 65535, [0, 65535])
        # plt.show()

        unsharp_sigma = 9.5
        unsharp_amount = 4.5
        eq_float = (eq / 65535.0).astype("float32")
        blurred = gaussian_filter(eq_float, sigma=unsharp_sigma)
        # blurred = median_filter(eq_float, size=20)
        # blurred = maximum_filter(eq_float, size=5)
        # blurred = minimum_filter(eq_float, size=5)
        mask = eq_float - blurred
        sharp = eq_float + mask * unsharp_amount
        sharp = np.clip(sharp, 0.0, 1.0)
        sharp = (sharp * 65535).astype(np.uint16)

        sharp_denoise = cv2.bilateralFilter((sharp / 65535.0).astype("float32"), 5, 10, 10)

        sharp_leveled = levels(
            # sharp,
            (sharp_denoise * 65535).astype("uint16"),
            int((46 / 100) * 65535),
            int((100 / 100) * 65535),
            0.92,
            0,
            65535,
        )

        adaptive_eq = clahe.apply(sharp_leveled)

        kernel = np.ones((3, 3), np.uint16)
        # opening = cv2.morphologyEx(sharp, cv2.MORPH_OPEN, kernel)
        # opening = (
        #     eq
        #     + cv2.morphologyEx(eq, cv2.MORPH_TOPHAT, kernel)
        #     - cv2.morphologyEx(eq, cv2.MORPH_BLACKHAT, kernel)
        # )

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key in [ord("q"), 27]:
                break
            # cv2.imshow("float", base)
            # cv2.imshow("float", eq)
            # cv2.imshow("float", eq2)
            # cv2.imshow("float", denoise)
            # cv2.imshow("float", leveled)
            # cv2.imshow("float", adaptive_eq)
            # cv2.imshow("float", opening)
            # cv2.imshow("float", sharp_denoise)
            cv2.imshow("float", sharp_leveled)

            # 46, 0.92

        cv2.imwrite(img_name.replace(".tiff", "") + "_processed.tiff", eq)


if __name__ == "__main__":
    main()
