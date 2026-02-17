# Dental X-Ray Image Processing

This repo. has code to generate usable images from raw 16-bit BMP dental x-ray scan outputs.

## Code

### `main.py`
The current "acceptable" version of the code.

Run it as `./main.py <image>`.

It will generate a file in the same folder with a suffix+extension of `_processed.tiff`,

Run it with no arguments to see the options.

### `main_v3.py`
Current PoC which attempts to find a "noise prior" image via overly aggressive NLM-based denoising, then denoise by subtracting that from the base image.

Run it as `./main_v3.py <image>`.

Some recommended options:

```
# Conservative (preserve all texture, just reduce obvious noise)
./main_v3.py <image> --nlm-h 10 --noise-atten 0.5 --detail-thresh 0.10

# Balanced (good default)
./main_v3.py <image> --nlm-h 12 --noise-atten 0.7 --detail-thresh 0.08

# Aggressive (smoother, still better than raw NLM)
./main_v3.py <image> --nlm-h 20 --noise-atten 0.85 --detail-thresh 0.05

# Debug mode to see what's happening at each step, generates a bunch of suffix-named files...
./main_v3.py <image> --nlm-h 12 --debug
```

## Example Images

We use `bmp16gray2tiff.py` to convert from the weird 16-bit BMP that the software generates into a TIFF which can actually be used by most software as a 16-bit greyscale image.

In the `examples/` folder:

### `img2026-02-05_18-28-45`

Raw version is `examples/img2026-02-05_18-28-45.bmp`.

Version that was created using `bmp16gray2tiff.py` is `examples/img2026-02-05_18-28-45.tiff`.

Version generated with the current software is `examples/size_0.bmp`

### `img2026-02-05_18-31-49`

Raw version is `examples/img2026-02-05_18-31-49.bmp`.

Version that was created using `bmp16gray2tiff.py` is `examples/img2026-02-05_18-31-49.tiff`.

Version generated with the current software is `examples/size_2.bmp`
