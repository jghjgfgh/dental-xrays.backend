# Dental X-Ray Image Processing

This repo. has code to generate usable images from raw 16-bit BMP dental x-ray scan outputs.

## Code

### `main.py`
The current "acceptable" version of the code.

Run it as `./main.py <image>`.

It will generate a file in the same folder with a suffix+extension of `_processed.tiff`,

Run it with no arguments to see the options.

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
