#!/usr/bin/env python3
import struct
import sys
import os
import numpy as np
from PIL import Image

def main():
    if len(sys.argv) != 2:
        print(f"Usage: {os.path.basename(sys.argv[0])} <input.bmp>", file=sys.stderr)
        sys.exit(1)

    input_path = sys.argv[1]
    if not os.path.isfile(input_path):
        print(f"Error: '{input_path}' not found.", file=sys.stderr)
        sys.exit(1)

    output_path = os.path.splitext(input_path)[0] + ".tiff"

    if os.path.exists(output_path):
        answer = input(f"'{output_path}' already exists. Overwrite? [y/N] ").strip()
        if answer.lower() != "y":
            print("Aborted.")
            sys.exit(0)

    with open(input_path, "rb") as f:
        sig = f.read(2)
        if sig != b"BM":
            print("Error: not a BMP file.", file=sys.stderr)
            sys.exit(1)

        f.seek(10)
        data_offset = struct.unpack("<I", f.read(4))[0]
        f.seek(18)
        width = struct.unpack("<i", f.read(4))[0]
        height = struct.unpack("<i", f.read(4))[0]
        top_down = height < 0
        height = abs(height)

        f.seek(data_offset)
        raw = f.read(width * height * 2)

    pixels = np.frombuffer(raw, dtype="<u2").reshape((height, width))
    if not top_down:
        pixels = np.flipud(pixels)

    img = Image.new("I;16", (width, height))
    img.frombytes(pixels.tobytes())
    img.save(output_path, tiff=True)
    print(f"Converted: {output_path} ({width}x{height}, 16-bit greyscale TIFF)")

if __name__ == "__main__":
    main()
