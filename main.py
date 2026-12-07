#!/usr/bin/env python3
"""Astral Age pilot — graded entrypoint.

Copies the keyframe sheet (keyframes.jpg, 8 stills of video.mp4 made with
the commands in the bounty rules) to /output/entry.png and prints the path.
Standard library only; paths derive from this file, never the cwd.
"""
import os
import shutil
import sys


GATE_MAX_BYTES = 1_048_576  # the judge gate refuses a sheet over 1 MiB


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    sheet = os.path.join(here, "keyframes.jpg")
    if not os.path.isfile(sheet):
        sys.exit("keyframes.jpg missing next to main.py")
    size = os.path.getsize(sheet)
    if size == 0 or size > GATE_MAX_BYTES:
        sys.exit(f"keyframes.jpg is {size} bytes, outside the 1..{GATE_MAX_BYTES} gate")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(sheet, out)
    print(out)


if __name__ == "__main__":
    main()
