#!/usr/bin/env python3
"""TEST ONLY. Rewrite src/gpu.cu so a C++ compiler can run it on the emulator.

  python translate.py GPU_CU OUTPUT [--edit OLD NEW]...

Only two things change: `kernel<<<grid,block>>>(args)` becomes a call, and pointer
parameters and __shared__ arrays get checked types. Kernel bodies stay as written.
--edit applies a deliberate defect first (each OLD must occur), for mutation tests.
"""
import re
import sys


def translate(text):
    text, launches = re.subn(
        r"\b([a-z]\w*<[^<>;{}]*>)<<<(.*?),\s*(dim3\([^()]*\)|\w+)>>>\(([^()]*)\);",
        lambda m: f'emu::launch("{m[1]}",{m[2]},{m[3]},[=]{{{m[1]}({m[4]});}});', text)
    parts = re.split(r"(__global__ void \w+\([^)]*\))", text)
    for i in range(1, len(parts), 2):
        parts[i] = parts[i].replace("const float* ", "emu::ConstPtr ").replace("float* ", "emu::Ptr ")
    text = "".join(parts).replace("__shared__ float ", "__shared__ emu::Shared ")
    if not launches or "<<<" in text or "__shared__ float" in text:
        raise SystemExit("translate.py does not understand this source; update it with the kernels")
    return text


if __name__ == "__main__":
    source = open(sys.argv[1], encoding="utf-8").read()
    rest = sys.argv[3:]
    while rest:
        if rest[0] != "--edit" or len(rest) < 3:
            raise SystemExit(__doc__)
        if rest[1] not in source:
            raise SystemExit("edit target not found: " + rest[1])
        source, rest = source.replace(rest[1], rest[2]), rest[3:]
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        f.write(translate(source))
