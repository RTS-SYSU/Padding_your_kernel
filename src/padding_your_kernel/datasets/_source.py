"""Read a function from a verified benchmark source file."""
import re


def function(source, name, tag="__global__"):
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    signature = tag + r"[^;{}]*?\b" + re.escape(name) + r"\s*\([^{};]*\)\s*\{"
    match = re.search(signature, source)
    if not match:
        raise ValueError(f"找不到 CUDA 函数 {name}。")
    depth = 1
    for index in range(match.end(), len(source)):
        depth += (source[index] == "{") - (source[index] == "}")
        if not depth:
            return source[match.start():index + 1]
    raise ValueError(f"CUDA 函数 {name} 不完整。")
