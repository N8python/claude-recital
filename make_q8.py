"""Convert model.safetensors (fp32) to music50m.q8 — group-64 affine int8 with
bf16 scale/bias, in a safetensors-like container the browser parses directly.

Layout per quantized tensor: w8 = int8 weights row-major (LE u32-compatible),
mt = u32 per (row, group): bf16(scale)<<16 | bf16(bias). Small tensors stay f32.
Quantization matches the in-browser/WGSL math exactly: values are quantized
against the bf16-DECODED scale/bias, JS-style round-half-up.

Usage: python make_q8.py model/model.safetensors model/music50m.q8
"""

import json
import re
import struct
import sys

import numpy as np

GS = 64
QUANT_RE = re.compile(r"self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj")


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    b = x.astype(np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint32) & 0xFFFF


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    raw = open(src, "rb").read()
    hlen = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + hlen])
    data = raw[8 + hlen:]

    payload = bytearray()
    tensors = {}
    n_q = n_f = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        assert info["dtype"] == "F32", name
        s, e = info["data_offsets"]
        arr = np.frombuffer(data[s:e], dtype=np.float32).reshape(info["shape"])
        if QUANT_RE.search(name):
            M, K = arr.shape
            ng = K // GS
            w = arr.reshape(M, ng, GS)
            mn, mx = w.min(-1), w.max(-1)
            scale = (mx - mn) / 254
            scale[scale == 0] = 1e-8
            bias = (mx + mn) / 2
            sB, bB = f32_to_bf16_bits(scale), f32_to_bf16_bits(bias)
            s_dec, b_dec = bf16_bits_to_f32(sB), bf16_bits_to_f32(bB)
            q = np.floor((w - b_dec[..., None]) / s_dec[..., None] + 0.5)
            q = np.clip(q, -127, 127).astype(np.int8)
            mt = ((sB << 16) | bB).astype("<u4")
            w8_off = len(payload); payload += q.tobytes()
            mt_off = len(payload); payload += mt.tobytes()
            tensors[name] = {"kind": "q8", "shape": [M, K], "gs": GS, "ng": ng,
                             "w8": [w8_off, M * K], "mt": [mt_off, M * ng * 4]}
            n_q += 1
        else:
            off = len(payload); payload += arr.astype("<f4").tobytes()
            tensors[name] = {"kind": "f32", "shape": info["shape"],
                             "data": [off, arr.size * 4]}
            n_f += 1

    hjson = json.dumps({"format": "music-gpt-q8-v1", "tensors": tensors}).encode()
    with open(dst, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        f.write(payload)
    print(f"{dst}: {(8 + len(hjson) + len(payload)) / 1e6:.1f}MB "
          f"({n_q} quantized, {n_f} fp32 tensors)")


if __name__ == "__main__":
    main()
