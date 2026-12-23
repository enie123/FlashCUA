"""Client side of the server's raw-frame transports (vllm/multimodal/media/image.py): key frames and lossless deltas."""
import struct
import zlib

import numpy as np

MIME = "image/x-raw-rgb"


def key_frame(cur: np.ndarray, key: str, deflate: bool = True) -> tuple[str, bytes]:
    """(media type, payload) of a whole frame, kept by the server under `key`."""
    h, w, _ = cur.shape
    raw = cur.tobytes()
    if deflate:
        return f"{MIME};width={w};height={h};key={key};enc=zlib", zlib.compress(raw, 1)
    return f"{MIME};width={w};height={h};key={key}", raw


def delta_frame(cur: np.ndarray, prev: np.ndarray, key: str, base: str, tile: int = 32) -> tuple[str, bytes, float]:
    """(media type, payload, share of tiles changed) of `cur` as the tiles that differ from `prev` (the server's `base`)."""
    h, w, _ = cur.shape
    th, tw = h // tile, w // tile
    tc = cur.reshape(th, tile, tw, tile, 3).swapaxes(1, 2)
    tp = prev.reshape(th, tile, tw, tile, 3).swapaxes(1, 2)
    mask = np.zeros((th, tw), bool)
    for y in range(th):  # a band of tiles at a time: one comparison of the band, per-tile only where it differs
        diff = cur[y * tile:(y + 1) * tile] != prev[y * tile:(y + 1) * tile]
        if diff.any():
            mask[y] = diff.reshape(tile, tw, tile, 3).any(axis=(0, 2, 3))
    n = int(mask.sum())
    data = np.ascontiguousarray(tc[mask]).tobytes() if n else b""
    flags = 0
    if len(data) > 2048:
        z = zlib.compress(data, 1)
        if len(z) < 0.9 * len(data):
            data, flags = z, 1
    payload = b"RTD1" + struct.pack("<HHI", tile, flags, n) + np.packbits(mask.ravel(), bitorder="little").tobytes() + data
    return f"{MIME};width={w};height={h};key={key};base={base}", payload, n / (th * tw)


def apply_delta(payload: bytes, base: bytes, w: int, h: int) -> bytearray:
    """The pixels of a w x h frame: those of `base` with the tiles of a delta_frame() payload replaced. ValueError if it does not fit."""
    if len(base) != w * h * 3:
        raise ValueError("A delta frame must have its base frame's dimensions.")
    if len(payload) < 12 or payload[:4] != b"RTD1":
        raise ValueError("Malformed delta frame.")
    tile, flags, n = struct.unpack_from("<HHI", payload, 4)
    if tile <= 0 or w % tile or h % tile:
        raise ValueError("A delta frame's tile size must divide its width and height.")
    th, tw = h // tile, w // tile
    k = 12 + (th * tw + 7) // 8
    if len(payload) < k:
        raise ValueError("Malformed delta frame.")
    mask = np.unpackbits(np.frombuffer(payload, np.uint8, k - 12, 12), bitorder="little")[:th * tw].astype(bool)
    data = memoryview(payload)[k:]
    size = n * tile * tile * 3
    if flags & 1:
        try:
            data = zlib.decompressobj().decompress(data, size + 1)
        except zlib.error as e:
            raise ValueError(f"Malformed delta frame: {e}") from None
    if int(mask.sum()) != n or len(data) != size:
        raise ValueError("Malformed delta frame.")
    out = bytearray(base)
    if n:
        tiles = np.frombuffer(out, np.uint8).reshape(th, tile, tw, tile, 3).swapaxes(1, 2)
        tiles[mask.reshape(th, tw)] = np.frombuffer(data, np.uint8).reshape(n, tile, tile, 3)
    return out
