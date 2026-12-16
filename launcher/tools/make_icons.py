#!/usr/bin/env python3
"""Draws the Cesium icon (open cerulean ring around a bright core on a slate
squircle) and writes icons/icon.png, icons/32x32.png, icons/128x128.png,
icons/128x128@2x.png, and icons/icon.ico. Pure standard library."""

import math
import os
import struct
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "icons")


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(lerp(a, b, t) for a, b in zip(c1, c2))


def hexc(h):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))


BG_TOP = hexc("#1D2330")
BG_BOT = hexc("#131720")
RIM = hexc("#2E3749")
ACCENT = hexc("#4DA3E8")
ACCENT_HI = hexc("#6BB5EE")
CORE = hexc("#EEF3FA")


def sdf_rounded_box(px, py, half, radius):
    dx = abs(px) - (half - radius)
    dy = abs(py) - (half - radius)
    outside = math.hypot(max(dx, 0.0), max(dy, 0.0))
    inside = min(max(dx, dy), 0.0)
    return outside + inside - radius


def dist_to_segment_arc(px, py, r, half_gap_rad):
    """Distance from (px, py) to a circle of radius r open on the +x side."""
    ang = math.atan2(py, px)
    if abs(ang) >= half_gap_rad:
        return abs(math.hypot(px, py) - r)
    # Closest point is one of the two arc endpoints.
    ex = r * math.cos(half_gap_rad)
    ey = r * math.sin(half_gap_rad)
    return min(math.hypot(px - ex, py - ey), math.hypot(px - ex, py + ey))


def pixel(x, y):
    """Colour and alpha at (x, y) in a unit square, 4x supersampled by caller."""
    px = x - 0.5
    py = y - 0.5
    box_d = sdf_rounded_box(px, py, 0.48, 0.13)
    if box_d > 0.0:
        return (0.0, 0.0, 0.0), 0.0

    # Subtle vertical slate gradient + crisp hairline inner rim.
    col = mix(BG_TOP, BG_BOT, y)
    if box_d > -0.025:
        col = mix(col, RIM, 0.75)

    # Open spectral "C" ring in Cesium cerulean.
    arc_d = dist_to_segment_arc(px, py, 0.25, math.radians(40.0))
    half_stroke = 0.052
    if arc_d < half_stroke:
        ring_col = mix(ACCENT_HI, ACCENT, y)
        col = ring_col

    # Centered bright silver-white core dot.
    core_d = math.hypot(px - 0.01, py)
    if core_d < 0.095:
        col = CORE

    return col, 1.0


def render(size):
    ss = 4
    rows = []
    for py in range(size):
        row = bytearray([0])
        for px in range(size):
            acc = [0.0, 0.0, 0.0]
            alpha = 0.0
            for sy in range(ss):
                for sx in range(ss):
                    c, a = pixel((px + (sx + 0.5) / ss) / size, (py + (sy + 0.5) / ss) / size)
                    acc = [acc[i] + c[i] * a for i in range(3)]
                    alpha += a
            n = ss * ss
            if alpha > 0:
                rgb = [int(round(acc[i] / alpha * 255)) for i in range(3)]
            else:
                rgb = [0, 0, 0]
            row += bytes(rgb + [int(round(alpha / n * 255))])
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def write_ico(path, pngs):
    header = struct.pack("<HHH", 0, 1, len(pngs))
    entries = b""
    offset = 6 + 16 * len(pngs)
    blobs = b""
    for size, data in pngs:
        s = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", s, s, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
        blobs += data
    with open(path, "wb") as f:
        f.write(header + entries + blobs)


def main():
    os.makedirs(OUT, exist_ok=True)
    sizes = {}
    for s in (16, 24, 32, 48, 64, 128, 256, 512):
        sizes[s] = render(s)
    for name, s in (("32x32.png", 32), ("128x128.png", 128), ("128x128@2x.png", 256), ("icon.png", 512)):
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(sizes[s])
    write_ico(os.path.join(OUT, "icon.ico"), [(s, sizes[s]) for s in (16, 24, 32, 48, 64, 128, 256)])
    print("icons written to", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
