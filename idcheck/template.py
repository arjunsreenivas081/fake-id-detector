"""Renders the genuine card (used by the sample generator) and the static
reference template (used by the detector for comparison)."""
import math
import os
from functools import lru_cache

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont

from . import config as C

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")


@lru_cache(maxsize=32)
def font(size: int, bold=True, forger=False, mono=False):
    name = "forger_font.ttf" if forger else ("DejaVuSansMono-Bold.ttf" if mono else
                                             ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    return ImageFont.truetype(os.path.join(ASSETS, name), size)


def _guilloche(w, h, amp=40, phase=0.0):
    """Deterministic wavy-line security pattern, float image in [0,1] (1 = line)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = np.zeros((h, w), np.float32)
    for k in range(3):
        wave = (h / 2) + (h / 3) * np.sin(xx / (14.0 + 5 * k) + k * 1.7 + phase)
        v = np.maximum(v, np.exp(-((yy - wave - k * 4) ** 2) / 1.6))
    return v


def _static_layer() -> Image.Image:
    W, H = C.CARD_W, C.CARD_H
    img = Image.new("RGB", (W, H), C.PAPER)
    arr = np.array(img).astype(np.float32)

    # faint full-body watermark: diagonal sine lines (amplitude ~9 grey levels)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    wm = np.sin((xx + yy) / 3.2) * 4.5 + np.sin((xx - yy) / 9.0) * 2.0
    arr += wm[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)

    # header
    d.rectangle((0, 0, W, 112), fill=C.NAVY)
    d.rectangle((0, 112, W, 120), fill=C.GOLD)
    # logo: gold ring + shield-ish "G"
    d.ellipse((32, 16, 112, 96), fill=C.GOLD)
    d.ellipse((40, 24, 104, 88), fill=C.NAVY)
    d.text((72, 57), "G", font=font(46), fill=C.GOLD, anchor="mm")
    d.polygon([(72, 26), (80, 34), (64, 34)], fill=C.GOLD)
    d.text((140, 26), C.INSTITUTE, font=font(30), fill=(255, 255, 255))
    d.text((140, 68), "STUDENT IDENTITY CARD", font=font(20, bold=False), fill=C.GOLD)

    # labels
    for k in C.FIELD_ORDER:
        x0, y0, _, _ = C.REGIONS[k]
        d.text((272, y0 - 18), C.FIELD_LABELS[k], font=font(14, bold=False), fill=(110, 118, 135))

    # photo frame
    x0, y0, x1, y1 = C.REGIONS["photo"]
    d.rectangle((x0 - 4, y0 - 4, x1 + 3, y1 + 3), outline=C.NAVY, width=3)
    d.rectangle((x0, y0, x1, y1), fill=(225, 230, 240))

    # hologram-style seal: conic rainbow ring
    sx0, sy0, sx1, sy1 = C.REGIONS["seal"]
    cx, cy, r = (sx0 + sx1) // 2, (sy0 + sy1) // 2, (sx1 - sx0) // 2
    sy, sx = np.mgrid[sy0:sy1, sx0:sx1]
    ang = (np.arctan2(sy - cy, sx - cx) + math.pi) / (2 * math.pi)
    rad = np.hypot(sx - cx, sy - cy)
    hsv = np.zeros((sy1 - sy0, sx1 - sx0, 3), np.uint8)
    hsv[..., 0] = (ang * 179).astype(np.uint8)
    hsv[..., 1] = 200
    hsv[..., 2] = (190 + 50 * np.cos(rad / 3.0)).astype(np.uint8)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    mask = (rad <= r - 1)
    seal = np.array(img)
    region = seal[sy0:sy1, sx0:sx1]
    region[mask] = rgb[mask]
    img = Image.fromarray(seal)
    d = ImageDraw.Draw(img)
    d.ellipse((cx - 30, cy - 30, cx + 30, cy + 30), outline=(255, 255, 255), width=3)
    d.text((cx, cy), "GIT", font=font(24), fill=(255, 255, 255), anchor="mm")

    # security band: strong guilloche + microtext
    bx0, by0, bx1, by1 = C.REGIONS["band"]
    bw, bh = bx1 - bx0, by1 - by0
    g = _guilloche(bw, bh)
    band = np.array(img)[by0:by1, bx0:bx1].astype(np.float32)
    col = np.array(C.NAVY, np.float32)
    band = band * (1 - 0.75 * g[..., None]) + col * 0.75 * g[..., None]
    arr = np.array(img)
    arr[by0:by1, bx0:bx1] = np.clip(band, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    micro = ("GREENFIELD INSTITUTE OF TECHNOLOGY " * 12)
    d.text((bx0 + 2, by0 + 2), micro, font=font(7, bold=False), fill=(60, 80, 130))
    d.text((bx0 + 2, by1 - 10), micro, font=font(7, bold=False), fill=(60, 80, 130))

    # footer
    d.rectangle((0, 498, W, H), fill=C.NAVY)
    d.text((C.CARD_W // 2, 519),
           "Property of Greenfield Institute of Technology. If found, return to the Security Office.",
           font=font(14, bold=False), fill=(255, 255, 255), anchor="mm")
    return img


@lru_cache(maxsize=1)
def reference_card() -> np.ndarray:
    """Static template (no personal data) as BGR uint8."""
    return cv2.cvtColor(np.array(_static_layer()), cv2.COLOR_RGB2BGR)


def render_value_mask(text: str, field: str, forger=False, size=None) -> np.ndarray:
    """Float mask (0..1) of the text drawn exactly where the genuine card draws it,
    same size as the field region."""
    x0, y0, x1, y1 = C.REGIONS[field]
    tx, ty, fs = C.FIELD_TEXT[field]
    im = Image.new("L", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(im).text((tx - x0, ty - y0), text, font=font(size or fs, forger=forger), fill=255)
    return np.asarray(im, np.float32) / 255.0


def make_qr(payload: str, size: int) -> Image.Image:
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=2, box_size=4)
    qr.add_data(payload)
    qr.make(fit=True)
    im = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    return im.resize((size, size), Image.NEAREST)


def render_card(student: dict, photo_bgr: np.ndarray, payload: str | None, *,
                forger_font_fields=(), skip_qr=False) -> np.ndarray:
    """Draws a card from the static layer. Returns BGR uint8 of CARD_W x CARD_H."""
    img = _static_layer()
    d = ImageDraw.Draw(img)
    vals = {"name": student["name"].upper(), "roll": student["roll"],
            "dept": student["dept"].upper(), "valid": student["valid"]}
    for k in C.FIELD_ORDER:
        tx, ty, fs = C.FIELD_TEXT[k]
        d.text((tx, ty), vals[k], font=font(fs, forger=(k in forger_font_fields)), fill=(25, 30, 45))
    x0, y0, x1, y1 = C.REGIONS["photo"]
    ph = cv2.resize(photo_bgr, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    img.paste(Image.fromarray(cv2.cvtColor(ph, cv2.COLOR_BGR2RGB)), (x0, y0))
    if payload and not skip_qr:
        qx0, qy0, qx1, qy1 = C.REGIONS["qr"]
        img.paste(make_qr(payload, qx1 - qx0), (qx0, qy0))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
