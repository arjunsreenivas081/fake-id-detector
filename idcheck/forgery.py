"""Synthetic data: students, photos, forgeries and camera/scan simulation.
Used by generate_samples.py and evaluate.py. Nothing here is used at detection time."""
import datetime as dt
import io
import os

import cv2
import numpy as np
from PIL import Image

from . import config as C, template, utils

FIRST = ["Priya", "Rahul", "Ananya", "Arjun", "Meera", "Kabir", "Sneha", "Vikram", "Isha", "Rohan",
         "Divya", "Aditya", "Neha", "Karthik", "Pooja", "Siddharth", "Lakshmi", "Manish", "Tanvi", "Harsh"]
LAST = ["Nair", "Sharma", "Iyer", "Verma", "Reddy", "Patel", "Singh", "Menon", "Gupta", "Das",
        "Kulkarni", "Joshi", "Bose", "Rao", "Mehta", "Khan", "Pillai", "Chopra", "Banerjee", "Shetty"]
DEPTS = {"CS": "Computer Science", "EC": "Electronics", "ME": "Mechanical", "CE": "Civil",
         "EE": "Electrical", "IT": "Information Tech"}

_BASE = None


def _base_face():
    global _BASE
    if _BASE is None:
        _BASE = cv2.imread(os.path.join(template.ASSETS, "face_base.jpg"))[20:300, 105:335]
    return _BASE


def face_variant(seed: int, flip: bool | None = None) -> np.ndarray:
    """Different 'people' from one public-domain portrait (crop, flip, tint). Replace with real
    photos in a real deployment."""
    r = np.random.default_rng(seed)
    f = _base_face()
    h, w = f.shape[:2]
    s = r.uniform(0.86, 1.0)
    ch, cw = int(h * s), int(w * s)
    y = int(r.integers(0, h - ch + 1)); x = int(r.integers(0, w - cw + 1))
    out = f[y:y + ch, x:x + cw]
    if (r.random() < 0.5) if flip is None else flip:
        out = out[:, ::-1]
    gains = r.uniform(0.85, 1.15, 3)
    out = np.clip(out.astype(np.float32) * gains * r.uniform(0.9, 1.1), 0, 255).astype(np.uint8)
    return cv2.resize(out, (200, 250), interpolation=cv2.INTER_AREA)


def make_student(rng, expired=False) -> dict:
    code = rng.choice(list(DEPTS))
    today = dt.date.today()
    if expired:
        y, m = today.year - 1, int(rng.integers(1, 13))
    else:
        y, m = today.year + int(rng.integers(1, 4)), int(rng.integers(1, 13))
    return {"name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            "roll": f"GIT{int(rng.integers(21, 26))}{code}{int(rng.integers(1000, 9999))}",
            "dept": DEPTS[code], "valid": f"{m:02d}/{y}", "photo_seed": int(rng.integers(0, 10**6)), "flip": False}


def genuine_card(st: dict, flip=None):
    photo = face_variant(st["photo_seed"], st["flip"] if flip is None else flip)
    # the hash is taken from the same crop the detector will see (inset by 6 px)
    h = utils.phash(photo[6:-6, 6:-6])
    payload = utils.make_payload(st["roll"], st["name"], st["valid"], h)
    return template.render_card(st, photo, payload), photo, payload


# ------------------------------------------------------------------ forgeries
def _patch_field(card, field, text, rng, forger_font=True, flat=True):
    x0, y0, x1, y1 = C.REGIONS[field]
    bg = np.median(card[y0:y1, 640:660].reshape(-1, 3), axis=0)  # right margin of the row = paper colour
    card[y0 - 2:y1 + 2, x0 - 2:x1 + 2] = bg
    from PIL import ImageDraw
    pil = Image.fromarray(cv2.cvtColor(card, cv2.COLOR_BGR2RGB))
    tx, ty, fs = C.FIELD_TEXT[field]
    ImageDraw.Draw(pil).text((tx + int(rng.integers(-1, 2)), ty + int(rng.integers(-1, 2))), text,
                             font=template.font(fs, forger=forger_font), fill=(25, 30, 45))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def forge(kind: str, st: dict, rng) -> np.ndarray:
    card, photo, payload = genuine_card(st)
    if kind == "photo_swap":
        other = face_variant(st["photo_seed"] + 777, flip=True)
        # foreign photo: different source -> pre-compressed / re-scaled
        small = cv2.resize(other, (130, 160), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 45])
        other = cv2.resize(cv2.imdecode(enc, 1), (200, 250), interpolation=cv2.INTER_LINEAR)
        x0, y0, x1, y1 = C.REGIONS["photo"]
        card[y0:y1, x0:x1] = other
    elif kind == "text_edit_name":
        new = f"{rng.choice(FIRST)} {rng.choice(LAST)}".upper()
        card = _patch_field(card, "name", new, rng, forger_font=True)
    elif kind == "text_edit_roll":
        roll = list(st["roll"])
        i = int(rng.integers(7, 11))
        roll[i] = str((int(roll[i]) + int(rng.integers(1, 9))) % 10) if roll[i].isdigit() else roll[i]
        card = _patch_field(card, "roll", "".join(roll), rng, forger_font=False)
    elif kind == "text_edit_valid":
        y = dt.date.today().year + 3
        card = _patch_field(card, "valid", f"{int(st['valid'][:2]):02d}/{y}", rng, forger_font=False)
    elif kind == "forged_qr":
        # a from-scratch card: consistent data, own photo hash, QR signed with the WRONG key
        photo = face_variant(st["photo_seed"] + 5)
        h = utils.phash(photo[6:-6, 6:-6])
        payload = utils.make_payload(st["roll"], st["name"], st["valid"], h, secret_ok=False)
        card = template.render_card(st, photo, payload)
    elif kind == "no_qr":
        x0, y0, x1, y1 = C.REGIONS["qr"]
        card[y0:y1, x0:x1] = (250, 246, 244)       # BGR paper colour
    elif kind == "photocopy":
        g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = np.clip((g - 90) * 1.7 + 110, 0, 255)
        g += rng.normal(0, 12, g.shape)
        g = cv2.GaussianBlur(g, (0, 0), 1.0)
        card = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif kind == "fake_template":
        bad = dict(st)
        photo = face_variant(st["photo_seed"] + 9)
        h = utils.phash(photo[6:-6, 6:-6])
        payload = utils.make_payload(st["roll"], st["name"], st["valid"], h, secret_ok=False)
        card = template.render_card(bad, photo, payload)
        card[0:112] = card[0:112][..., ::-1]                         # wrong header colour
        sx0, sy0, sx1, sy1 = C.REGIONS["seal"]
        card[sy0:sy1, sx0:sx1] = (200, 200, 200)                     # no colour seal
        bx0, by0, bx1, by1 = C.REGIONS["band"]
        card[by0:by1, bx0:bx1] = (250, 246, 244)                     # no guilloche band
    elif kind == "recapture":
        h, w = card.shape[:2]
        sm = cv2.resize(card, (int(w * 0.62), int(h * 0.62)), interpolation=cv2.INTER_AREA)
        yy, xx = np.mgrid[0:sm.shape[0], 0:sm.shape[1]].astype(np.float32)
        moire = 1 + 0.10 * np.sin(2 * np.pi * (xx * 0.31 + yy * 0.12)) + 0.06 * np.sin(2 * np.pi * (xx * 0.07 + yy * 0.33))
        sm = np.clip(sm.astype(np.float32) * moire[..., None], 0, 255)
        gl = np.exp(-(((xx - sm.shape[1] * 0.7) ** 2 + (yy - sm.shape[0] * 0.25) ** 2) / (2 * 70 ** 2)))
        sm = np.clip(sm + 55 * gl[..., None], 0, 255).astype(np.uint8)
        card = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
    elif kind == "genuine_blurry":
        card = cv2.GaussianBlur(card, (0, 0), 4.5)
    # genuine, genuine_expired: untouched
    return card


# ------------------------------------------------------------------ capture simulation
def _background(rng, w, h):
    base = np.array(rng.choice([[60, 70, 80], [40, 90, 130], [120, 130, 140], [35, 35, 38], [90, 120, 90]]), np.float32)
    bg = np.ones((h, w, 3), np.float32) * base
    noise = cv2.GaussianBlur(rng.normal(0, 10, (h, w)).astype(np.float32), (0, 0), 6)
    return bg + noise[..., None] * 2.5


def capture(card: np.ndarray, rng, mode="photo", forged=False) -> bytes:
    """Return JPEG bytes. mode: 'scan' (flat-bed) or 'photo' (phone camera on a desk)."""
    h, w = card.shape[:2]
    rad = 26                                   # rounded card corners
    rm = np.full((h, w), 255, np.uint8)
    for (cx, cy, sx, sy) in [(rad, rad, 0, 0), (w - rad, rad, 1, 0), (rad, h - rad, 0, 1), (w - rad, h - rad, 1, 1)]:
        yy, xx = np.mgrid[0:h, 0:w]
        corner = ((xx < rad) if sx == 0 else (xx > w - rad)) & ((yy < rad) if sy == 0 else (yy > h - rad))
        rm[corner & (np.hypot(xx - cx, yy - cy) > rad)] = 0

    if mode == "scan":
        W, H = 1000, 700
        bg = np.full((H, W, 3), 250, np.float32)
        s = rng.uniform(0.95, 1.05)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-1.2, 1.2), s)
        M[:, 2] += [(W - w) / 2, (H - h) / 2]
        src = card; ang_mask = rm
        out_card = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR)
        out_mask = cv2.warpAffine(ang_mask, M, (W, H), flags=cv2.INTER_LINEAR)
        blur, sigma, q = rng.uniform(0.3, 0.7), rng.uniform(0.8, 2.0), int(rng.integers(82, 94))
        light = np.ones((H, W), np.float32)
    else:
        W, H = 1280, 960
        bg = _background(rng, W, H)
        sc = rng.uniform(0.78, 0.92) * W / w
        cw, ch = w * sc, h * sc
        cx, cy = W / 2 + rng.uniform(-30, 30), H / 2 + rng.uniform(-30, 30)
        ang = np.deg2rad(rng.uniform(-7, 7))
        corners = np.array([[-cw / 2, -ch / 2], [cw / 2, -ch / 2], [cw / 2, ch / 2], [-cw / 2, ch / 2]])
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        dst = (corners @ R.T + [cx, cy] + rng.uniform(-0.025, 0.025, (4, 2)) * [cw, ch]).astype(np.float32)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        M = cv2.getPerspectiveTransform(src, dst)
        out_card = cv2.warpPerspective(card, M, (W, H), flags=cv2.INTER_LINEAR)
        out_mask = cv2.warpPerspective(rm, M, (W, H), flags=cv2.INTER_LINEAR)
        blur, sigma, q = rng.uniform(0.5, 1.1), rng.uniform(1.5, 3.2), int(rng.integers(72, 92))
        gx = rng.uniform(-0.12, 0.12); gy = rng.uniform(-0.12, 0.12)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        light = 1.0 + gx * (xx / W - .5) * 2 + gy * (yy / H - .5) * 2
        # soft shadow under the card
        sh = cv2.GaussianBlur(out_mask.astype(np.float32) / 255, (0, 0), 9)
        sh = np.roll(sh, (8, 8), axis=(0, 1))
        bg = bg * (1 - 0.35 * sh[..., None])

    a = (out_mask.astype(np.float32) / 255)[..., None]
    img = out_card.astype(np.float32) * a + bg * (1 - a)
    img *= light[..., None]
    img = cv2.GaussianBlur(img, (0, 0), blur)
    img += rng.normal(0, sigma, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    kw = {}
    if forged and rng.random() < 0.4:                      # careless forger leaves editor metadata
        ex = Image.Exif(); ex[0x0131] = "Adobe Photoshop 25.1 (Windows)"
        kw["exif"] = ex.tobytes()
    pil.save(buf, "JPEG", quality=q, **kw)
    return buf.getvalue()
