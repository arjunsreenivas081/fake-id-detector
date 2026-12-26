"""Locate the card in a photo/scan and rectify it to the canonical 856x540 view."""
import cv2
import numpy as np

from . import config as C
from .template import reference_card


def order_quad(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _sides(q):
    return (np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1]),
            np.linalg.norm(q[2] - q[3]), np.linalg.norm(q[3] - q[0]))


def _fit_quad(cnt, quad):
    """Fit a line to each card edge and intersect them: removes the bias of rounded corners."""
    pts = cnt.reshape(-1, 2).astype(np.float32)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 10:
            return quad
        n = np.array([-d[1], d[0]], np.float32) / L
        t = ((pts - a) @ d) / (L * L)
        dist = np.abs((pts - a) @ n)
        m = (t > 0.2) & (t < 0.8) & (dist < 0.04 * L + 4)
        if m.sum() < 15:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(pts[m], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], np.float32), np.array([vx, vy], np.float32)))
    out = []
    for i in range(4):
        p1, d1 = lines[i - 1]
        p2, d2 = lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-4:
            return quad
        t = np.linalg.solve(A, p2 - p1)
        out.append(p1 + t[0] * d1)
    out = np.array(out, np.float32)
    if np.max(np.linalg.norm(out - quad, axis=1)) > 0.06 * max(_sides(quad)):
        return quad
    return out


def _to_quad(cnt):
    q = _to_quad0(cnt)
    return _fit_quad(cnt, q)


def _to_quad0(cnt):
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.10, 19):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return order_quad(ap)
    return order_quad(cv2.boxPoints(cv2.minAreaRect(hull)))


def _candidates(img):
    h, w = img.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    masks = []
    e = cv2.Canny(g, 40, 120)
    masks.append(cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2))
    _, o = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks += [o, 255 - o]
    # colour distance from the image border (background) colour
    border = np.concatenate([img[:6].reshape(-1, 3), img[-6:].reshape(-1, 3),
                             img[:, :6].reshape(-1, 3), img[:, -6:].reshape(-1, 3)])
    bg = np.median(border, 0)
    dist = np.linalg.norm(img.astype(np.float32) - bg, axis=2)
    masks.append((dist > 28).astype(np.uint8) * 255)
    # low-contrast case: white-ish card on a white scanner bed
    sm = cv2.GaussianBlur(dist, (0, 0), 3)
    masks.append((sm > 4.5).astype(np.uint8) * 255)
    out = []
    for gi, m in enumerate(masks):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in sorted(cs, key=cv2.contourArea, reverse=True)[:3]:
            if cv2.contourArea(c) < 0.12 * h * w:
                continue
            q = _to_quad(c)
            sd = _sides(q)
            long_, short = max(sd[0], sd[2], sd[1], sd[3]), min(sd)
            if short <= 0:
                continue
            ar = long_ / short
            area = cv2.contourArea(q)
            fill = cv2.contourArea(c) / max(area, 1)
            touch = int((q[:, 0] < 3).sum() + (q[:, 0] > w - 4).sum() + (q[:, 1] < 3).sum() + (q[:, 1] > h - 4).sum())
            if 1.3 < ar < 1.9 and area < 0.98 * h * w and touch < 3:
                score = (1 - abs(ar - C.ASPECT) / 0.5) + 0.6 * fill + area / (h * w) - 0.5 * touch
                if gi == len(masks) - 1:
                    score -= 2.0                      # low-contrast mask only as a last resort
                out.append((score, q))
    return out


def _header_error(warp_gray_small, ref_small):
    return float(np.mean(np.abs(warp_gray_small - ref_small)))


def find_card(img: np.ndarray):
    """Returns (rectified BGR 856x540, quad in original image px (4x2), info dict)."""
    H0, W0 = img.shape[:2]
    scale = 1000.0 / max(H0, W0) if max(H0, W0) > 1000 else 1.0
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img
    cands = _candidates(small)
    info = {"method": "contour", "card_found": True}
    if cands:
        quad = max(cands, key=lambda t: t[0])[1] / scale
    else:
        ar = max(W0, H0) / min(W0, H0)
        if 1.3 < ar < 1.9:                                     # already a tight crop / flat-bed scan
            quad = np.array([[0, 0], [W0 - 1, 0], [W0 - 1, H0 - 1], [0, H0 - 1]], np.float32)
            info["method"] = "whole-image"
        else:
            info["card_found"] = False
            quad = np.array([[0, 0], [W0 - 1, 0], [W0 - 1, H0 - 1], [0, H0 - 1]], np.float32)
            info["method"] = "none"
    ref = cv2.resize(cv2.cvtColor(reference_card(), cv2.COLOR_BGR2GRAY), (86, 54)).astype(np.float32)
    dst = np.float32([[0, 0], [C.CARD_W - 1, 0], [C.CARD_W - 1, C.CARD_H - 1], [0, C.CARD_H - 1]])
    quads = [q / scale for _, q in sorted(cands, key=lambda t: -t[0])[:5]] if cands else [quad]
    best = None
    for q0 in quads:
        sd = _sides(q0)
        if (sd[0] + sd[2]) < (sd[1] + sd[3]):                 # portrait -> rotate corner order
            q0 = np.roll(q0, -1, axis=0)
        for rot in (0, 2):                                     # try upside-down too
            q = np.roll(q0, -rot, axis=0)
            M = cv2.getPerspectiveTransform(q, dst)
            w = cv2.warpPerspective(img, M, (C.CARD_W, C.CARD_H), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            gs = cv2.resize(cv2.cvtColor(w, cv2.COLOR_BGR2GRAY), (86, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
            a, b = (gs - gs.mean()) / (gs.std() + 1e-6), (ref - ref.mean()) / (ref.std() + 1e-6)
            err = float(np.mean(np.abs(a - b)))
            if best is None or err < best[0]:
                best = (err, w, q, M)
    info["card_px_width"] = float(max(_sides(best[2])))
    info["align_err"] = best[0]
    _, warped, quad, M = best
    warped, ecc = refine(warped)
    info["ecc"] = ecc
    return warped, quad, info


_STATIC_MASK = None


def _static_mask():
    global _STATIC_MASK
    if _STATIC_MASK is None:
        m = np.zeros((C.CARD_H, C.CARD_W), np.uint8)
        for k in ("header_flat", "footer", "band"):
            x0, y0, x1, y1 = C.REGIONS[k]
            m[y0:y1, x0:x1] = 255
        m[0:120, :] = 255
        m[498:, :] = 255
        for k in ("name", "roll", "dept", "valid", "qr", "photo"):
            x0, y0, x1, y1 = C.REGIONS[k]
            m[y0 - 4:y1 + 4, x0 - 4:x1 + 4] = 0
        _STATIC_MASK = m
    return _STATIC_MASK


def refine(warped):
    """Sub-pixel alignment of the rectified card to the reference using ECC on static areas."""
    try:
        ref = cv2.cvtColor(reference_card(), cv2.COLOR_BGR2GRAY)
        cur = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        k = 0.5
        r = cv2.GaussianBlur(cv2.resize(ref, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 1.2)
        c = cv2.GaussianBlur(cv2.resize(cur, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 1.2)
        m = cv2.resize(_static_mask(), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        W = np.eye(2, 3, dtype=np.float32)
        cc, W = cv2.findTransformECC(r, c, W, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), m, 5)
        if cc < 0.5:
            return warped, float(cc)
        # reject implausible corrections (ECC can lock onto the periodic watermark)
        if np.abs(W[:, 2] / k).max() > 12 or np.abs(W[:, :2] - np.eye(2)).max() > 0.03:
            return warped, float(cc)
        W2 = W.copy(); W2[:, 2] /= k
        out = cv2.warpAffine(warped, W2, (C.CARD_W, C.CARD_H),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        return out, float(cc)
    except cv2.error:
        return warped, 0.0
