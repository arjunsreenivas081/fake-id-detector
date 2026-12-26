"""Shared constants: card layout, secrets, thresholds.

The layout is for the demo "Greenfield Institute of Technology" student card.
To adapt the detector to a real campus: replace the layout, the reference
template (template.py) and the secret/verification scheme.
"""
import os

CARD_W, CARD_H = 856, 540          # ISO/IEC 7810 ID-1 ratio (85.6 x 54 mm) at 10 px/mm
ASPECT = CARD_W / CARD_H

INSTITUTE = "GREENFIELD INSTITUTE OF TECHNOLOGY"
PREFIX = "GIT1"                    # QR payload version tag
# DEMO ONLY. A production system should use public-key signatures (e.g. Ed25519)
# so verification devices never hold a secret able to mint cards.
SECRET = os.environ.get("IDCHECK_SECRET", "hackathon-demo-secret").encode()

ROLL_RE = r"^GIT\d{2}(CS|EC|ME|CE|EE|IT)\d{4}$"
DATE_RE = r"^(0[1-9]|1[0-2])/(20\d{2})$"

# Regions as (x0, y0, x1, y1) on the rectified 856x540 card.
REGIONS = {
    "header":      (0, 0, 856, 112),
    "header_flat": (140, 4, 840, 20),     # flat navy strip used for recapture analysis
    "logo":        (28, 12, 116, 100),
    "photo":       (40, 150, 240, 400),
    "seal":        (688, 150, 818, 280),  # hologram-like colour seal
    "qr":          (660, 306, 832, 478),
    "band":        (268, 412, 652, 466),  # security guilloche + microtext band
    "footer":      (0, 498, 856, 540),
    "name":        (268, 158, 660, 202),
    "roll":        (268, 223, 660, 267),
    "dept":        (268, 288, 660, 332),
    "valid":       (268, 353, 660, 397),
}
FIELD_LABELS = {"name": "NAME", "roll": "ROLL NO.", "dept": "DEPARTMENT", "valid": "VALID TILL"}
FIELD_ORDER = ["name", "roll", "dept", "valid"]
# text origin (top-left of glyph box) and font size for each field value
FIELD_TEXT = {k: (272, REGIONS[k][1] + 4, 28) for k in FIELD_ORDER}

NAVY = (20, 50, 110)
GOLD = (212, 170, 60)
PAPER = (244, 246, 250)

# Verdict thresholds on the combined risk score (0..1)
FAKE_AT = 0.65
SUSPICIOUS_AT = 0.30
