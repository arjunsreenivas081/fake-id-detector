"""Streamlit demo:  streamlit run app.py"""
import json
import os

import cv2
import streamlit as st

from idcheck import ocr
from idcheck.pipeline import analyze

st.set_page_config(page_title="Fake ID Card Detector", page_icon="🪪", layout="wide")

STYLE = {
    "Genuine": ("#1b8a3a", "✅", "All security checks passed and the signed QR code is verified."),
    "Suspicious": ("#d98200", "⚠️", "Could not confirm this card. Send for manual inspection."),
    "Fake": ("#c62828", "⛔", "Strong evidence of forgery or tampering. Do not admit."),
}
ICON = {"fail": "🔴", "warn": "🟠", "pass": "🟢", "skip": "⚪"}

st.markdown(
    """<style>
    .verdict{border-radius:14px;padding:18px 24px;color:#fff;margin-bottom:8px}
    .verdict h1{margin:0;font-size:2.4rem;color:#fff}
    .verdict p{margin:4px 0 0 0;font-size:1.05rem;opacity:.95}
    </style>""", unsafe_allow_html=True)

st.title("🪪 Fake ID Card Detector")
st.caption("Upload a photo or scan of a Greenfield Institute of Technology student card. "
           "Verdict = Genuine / Suspicious / Fake, with reasons.")

with st.sidebar:
    st.header("Input")
    src = st.radio("Source", ["Upload image", "Use camera", "Sample gallery"], index=0)
    st.markdown("---")
    st.caption(f"OCR engine: **{ocr.engine_name()}**")
    st.markdown("**How it decides**\n"
                "- Signed QR code (HMAC) + photo fingerprint\n"
                "- Printed text vs QR record (OCR)\n"
                "- Template, logo, colour seal, guilloche band\n"
                "- Font fidelity & background-texture patching\n"
                "- Moire / re-capture, photocopy, editor metadata\n"
                "- Blur-aware: unreadable images are *Suspicious*, never silently *Genuine*")

data, label = None, None
if src == "Upload image":
    up = st.file_uploader("ID card image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up:
        data, label = up.getvalue(), up.name
elif src == "Use camera":
    cam = st.camera_input("Hold the card flat, fill the frame")
    if cam:
        data, label = cam.getvalue(), "camera"
else:
    folder = "samples"
    files = sorted(f for f in os.listdir(folder) if f.endswith((".jpg", ".png"))) if os.path.isdir(folder) else []
    if not files:
        st.info("No samples yet. Run `python generate_samples.py --n 3 --out samples` first.")
    else:
        pick = st.selectbox("Sample card (file name hints at the forgery type)", files)
        data, label = open(os.path.join(folder, pick), "rb").read(), pick

if data:
    with st.spinner("Analysing…"):
        res = analyze(data)
    colr, icon, blurb = STYLE[res["verdict"]]
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown(f"<div class='verdict' style='background:{colr}'><h1>{icon} {res['verdict'].upper()}</h1>"
                    f"<p>{blurb}</p></div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk score", f"{res['risk']*100:.0f}%")
        c2.metric("Authenticity", f"{res['authenticity']*100:.0f}%")
        c3.metric("Time", f"{res['seconds']:.1f}s")

        if res["reasons"]:
            st.subheader("Why")
            for r in res["reasons"]:
                st.markdown(f"{ICON[r['severity']]} **{r['title']}** — {r['text']}")
        else:
            st.success("No anomalies found. Passed checks are listed below.")

        qr, ocr_f = res["fields"]["qr"], res["fields"]["ocr"]
        if qr or ocr_f:
            st.subheader("Extracted data")
            cols = st.columns(2)
            with cols[0]:
                st.caption("Printed on card (OCR)")
                st.json(ocr_f)
            with cols[1]:
                st.caption("Signed QR record")
                st.json({k: v for k, v in qr.items() if k != "photo_hash"} if qr else {"QR": "not verified"})
    with right:
        tab1, tab2, tab3 = st.tabs(["Annotated card", "Detected outline", "Original rectified"])
        tab1.image(cv2.cvtColor(res["images"]["card"], cv2.COLOR_BGR2RGB), width="stretch",
                   caption="Red = failed check, orange = warning")
        tab2.image(cv2.cvtColor(res["images"]["outline"], cv2.COLOR_BGR2RGB), width="stretch")
        tab3.image(cv2.cvtColor(res["images"]["rectified"], cv2.COLOR_BGR2RGB), width="stretch")

    with st.expander("All checks"):
        for c in res["checks"]:
            st.markdown(f"{ICON[c['status']]} **{c['title']}** &nbsp; risk `{c['risk']:.2f}` · weight `{c['weight']}`  \n{c['detail']}")
    out = {k: v for k, v in res.items() if k != "images"}
    st.download_button("Download JSON report", json.dumps(out, indent=2, default=str),
                       file_name=f"report_{os.path.splitext(label)[0]}.json", mime="application/json")
else:
    st.info("Choose an image to begin. Tip: generate test cards with `python generate_samples.py --n 3 --out samples`.")
