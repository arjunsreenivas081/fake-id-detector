# 🪪 Fake ID Card Detector

Takes a photo or scan of a campus ID card and returns **Genuine / Suspicious / Fake** with plain-language reasons,
an annotated image and a JSON report. Runs offline on a laptop CPU in about 0.5 s per card.

Target card: the demo *Greenfield Institute of Technology* student ID (photo, name, roll no., department,
validity, colour seal, guilloche band, signed QR). Swap the layout in `idcheck/config.py` and `idcheck/template.py` to adapt it to your campus.

## Quick start (Windows / VS Code)

```powershell
py -3.12 -m venv .venv            # use 3.12; some wheels are not ready for 3.14 yet
.venv\Scripts\activate
pip install -r requirements.txt

python generate_samples.py --n 3 --out samples   # synthetic genuine + forged cards (already included)
streamlit run app.py                              # web demo -> pick "Sample gallery" or upload your own
python detect.py samples\photo_swap_00_photo.jpg  # CLI
python evaluate.py --n 12                         # accuracy report on fresh synthetic data
```

**OCR:** the app uses Tesseract if installed (fastest), else falls back to `rapidocr-onnxruntime` (pip-only, works out of the box).
Optional Tesseract install: `winget install UB-Mannheim.TesseractOCR`, then make sure `tesseract` is on PATH.
If neither OCR engine is available, the OCR-based checks are skipped and the QR/forensic checks still run.

## How it decides

| # | Check | What it catches |
|---|-------|-----------------|
| 1 | **Signed QR code** (HMAC-SHA256) | Cards not issued by the institute, hand-made QR codes (critical → Fake) |
| 2 | **Printed text vs signed QR** (OCR) | Edited name / roll number / expiry |
| 3 | **Photo fingerprint** (DCT pHash stored in the QR) + face present | Photo swaps |
| 4 | **Template match** (header/footer colour ΔE, logo correlation) after perspective rectification + ECC alignment | Wrong design, photocopies, fabricated cards |
| 5 | **Colour-shift seal** (hue coverage) | Photocopies, fake templates |
| 6 | **Guilloche band** (band-pass NCC against the genuine pattern) | Copies, re-prints |
| 7 | **Font fidelity** (render the expected text in the institute font, correlate) | Text edited with another typeface or position |
| 8 | **Background-texture continuity** (noise/texture of each field's background vs. neighbouring gaps) | Patched / overwritten text, even in the right font |
| 9 | **Moiré / re-capture** (periodic energy in flat header area) | Photos of screens |
| 10 | **Metadata** (editor software in EXIF) | Photoshop/Canva/GIMP exports |
| 11 | **Quality & alignment gates** | Blurry, tiny or badly framed images |
| 12 | **Expiry** | Expired but otherwise genuine cards |

**Fusion:** each check yields a risk in 0–1 and a weight; risks are combined with a noisy-OR
(`1 − Π(1 − wᵢ·rᵢ)`). `≥ 0.65` → Fake, `≥ 0.30` → Suspicious. A critical failure (invalid QR signature, clearly different printed text) forces Fake.

**Design principles**
- *Positive evidence required.* A card is only **Genuine** if its signed QR verifies; "nothing looks wrong" alone is not enough.
- *Don't convict on unreliable evidence.* On blurry/misaligned images, fine-detail checks and OCR are down-weighted and the result degrades to **Suspicious – rescan**, never silently Genuine and not a false "Fake".
- *Explainable.* Every flag has a sentence and a highlighted region on the card.

## Results (synthetic benchmark)

Cards are rendered, forged and then "photographed" (perspective, rotation, shadows, blur, noise, JPEG) or "scanned".
12 types × scan/photo, two unseen random seeds (thresholds were tuned on a third seed):

| seed | images | exact verdict | genuine accepted | forgeries flagged | forgery passed as Genuine |
|------|--------|---------------|------------------|-------------------|---------------------------|
| 5    | 384    | 99.5 %        | 100 % (32/32)    | 100 %             | 0                         |
| 777  | 480    | 98.3 %        | 100 % (40/40)    | 100 %             | 0                         |

Forgery types: photo swap, name/roll/expiry edit, forged QR, missing QR, photocopy, fake template, screen re-capture.
Expected verdicts: expired and badly blurred genuine cards and screen re-captures → *Suspicious*; the rest of the forgeries → *Fake*.
The few misses are blurry forged photos that degrade to *Suspicious* (rescan) by design.

> ⚠️ **This is a synthetic benchmark.** The generator and detector share the same template, so real-world accuracy
> will be lower until thresholds are re-tuned on real card photos. Treat the numbers as a regression test, not a field claim.

## Project layout

```
app.py                  Streamlit UI (upload / camera / sample gallery, JSON download)
detect.py               CLI
generate_samples.py     synthetic genuine + forged cards -> samples/ + labels.csv
evaluate.py             confusion matrix, per-check metric stats (--metrics), errors (--errors)
idcheck/
  config.py             layout regions, secret, thresholds
  template.py           renders the genuine card + reference template
  forgery.py            forgery + camera/scan simulation (test data only)
  geometry.py           card detection, perspective rectification, ECC refinement
  checks.py             all individual checks
  ocr.py                Tesseract / RapidOCR wrapper + OCR repair
  pipeline.py           orchestration, verdict logic, annotation
assets/                 fonts + public-domain demo portrait (NASA)
```

## Adapting to a real campus

1. Put your real card template/layout in `config.py` / `template.py` (or load a scan of a blank card as the reference).
2. Have the ID-printing system encode a **signed** payload in the QR. This demo uses an HMAC with a shared secret (`IDCHECK_SECRET`);
   in production use public-key signatures (e.g. Ed25519) so gate devices can verify but never mint cards.
3. Collect 50-100 real genuine card photos from your gates, run `python evaluate.py --dir yourfolder --metrics` and re-tune the thresholds in `checks.py`.

## Limitations / next steps

- Single card design; unknown designs are flagged Fake by the template check.
- Texture check cannot see a patch that was cloned from the card's own background.
- Real moiré, glare and heavy shadows may need threshold tuning; no deep model is used, so no training data is needed but the thresholds are hand-set.
- Ideas: ONNX copy-move/splicing detector as an extra signal, hologram verification from a short video (tilt), live-face matching against the card photo, an audit log for gate staff.
