"""
AutoReg OCR Pipeline – Extraction & VIN validation complete; next steps implemented here.

What this module adds:
1) Robust field extraction with regex + fuzzy label matching
2) Confidence scoring per field
3) Normalization (uppercasing, whitespace, date parsing)
4) Nigerian plate, engine no., colour, make, PIN patterns
5) CLI to run on PDFs/Images; outputs JSON + optional CSV append
6) Simple unit-testable architecture

Dependencies (install):
  pip install pypdfium2 opencv-python pillow pytesseract python-dateutil rapidfuzz rich

Optional:
  Tesseract OCR engine must be installed and on PATH.
  Windows: choco install tesseract
  Linux:   sudo apt-get install tesseract-ocr

Usage:
  python autoreg_pipeline.py input.pdf --out out.json --append-csv registry.csv
"""
from __future__ import annotations
import argparse
import dataclasses as dc
import json
import os
import re
from typing import Dict, List, Optional, Tuple

from dateutil import parser as dtparser
from rapidfuzz import fuzz, process as fuzzprocess
from rich import print as rprint

# -----------------------------
# OCR stack
# -----------------------------
try:
    import pypdfium2 as pdfium
except Exception:  # pragma: no cover
    pdfium = None

from PIL import Image
import pytesseract as tesseract
import cv2

# allow overriding tesseract exe (Windows often needs this)
# priority: CLI flag > env var TESSERACT_CMD > default on PATH
_TESS_CMD_ENV = os.environ.get("TESSERACT_CMD")
if _TESS_CMD_ENV:
    tesseract.pytesseract.tesseract_cmd = _TESS_CMD_ENV

# -----------------------------
# Utilities
# -----------------------------
def load_image_or_pdf_page(path: str, dpi: int = 200) -> List[Image.Image]:
    """Return list of PIL images: one per page if PDF, or [image] if raster."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in {".pdf"}:
        if pdfium is None:
            raise RuntimeError("pypdfium2 not installed, cannot render PDF")
        doc = pdfium.PdfDocument(path)
        imgs: List[Image.Image] = []
        for page in doc:
            pil = page.render(scale=dpi / 72).to_pil()
            imgs.append(pil)
        return imgs
    else:
        return [Image.open(path).convert("RGB")]


def preprocess_for_ocr(pil: Image.Image) -> Image.Image:
    """Basic preprocessing to boost OCR quality."""
    import numpy as np
    cvimg = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cvimg, cv2.COLOR_BGR2GRAY)
    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 15
    )
    th = cv2.medianBlur(th, 3)
    th = cv2.resize(th, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(cv2.cvtColor(th, cv2.COLOR_GRAY2RGB))

# -----------------------------
# OCR
# -----------------------------
def run_ocr(pil: Image.Image) -> Tuple[str, List[Dict]]:
    """Return (full_text, boxes) using Tesseract."""
    config = "--oem 3 --psm 6 -l eng"
    try:
        data = tesseract.image_to_data(pil, output_type=tesseract.Output.DICT, config=config)
    except tesseract.TesseractNotFoundError:
        raise SystemExit(
            "Tesseract OCR engine not found. Install it and/or set the path.\n"
            "Windows quick fix: install from https://github.com/UB-Mannheim/tesseract/wiki and then run:\n"
            '  setx TESSERACT_CMD "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"\n'
            "Or pass --tess-cmd to the script."
        )

    lines: Dict[int, List[Tuple[str, float]]] = {}
    for i, txt in enumerate(data["text"]):
        if not txt.strip():
            continue
        conf = float(data["conf"][i]) if data["conf"][i] != "-1" else 0.0
        ln = int(data["line_num"][i])
        lines.setdefault(ln, []).append((txt, conf))
    ordered_lines = [" ".join(tok for tok, _ in lines[k]) for k in sorted(lines.keys())]
    full_text = "\n".join(ordered_lines)
    boxes = [
        dict(
            text=data["text"][i],
            conf=float(data["conf"][i]) if data["conf"][i] != "-1" else 0.0,
            left=int(data["left"][i]),
            top=int(data["top"][i]),
            width=int(data["width"][i]),
            height=int(data["height"][i]),
        )
        for i in range(len(data["text"]))
    ]
    return full_text, boxes

# -----------------------------
# Extraction
# -----------------------------
PLATE_REGEX = re.compile(r"\b[A-Z]{3}\s?\d{3}\s?[A-Z]{2}\b")
VIN_REGEX = re.compile(r"\b[0-9A-HJ-NPR-Z]{17}\b")
ENGINE_REGEX = re.compile(r"\b[A-Z0-9]{5,}\b")
PIN_REGEX = re.compile(r"\b\d{14,20}\b")
COLOUR_WORDS = {"BLACK", "WHITE", "SILVER", "BLUE", "RED", "GREEN", "YELLOW", "GOLD", "GREY", "BROWN", "ORANGE"}

# Label-aware field patterns (non-greedy, stop at next label keyword)
LABEL_STOP = r"(?:owner|address|file\s*number|registration|reg\.?\s*no|vehicle|engine|vin|chassis|pin|colour|color|license\s*fee|licence\s*fee|date|issued|expiry|transaction)"

PAT_OWNER   = re.compile(r"owner[’'` ]?s\s*name[:\s]+(.{3,60}?)\s+" + LABEL_STOP, re.I)
PAT_ADDRESS = re.compile(r"address[:\s]+(.{4,120}?)\s+" + LABEL_STOP, re.I)
PAT_FILE    = re.compile(r"file\s*number[:\s]+([A-Z0-9/-]{3,20})", re.I)       # hyphen is safe (at end of class)
PAT_ENGINE  = re.compile(r"engine(?:\s*(?:number|no|#))?[:\s]+([A-Z0-9-]{4,20})", re.I)
PAT_VIN     = re.compile(r"(?:vin|chassis(?:\s*(?:number|no))?)[:\s]+([0-9A-HJ-NPR-Z]{17})", re.I)
PAT_PIN     = re.compile(r"pin[:\s]+(\d{14,20})", re.I)

# A more forgiving Nigerian plate finder; tolerate OCR glitches
PLATE_LENIENT = re.compile(r"\b([A-Z]{3})\s*([0-9]{3})\s*([A-Z]{1,2})\b", re.I)


LABELS = {
    "owner_name": ["owner's name", "owner", "name of owner"],
    "address": ["address", "owner address"],
    "registration_number": ["registration number", "reg. no", "reg no", "reg number"],
    "license_plate": ["plate", "license", "licence", "vehicle license", "vehicle licence"],
    "engine_number": ["engine number", "engine no", "engine"],
    "vin": ["vin", "chassis number", "chassis no"],
    "vehicle_make": ["make", "vehicle make", "manufacturer"],
    "vehicle_model": ["model", "vehicle model"],
    "colour": ["colour", "color"],
    "pin": ["pin", "pin number"],
    "file_number": ["file number", "file no"],
    "license_fee": ["license fee", "licence fee", "amount paid", "fee"],
}

@dc.dataclass
class Field:
    key: str
    value: Optional[str]
    confidence: float
    source: str


def fuzzy_find_label(line: str) -> Optional[Tuple[str, str, int]]:
    """Attempt to map a line like 'Owner's N4me: ZENITH...' to a LABEL key."""
    clean = line.lower()
    head = clean.split(":")[0][:48]
    best = None
    for key, variants in LABELS.items():
        match, score, _ = fuzzprocess.extractOne(head, variants, scorer=fuzz.WRatio)
        if score >= 80:
            if best is None or score > best[2]:
                best = (key, match, score)
    return best


def normalize_value(key: str, raw: str) -> str:
    s = raw.strip()
    if key in {"owner_name", "address"}:
        return re.sub(r"\s+", " ", s).title()
    if key in {"vehicle_make", "vehicle_model"}:
        return s.upper()
    if key == "colour":
        return s.upper()
    if key == "license_fee":
        s2 = re.sub(r"[^0-9.,]", "", s).replace(",", "")
        return s2
    if key in {"registration_number", "license_plate"}:
        return s.replace(" ", "").pper()
    if key in {"vin", "engine_number", "pin", "file_number"}:
        return s.replace(" ", "").upper()
    return s

def extract_structured(text: str) -> Dict[str, Field]:
    fields: Dict[str, Field] = {}
    up = text.upper()

    def put(key: str, val: str, conf: float, src: str):
        if not val:
            return
        cur = fields.get(key)
        if (cur is None) or (conf > cur.confidence):
            fields[key] = Field(key, normalize_value(key, val), conf, src)

    # 1) Label-aware passes (most reliable)
    for pat, key in [
        (PAT_OWNER, "owner_name"),
        (PAT_ADDRESS, "address"),
        (PAT_FILE, "file_number"),
        (PAT_ENGINE, "engine_number"),
        (PAT_VIN, "vin"),
        (PAT_PIN, "pin"),
    ]:
        for m in pat.finditer(text + " owner"):  # + " owner" ensures LABEL_STOP can match at end
            put(key, m.group(1), 0.95, "label-re")

    # 2) License plate (lenient)
    m = PLATE_LENIENT.search(up)
    if m:
        plate = (m.group(1) + m.group(2) + (m.group(3) or "")).upper()
        put("license_plate", plate, 0.90, "regex-lenient")

    # 3) Fuzzy/regex fallback pass for anything missing
    lines = [l for l in text.splitlines() if l.strip()]
    for ln in lines:
        if ":" in ln:
            key_match = fuzzy_find_label(ln)
            if key_match:
                key, _, score = key_match
                rhs = ln.split(":", 1)[1].strip()
                # stop if rhs accidentally includes another label
                rhs = re.split(LABEL_STOP, rhs, flags=re.I)[0].strip()
                if rhs:
                    put(key, rhs, max(0.80, score / 100.0), "label-fuzzy")

    # 4) Colour (simple dictionary hit)
    for w in COLOUR_WORDS:
        if re.search(fr"\\b{w}\\b", up):
            put("colour", w, 0.75, "lookup")
            break

    # 5) VIN vs PIN reconciliation
    pin = fields.get("pin").value if fields.get("pin") else None
    vin = fields.get("vin").value if fields.get("vin") else None

    # If VIN equals PIN (common OCR overlap) OR VIN fails checksum AND we have a PIN,
    # demote/remove VIN (keep the already-captured PIN).
    if vin:
        ok, _err = validate_vin(vin)
        if (pin and vin == pin) or (not ok and pin):
            # Keep VIN text in 'source' note but prevent it from being used downstream
            fields["vin"] = Field("vin", vin, 0.10, "demoted: probable PIN overlap or checksum fail")

    # 6) Engine number sanity: avoid absurdly long numeric-only picks
    if fields.get("engine_number"):
        eng = fields["engine_number"].value
        if eng and (len(eng) > 20 or eng.isdigit() and len(eng) >= 10):
            # Prefer short alnum near engine label
            m = PAT_ENGINE.search(text)
            if m:
                put("engine_number", m.group(1), 0.80, "label-re-fix")

    return fields



# -----------------------------
# VIN validation
# -----------------------------
VIN_WEIGHTS = {i: w for i, w in enumerate([8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2])}
VIN_MAP = {**{str(i): i for i in range(10)},
           **dict(zip(list("ABCDEFGHJKLMNPRSTUVWXYZ"),
                      [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5,
                       1, 2, 3, 4, 5, 6, 7, 8, 9]))}


def vin_checksum(vin: str) -> str:
    total = 0
    for i, ch in enumerate(vin):
        if i == 8:
            continue
        total += VIN_MAP[ch] * VIN_WEIGHTS[i]
    rem = total % 11
    return "X" if rem == 10 else str(rem)


def validate_vin(vin: str) -> Tuple[bool, Optional[str]]:
    vin = vin.upper()
    if not VIN_REGEX.fullmatch(vin):
        return False, "VIN must be 17 chars [0-9A-HJ-NPR-Z]"
    expected = vin_checksum(vin)
    ok = vin[8] == expected
    return ok, (None if ok else f"Checksum mismatch: expected {expected} at 9th position")

# -----------------------------
# Orchestrator
# -----------------------------
@dc.dataclass
class ExtractResult:
    text: str
    fields: Dict[str, Field]

    def as_json(self) -> Dict[str, dict]:
        return {k: dc.asdict(v) for k, v in self.fields.items()}


def process_path(path: str, dpi: int = 200) -> ExtractResult:
    images = load_image_or_pdf_page(path, dpi=dpi)
    all_text: List[str] = []
    merged_fields: Dict[str, Field] = {}

    for pil in images:
        pre = preprocess_for_ocr(pil)
        text, _ = run_ocr(pre)
        all_text.append(text)
        page_fields = extract_structured(text)
        for k, f in page_fields.items():
            if k not in merged_fields or f.confidence > merged_fields[k].confidence:
                merged_fields[k] = f

    full_text = "\n\n".join(all_text)

    if "vin" in merged_fields and merged_fields["vin"].value:
        ok, err = validate_vin(merged_fields["vin"].value)
        if not ok:
            mf = merged_fields["vin"]
            merged_fields["vin"] = Field(
                "vin", mf.value, confidence=min(mf.confidence, 0.4),
                source=f"{mf.source}; invalid_vin: {err}"
            )

    return ExtractResult(text=full_text, fields=merged_fields)

# -----------------------------
# CLI
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description="AutoReg OCR extractor")
    ap.add_argument("input", help="Path to PDF or image")
    ap.add_argument("--dpi", type=int, default=220)
    ap.add_argument("--out", default="out.json", help="Write JSON result here")
    ap.add_argument("--append-csv", default=None, help="Append to CSV registry file if provided")
    ap.add_argument("--tess-cmd", default=None, help="Path to tesseract executable (overrides env)")
    args = ap.parse_args()

    if args.tess_cmd:
        tesseract.pytesseract.tesseract_cmd = args.tess_cmd

    try:
        res = process_path(args.input, dpi=args.dpi)
    except FileNotFoundError as e:
        rprint(f"[red]File not found:[/red] {e}")
        raise SystemExit(2)

    payload = {"text": res.text, "fields": res.as_json()}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    rprint(f"[green]Saved[/green] → {args.out}")

    if args.append_csv:
        append_csv(args.append_csv, res)


def append_csv(csv_path: str, res: ExtractResult):
    import csv
    cols = [
        "owner_name", "address", "registration_number", "license_plate",
        "engine_number", "vin", "vehicle_make", "vehicle_model",
        "colour", "pin", "file_number", "license_fee"
    ]
    row = {c: (res.fields.get(c).value if res.fields.get(c) else "") for c in cols}
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists:
            w.writeheader()
        w.writerow(row)
    rprint(f"[cyan]Appended[/cyan] → {csv_path}")


if __name__ == "__main__":
    main()
