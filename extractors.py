import re
from typing import Dict, Optional, List
from rapidfuzz import process, fuzz

# VIN: 17 chars, exclude I, O, Q
VIN_PATTERN = r"\b([A-HJ-NPR-Z0-9]{17})\b"

# Nigerian plates often appear like: ABC-123DE or ABC 123 DE
PLATE_PATTERN = r"\b([A-Z]{2,3}[- ]?\d{1,3}[- ]?[A-Z]{2,3})\b"

OWNER_HINTS: List[str] = [
    "owner name",
    "registered owner",
    "name of owner",
    "vehicle owner",
    "registered to",
    "issued to",
    "owner",
]

VIN_LABELS: List[str] = ["vin", "chassis no", "chassis number"]
REG_LABELS: List[str] = ["reg no", "registration no", "plate no", "plate number", "registration number"]

def _clean_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z\s\.\-']", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name

def _label_capture(lines: List[str], labels: List[str], take_tokens: int = 5) -> Optional[str]:
    # Try to capture the next few tokens after a label like "VIN:" or "Reg No:"
    for i, line in enumerate(lines):
        lower = line.lower()
        match = process.extractOne(lower, labels, scorer=fuzz.partial_ratio)
        if match and match[1] >= 80:
            # 1) same line after colon
            parts = line.split(":")
            if len(parts) > 1 and parts[1].strip():
                v = parts[1].strip()
                return v
            # 2) next line if present
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                return nxt
    return None

def find_vin(text: str) -> Optional[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Try VIN label capture first
    labeled = _label_capture(lines, VIN_LABELS, take_tokens=3)
    if labeled:
        # pick the first VIN-looking token within that snippet
        m = re.search(VIN_PATTERN, labeled.replace(" ", "").upper())
        if m:
            return m.group(1)

    # Fallback: global search
    m = re.search(VIN_PATTERN, text.replace(" ", "").upper())
    if m:
        return m.group(1)
    return None

def find_plate(text: str) -> Optional[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Try label capture first
    labeled = _label_capture(lines, REG_LABELS, take_tokens=4)
    if labeled:
        m = re.search(PLATE_PATTERN, labeled.upper())
        if m:
            val = m.group(1)
            val = re.sub(r"\s+", "", val)
            return val

    # Fallback: global search
    m = re.search(PLATE_PATTERN, text.upper())
    if m:
        val = m.group(1)
        val = re.sub(r"\s+", "", val)
        return val
    return None

def find_owner(text: str) -> Optional[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    lower_lines = [ln.lower() for ln in lines]

    # Fuzzy label capture
    for i, low in enumerate(lower_lines):
        match = process.extractOne(low, OWNER_HINTS, scorer=fuzz.partial_ratio)
        if match and match[1] >= 80:
            same = lines[i]
            parts = same.split(":")
            if len(parts) > 1 and parts[1].strip():
                return _clean_name(parts[1])
            if i + 1 < len(lines):
                return _clean_name(lines[i + 1])

    # Naive fallback: two or three capitalized words
    m = re.search(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){1,2})\b", text)
    if m:
        return m.group(1).strip()

    return None

def extract_fields(text: str) -> Dict[str, Optional[str]]:
    return {
        "vin": find_vin(text),
        "registration_number": find_plate(text),
        "owner_name": find_owner(text),
        "raw_text_preview": " ".join(text.split()[:60]),
    }
