import re
from typing import Optional
from typing import Dict, List 
from rapidfuzz import process, fuzz 

VIN_LEN = 17
VIN_ALLOWED = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")
TRANSLITERATE = {**{str(i): i for i in range(10)},
                 **{c: v for c, v in zip(
                     "ABCDEFGHJKLMNPRSTUVWXYZ",
                     [1,2,3,4,5,6,7,8,9,1,2,3,4,5,7,8,9,2,3,4,5,6,7,8,9]
                 )}}
VIN_WEIGHTS = [8,7,6,5,4,3,2,10,0,9,8,7,6,5,4,3,2]  # pos 9 is check (weight 0)

def find_pin(text: str) -> Optional[str]:
    """
    Find the numeric PIN in AutoReg documents (usually 17 digits).
    """
    # Search for any 17–18 digit numeric string
    matches = re.findall(r"\b\d{17,18}\b", text)
    if matches:
        # choose the first or the one near "PIN"
        for m in matches:
            if "pin" in text.lower().split(m.lower())[0][-10:].lower():
                return m
        return matches[0]
    return None

STRICT_PLATE = re.compile(r"\b[A-Z]{3}\d{3}[A-Z]{2}\b")

def find_plate(text: str) -> Optional[str]:
    """
    Find Nigerian license plate pattern like BDG635GI or KSF123AB.
    """
    text = text.upper().replace(" ", "").replace("-", "")
    # look near keywords first
    plate_keywords = ["REG", "REGISTRATION", "REG. NO", "LICENCE", "LICENSE"]
    for kw in plate_keywords:
        idx = text.find(kw)
        if idx != -1:
            snippet = text[idx:idx+40]  # small window after keyword
            match = re.search(r"[A-Z]{3}\d{3}[A-Z]{2}", snippet)
            if match:
                return match.group(0)
    # fallback: global search
    match = STRICT_PLATE.search(text)
    return match.group(0) if match else None

def find_engine_number(text: str) -> Optional[str]:
    """
    Find engine number, usually alphanumeric like G4PGL0106498.
    """
    text = text.upper().replace("ENGINE NO", "ENGINE").replace("ENG NO", "ENGINE")
    # look near "ENGINE"
    engine_keywords = ["ENGINE", "ENG"]
    for kw in engine_keywords:
        idx = text.find(kw)
        if idx != -1:
            snippet = text[idx:idx+30]
            match = re.search(r"[A-Z0-9]{6,15}", snippet)
            if match:
                return match.group(0)
    # fallback: longest alphanumeric 8–15 chars
    matches = re.findall(r"\b[A-Z0-9]{8,15}\b", text)
    return max(matches, key=len) if matches else None

def find_owner(text: str) -> Optional[str]:
    """
    Find owner name line, usually after 'Owner's Name:' or 'Owner:'.
    """
    owner_line = re.search(r"Owner[’'`s]*\s*Name[:\s-]*([A-Z0-9 ,.&'-]+)", text, re.IGNORECASE)
    if owner_line:
        candidate = owner_line.group(1).strip()
        # Clean stop words (Address etc.)
        candidate = re.split(r"Address|File|Reg|Licence|License", candidate)[0].strip()
        return " ".join(candidate.split())
    # fallback: first ALL-CAPS company-like phrase
    caps = re.findall(r"\b[A-Z]{3,}(?: [A-Z]{2,})+\b", text)
    return caps[0] if caps else None

def _vin_with_correct_check_digit(vin: str) -> str:
    """Return vin with the correct check digit at position 9 (index 8)."""
    if len(vin) != 17 or not VIN_ALLOWED.match(vin):
        return vin
    cd = _vin_check_digit(vin)
    if vin[8] == cd:
        return vin
    return vin[:8] + cd + vin[9:]

def _vin_check_digit(vin: str) -> str:
    total = 0
    for i,ch in enumerate(vin):
        val = TRANSLITERATE[ch]
        total += val * VIN_WEIGHTS[i]
    rem = total % 11
    return "X" if rem == 10 else str(rem)

def _vin_is_valid(vin: str) -> bool:
    if len(vin) != 17 or not VIN_ALLOWED.match(vin): return False
    return vin[8] == _vin_check_digit(vin)

# common-safe map (VIN never uses I,O,Q)
VIN_SAFE_MAP = str.maketrans({"O":"0","I":"1","Q":"0"})

# riskier swaps we try ONLY if it fixes the checksum:
VIN_RISKY_SUBS = [
    ("S","5"), ("5","S"),
    ("B","8"), ("8","B"),
    ("Z","2"), ("2","Z"),
    ("G","6"), ("6","G"),
    ("L","1"), ("1","L"),
    ("D","0"), ("0","D"),
]

def vin_validate_and_fix(vin: str) -> dict:
    """
    Return a dict describing VIN validity and any safe correction.
    Keys: raw, is_valid, corrected, reason
    """
    out = {"raw": vin, "is_valid": False, "corrected": None, "reason": None}
    if not vin:
        out["reason"] = "empty"
        return out

    # Already valid?
    if _vin_is_valid(vin):
        out["is_valid"] = True
        return out

    # Fix only the check digit first (safest)
    fixed_cd = _vin_with_correct_check_digit(vin)
    if _vin_is_valid(fixed_cd):
        out.update({"is_valid": True, "corrected": fixed_cd, "reason": "fixed_check_digit"})
        return out

    # Try single risky swap that yields a valid VIN
    repaired = _repair_vin_checksum(vin)
    if repaired and _vin_is_valid(repaired):
        out.update({"is_valid": True, "corrected": repaired, "reason": "single_char_repair"})
        return out

    # Still invalid
    out["reason"] = "invalid_checksum_or_charset"
    return out


def find_vin(text: str) -> Optional[str]:
    # ... your candidate collection & cleaning ...
    cleaned = []  # 17-char, VIN_ALLOWED candidates

    # 1) Prefer exact checksum pass
    for c in cleaned:
        if _vin_is_valid(c):
            return c

    # 2) If only the check digit is wrong, fix it directly
    for c in cleaned:
        fixed_cd = _vin_with_correct_check_digit(c)
        if _vin_is_valid(fixed_cd):
            return fixed_cd

    # 3) Try risky single-char swaps (S↔5, B↔8, Z↔2, L↔1, G↔6, D↔0 ...)
    for c in cleaned:
        fixed = _repair_vin_checksum(c)
        if fixed:
            return fixed

    # 4) Last resort
    return cleaned[0] if cleaned else None

def extract_fields(text: str) -> Dict[str, Optional[str]]:
    chosen_vin = find_vin(text)
    vin_info = vin_validate_and_fix(chosen_vin) if chosen_vin else {"raw": None, "is_valid": False, "corrected": None, "reason": "not_found"}

    return {
        "vin": vin_info.get("corrected") or vin_info.get("raw"),
        "pin": find_pin(text),
        "registration_number": find_plate(text),
        "engine_number": find_engine_number(text),
        "owner_name": find_owner(text),
        "vin_info": vin_info,                       # <- NEW (full detail)
        "raw_text_preview": " ".join(text.split()[:80]),
    }

def _normalize_vin_token(tok: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]","", tok.upper()).translate(VIN_SAFE_MAP)
    return s[:VIN_LEN] if len(s) >= VIN_LEN else s

def _repair_vin_checksum(vin: str) -> Optional[str]:
    # try single-character swaps from the risky list (excluding position 9? we include it; checksum can be X/0-9)
    vin_list = list(vin)
    for i in range(VIN_LEN):
        orig = vin_list[i]
        for a,b in VIN_RISKY_SUBS:
            if orig == a:
                vin_list[i] = b
                cand = "".join(vin_list)
                if VIN_ALLOWED.match(cand) and _vin_is_valid(cand):
                    return cand
        vin_list[i] = orig
    return None

print("_vin_is_valid('KMHD84LCELU092587') ->", _vin_is_valid('KMHD84LCELU092587'))