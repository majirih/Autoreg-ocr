from pathlib import Path
import json

import traceback
from fastapi import status

from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from utils import load_doc, run_ocr
from extractors import extract_fields

MAX_BYTES = 20 * 1024 * 1024

app = FastAPI(title="AutoReg OCR API", version="0.1.0")

BASE_DIR = Path(__file__).resolve().parent
OUT_PATH = BASE_DIR / "out.json"


def append_result_to_out_json(record: dict) -> None:
    """
    Append a single OCR result to out.json as a list of records.
    Each record can include filename and extracted fields.
    """
    try:
        if OUT_PATH.exists():
            try:
                data = json.loads(OUT_PATH.read_text(encoding="utf-8"))
                if not isinstance(data, list):
                    data = []
            except json.JSONDecodeError:
                data = []
        else:
            data = []

        data.append(record)
        OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as e:
        # basic debug log, so it does not crash the API if writing fails
        print("Failed to write to out.json:", e)
        
class OCRResponse(BaseModel):
    vin: Optional[str]
    pin: Optional[str]                  
    registration_number: Optional[str]
    engine_number: Optional[str]        
    owner_name: Optional[str]
    raw_text_preview: Optional[str]

@app.post("/ocr", response_model=OCRResponse)
async def ocr_endpoint(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="File too large")
    try:
        images = load_doc(content, file.filename)
        if not images:
            raise RuntimeError("No pages/images were loaded from the file")
        text = run_ocr(images)               # <-- OCR step
        
        fields = extract_fields(text)
        append_result_to_out_json({
    "file": file.filename,
    **fields,
    })

        return OCRResponse(**fields)
    except Exception as e:
        print("=== OCR ERROR ===")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    
@app.get("/")
def root():
    return {"ok": True, "message": "AutoReg OCR is running. Use POST /ocr"}
