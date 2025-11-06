from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from utils import load_doc, run_ocr
from extractors import extract_fields

app = FastAPI(title="AutoReg OCR API", version="0.1.0")

class OCRResponse(BaseModel):
    vin: Optional[str]
    pin: Optional[str]                  
    registration_number: Optional[str]
    engine_number: Optional[str]        
    owner_name: Optional[str]
    raw_text_preview: Optional[str]

@app.post("/ocr", response_model=OCRResponse)
async def ocr_endpoint(file: UploadFile = File(...)):
    try:
        content = await file.read()
        images = load_doc(content, file.filename)
        text = run_ocr(images)
        fields = extract_fields(text)
        return OCRResponse(**fields)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {"ok": True, "message": "AutoReg OCR is running. Use POST /ocr"}
