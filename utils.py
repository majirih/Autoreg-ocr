# utils.py (WeasyPrint stub + PIL/PDFium pipeline)
import sys, types
try:
    import weasyprint  # noqa: F401
except Exception:
    weasy_stub = types.ModuleType("weasyprint")
    class HTML:
        def __init__(self, *a, **kw):
            raise RuntimeError("WeasyPrint not available (stub).")
    weasy_stub.HTML = HTML
    sys.modules["weasyprint"] = weasy_stub

import numpy as np
from typing import Union, List
import re
from io import BytesIO
from PIL import Image
import pypdfium2 as pdfium
from doctr.models import ocr_predictor  
from PIL import Image, ImageOps, ImageFilter

# Load OCR model once
_model = ocr_predictor(
    det_arch="db_resnet50",
    reco_arch="crnn_vgg16_bn",
    pretrained=True,
    pretrained_backbone=True,
)

DPI = 300  # was 200; 300 improves recognition

def _preprocess(im: Image.Image) -> Image.Image:
    # 1) convert to L (grayscale) + autocontrast to pop text
    g = ImageOps.autocontrast(im.convert("L"))
    # 2) small median denoise to kill speckles
    g = g.filter(ImageFilter.MesdianFilter(size=3))
    # 3) light unsharp to crisp edges
    g = g.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3))
    # return back as 3-channel RGB
    return Image.merge("RGB", [g, g, g])

def _load_images_from_pdf_bytes(data: bytes, dpi: int = DPI):
    imgs = []
    pdf = pdfium.PdfDocument(BytesIO(data))
    scale = dpi / 72.0
    for page in pdf:
        pil = page.render(scale=scale).to_pil().convert("RGB")
        imgs.append(_preprocess(pil))
    return imgs

def _load_images_from_pdf_path(path: str, dpi: int = DPI):
    imgs = []
    pdf = pdfium.PdfDocument(path)
    scale = dpi / 72.0
    for page in pdf:
        pil = page.render(scale=scale).to_pil().convert("RGB")
        imgs.append(_preprocess(pil))
    return imgs

def _load_images_from_image_bytes(data: bytes):
    im = Image.open(BytesIO(data)).convert("RGB")
    return [_preprocess(im)]

def _load_images_from_image_path(path: str):
    im = Image.open(path).convert("RGB")
    return [_preprocess(im)]

def load_doc(path_or_bytes: Union[str, bytes], filename: str) -> List[Image.Image]:
    if isinstance(path_or_bytes, bytes):
        if filename.lower().endswith(".pdf"):
            return _load_images_from_pdf_bytes(path_or_bytes)
        else:
            return _load_images_from_image_bytes(path_or_bytes)
    else:
        if path_or_bytes.lower().endswith(".pdf"):
            return _load_images_from_pdf_path(path_or_bytes)
        else:
            return _load_images_from_image_path(path_or_bytes)

def run_ocr(images):
    np_images = []
    for im in images:
        im = im.convert("RGB")
        arr = np.array(im)
        if arr.ndim == 2:
            arr = np.stack([arr]*3, axis=-1)
        np_images.append(arr.astype("uint8"))
    result = _model(np_images)
    # ...build text as before...

    lines = []
    for page in result.pages:
        for block in page.blocks:
            for line in block.lines:
                words = [w.value for w in line.words]
                if words:
                    lines.append(" ".join(words))
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text