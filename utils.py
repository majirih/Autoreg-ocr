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

from typing import Union, List
import re
from io import BytesIO
from PIL import Image
import pypdfium2 as pdfium
from doctr.models import ocr_predictor  # safe now that we stubbed weasyprint

# Load OCR model once
_model = ocr_predictor(
    det_arch="db_resnet50",
    reco_arch="crnn_vgg16_bn",
    pretrained=True,
    pretrained_backbone=True,
)

def _load_images_from_pdf_bytes(data: bytes, dpi: int = 200) -> List[Image.Image]:
    """Render a PDF (bytes) to a list of PIL Images using pypdfium2."""
    imgs: List[Image.Image] = []
    pdf = pdfium.PdfDocument(BytesIO(data))
    scale = dpi / 72.0  # 72 dpi base; scale up for readability
    for page in pdf:
        # pypdfium2 >= 4: render() returns a Bitmap -> .to_pil()
        pil_image = page.render(scale=scale).to_pil()
        imgs.append(pil_image.convert("RGB"))
    return imgs

def _load_images_from_pdf_path(path: str, dpi: int = 200) -> List[Image.Image]:
    """Render a PDF (path) to a list of PIL Images using pypdfium2."""
    imgs: List[Image.Image] = []
    pdf = pdfium.PdfDocument(path)
    scale = dpi / 72.0
    for page in pdf:
        pil_image = page.render(scale=scale).to_pil()
        imgs.append(pil_image.convert("RGB"))
    return imgs

def _load_images_from_image_bytes(data: bytes) -> List[Image.Image]:
    img = Image.open(BytesIO(data)).convert("RGB")
    return [img]

def _load_images_from_image_path(path: str) -> List[Image.Image]:
    img = Image.open(path).convert("RGB")
    return [img]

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

def run_ocr(images: List[Image.Image]) -> str:
    result = _model(images)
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
