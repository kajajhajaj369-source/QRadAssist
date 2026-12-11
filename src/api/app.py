"""FastAPI application for QRadAssist Phase 6.

Provides health check, image inference, report generation and optional Grad‑CAM.
All heavy‑weight ML loading is lazy and guarded – missing checkpoints result in
HTTP 503. Errors are returned as standard FastAPI ``HTTPException`` with concise
messages; stack traces are not exposed.
"""

from functools import lru_cache
import logging
import io
import os
from pathlib import Path
from typing import Any, Dict, List

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from PIL import Image

import sys
_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# Project imports
from models.classical.model import DenseNet121MultiLabel
from models.classical.report import generate_report
from models.classical.xai import gradcam
from preprocessing.labels import TARGET_LABELS
from preprocessing.transforms import DeterministicPreprocessor

app = FastAPI(title="QRadAssist API", version="0.1")
logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_INFERENCE_CHECKPOINT = Path(__file__).resolve().parents[2] / "experiments" / "full_gpu" / "best_full_model.pt"


def _get_checkpoint_path() -> Path:
    """Return the checkpoint path to use for inference.

    Defaults to the full-GPU checkpoint, which ranked better than the older
    source checkpoint on the patient-separated tuning cohort. Set
    QRADASSIST_CHECKPOINT_PATH to select another compatible checkpoint.
    """
    override = os.environ.get("QRADASSIST_CHECKPOINT_PATH")
    if override:
        return Path(override)
    return DEFAULT_INFERENCE_CHECKPOINT


@lru_cache(maxsize=2)
def _load_model_for_checkpoint(checkpoint_path: str) -> DenseNet121MultiLabel:
    """Load the classical DenseNet‑121 model.

    The function loads weights from the configured checkpoint path. If the file
    does not exist or cannot be loaded, an HTTPException with status 503 is raised.
    pretrained=False is used to avoid external network calls.
    """
    ckpt_path = Path(checkpoint_path)
    model = DenseNet121MultiLabel(pretrained=False)  # avoid external download
    if not ckpt_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model checkpoint not found; inference unavailable.",
        )
    try:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        model.eval()
        return model
    except Exception:  # pragma: no cover – defensive
        # Keep filesystem paths and internal exception details out of API responses.
        logger.exception("Model checkpoint could not be loaded.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to load model checkpoint; inference unavailable.",
        )


def _load_model() -> DenseNet121MultiLabel:
    """Load once per checkpoint path and reuse weights across requests."""
    return _load_model_for_checkpoint(str(_get_checkpoint_path().resolve()))


def _read_image_upload(file: UploadFile) -> bytes:
    """Read a bounded image upload and reject non-image content types."""
    if file.content_type and not file.content_type.lower().startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded file must be an image.",
        )
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded image exceeds the 20 MiB limit.",
        )
    return data

def _preprocess_image(file_bytes: bytes) -> torch.Tensor:
    """Convert uploaded image bytes into a torch tensor suitable for the model.

    The deterministic preprocessor returns a ``numpy`` array with shape ``(1, H, W)``
    for a single‑channel image. The returned tensor has shape ``(1, 1, H, W)``.
    """
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()
        img = Image.open(io.BytesIO(file_bytes))
        img.load()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded file is not a valid image.",
        ) from exc
    # Ensure image is in a supported mode (grayscale is enforced by the preprocessor)
    preprocessor = DeterministicPreprocessor()
    try:
        arr = preprocessor(img)  # numpy array (1, H, W)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded file is not a valid supported image.",
        ) from exc
    tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, 1, H, W)
    return tensor.float()

def _probabilities_to_dict(probs: torch.Tensor) -> Dict[str, float]:
    """Map a 1‑D probability tensor to the ``TARGET_LABELS`` ordering."""
    prob_list = probs.squeeze().tolist()
    return {label: float(p) for label, p in zip(TARGET_LABELS, prob_list)}

@app.get("/health", response_model=Dict[str, str])
def health() -> Dict[str, str]:
    """Simple health‑check endpoint."""
    return {"status": "ok"}

@app.get("/labels", response_model=List[str])
def get_labels() -> List[str]:
    """Return the list of disease labels expected by the model.

    The frontend uses this to populate the Grad‑CAM disease selector.
    """
    return list(TARGET_LABELS)

@app.post("/predict")
def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Run inference on an uploaded chest X‑ray image.

    Returns a mapping from disease name to probability (float). Errors are reported
    with appropriate HTTP status codes.
    """
    image_bytes = _read_image_upload(file)
    tensor = _preprocess_image(image_bytes)
    model = _load_model()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits).squeeze().cpu()

    return {
        "probabilities": _probabilities_to_dict(probs),
        "score_semantics": "Uncalibrated sigmoid model scores; not diagnostic probabilities.",
    }

@app.post("/report")
def report(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Generate a draft radiology report from an uploaded image.

    The endpoint re‑uses the inference logic and then formats the probabilities
    via :func:`models.classical.report.generate_report`.
    """
    image_bytes = _read_image_upload(file)
    tensor = _preprocess_image(image_bytes)
    model = _load_model()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits).cpu()
    report_dict = generate_report(probs)
    return report_dict

@app.post("/gradcam")
def gradcam_endpoint(
    disease: str = Form(...),
    file: UploadFile = File(...),
) -> Dict[str, List[List[float]]]:
    """Return a Grad‑CAM heat‑map for a specific disease class.

    ``disease`` must be one of the strings in ``TARGET_LABELS``. The heat‑map is
    a 2‑D list of floats in the range ``[0, 1]`` matching the input image size.
    """
    if disease not in TARGET_LABELS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Disease '{disease}' is not a recognized target label.",
        )
    image_bytes = _read_image_upload(file)
    tensor = _preprocess_image(image_bytes)
    model = _load_model()
    class_idx = TARGET_LABELS.index(disease)
    heatmap = gradcam(model, tensor, class_idx)
    # Convert tensor to nested Python lists for JSON serialisation
    heatmap_list = heatmap.tolist()
    return {"heatmap": heatmap_list}


@app.post("/analyze")
def analyze(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Unified single-upload chest X-ray analysis endpoint.

    Preprocesses image once, executes model forward pass, generates disease
    probabilities, draft radiology report, and individual Grad-CAM heatmaps
    for all target conditions in a single consolidated response.
    """
    image_bytes = _read_image_upload(file)
    tensor = _preprocess_image(image_bytes)
    model = _load_model()

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits).squeeze().cpu()
        probs_dict = {label: float(p) for label, p in zip(TARGET_LABELS, probs.tolist())}
        raw_logits_dict = {
            label: float(l) for label, l in zip(TARGET_LABELS, logits.squeeze().cpu().tolist())
        }

    # Generate structured draft report from predicted probabilities
    report_dict = generate_report(probs)

    # Generate disease-specific Grad-CAM heatmaps for each target condition
    heatmaps: Dict[str, Any] = {}
    for idx, disease in enumerate(TARGET_LABELS):
        try:
            hm = gradcam(model, tensor, idx)
            heatmaps[disease] = {
                "heatmap": hm.tolist(),
                "status": "success",
            }
        except Exception:
            logger.exception("Grad-CAM generation failed for %s.", disease)
            heatmaps[disease] = {
                "heatmap": None,
                "status": "error",
                "error": f"Grad-CAM generation failed for {disease}.",
            }

    return {
        "status": "success",
        "probabilities": probs_dict,
        "score_semantics": "Uncalibrated sigmoid model scores; the 0.5 cutoff is a demo threshold, not a clinical operating point.",
        "raw_logits": raw_logits_dict,
        "report": report_dict,
        "heatmaps": heatmaps,
        "color_scheme": {
            "Pneumonia": {"name": "Red / Orange", "hex": "#FF4500", "rgb": [255, 69, 0]},
            "Atelectasis": {"name": "Blue / Cyan", "hex": "#00BFFF", "rgb": [0, 191, 255]},
            "Pleural Effusion": {"name": "Green / Lime", "hex": "#32CD32", "rgb": [50, 205, 50]},
        },
        "disclaimer": (
            "Clinical Advisory: All predictions, findings, and heatmaps generated by QRadAssist "
            "are preliminary AI drafts intended solely for clinical decision support. They do not constitute "
            "a definitive medical diagnosis and must be reviewed and signed off by a qualified radiologist or clinician."
        ),
    }


# Mount frontend static directory for full interactive demo serving
from fastapi.staticfiles import StaticFiles

_frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
if _frontend_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(_frontend_dir), html=True), name="frontend")

