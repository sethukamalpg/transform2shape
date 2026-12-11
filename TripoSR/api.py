import asyncio
import base64
import gc
import io
import json
import logging
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
import numpy as np
import psutil
import rembg
import torch
import trimesh
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from ultralytics import YOLO

try:
    import mcubes  # noqa: F401
    MCUBES_AVAILABLE = True
    MCUBES_ERROR = None
except Exception as exc:
    MCUBES_AVAILABLE = False
    MCUBES_ERROR = str(exc)

from tsr.system import TSR
from tsr.utils import remove_background

# ---------------------------------------------------------------------------
# Logging & Paths
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("transform2shape")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
PRETRAINED_DIR = os.path.join(BASE_DIR, "pretrained")
YOLO_LOCAL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")


def _load_env_files() -> None:
    """Load key=value pairs from TripoSR/.env or root .env if not already set."""
    for env_path in (os.path.join(BASE_DIR, ".env"), os.path.join(ROOT_DIR, ".env")):
        if not os.path.isfile(env_path):
            continue
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    if key:
                        os.environ.setdefault(key, val)
        except Exception as exc:
            logger.warning("Failed reading %s: %s", env_path, exc)


_load_env_files()

os.makedirs(OUTPUTS_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{8,16}$")

STAGE_KEYS = [
    "upload_validated",
    "object_detection",
    "background_removal",
    "triposr_inference",
    "mesh_processing",
    "export_preparation",
]

# ---------------------------------------------------------------------------
# Hardware Detection & 6 GB Laptop VRAM Configuration
# ---------------------------------------------------------------------------
def get_hardware_snapshot() -> Dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    gpu_name = None
    vram_total_gb = 0.0
    vram_free_gb = 0.0

    if cuda_available:
        try:
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            gpu_name = props.name
            vram_total_gb = round(total_b / (1024**3), 2)
            vram_free_gb = round(free_b / (1024**3), 2)
        except Exception as exc:
            logger.warning("Failed to query CUDA memory info: %s", exc)

    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024**3), 2)
    ram_available_gb = round(vm.available / (1024**3), 2)

    if cuda_available:
        if vram_total_gb <= 8.0:
            hardware_mode = f"CUDA 6GB Low-VRAM Mode ({gpu_name})"
            default_chunk_size = 2048
            # Verified on RTX 3050 6GB: res=192 uses ~1.92 GB peak VRAM; drop to 128 if <3 GB free
            default_resolution = 192 if vram_free_gb >= 3.0 else 128
        else:
            hardware_mode = f"CUDA GPU Mode ({gpu_name})"
            default_chunk_size = 4096
            default_resolution = 192
    else:
        hardware_mode = "CPU Fallback Mode (CUDA Unavailable)"
        default_chunk_size = 2048
        default_resolution = 128

    return {
        "cuda_available": cuda_available,
        "device": "cuda:0" if cuda_available else "cpu",
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_available_gb,
        "hardware_mode": hardware_mode,
        "recommended_chunk_size": default_chunk_size,
        "recommended_resolution": default_resolution,
    }


# ---------------------------------------------------------------------------
# Global Model Registry & Thread-Safe Job Store
# ---------------------------------------------------------------------------
class ModelState:
    yolo: Optional[YOLO] = None
    rembg_session: Any = None
    tsr: Optional[TSR] = None
    tsr_device: str = "cpu"
    model_errors: Dict[str, str] = {}
    ready: bool = False


MODELS = ModelState()
INFERENCE_LOCK = threading.Lock()
JOBS_LOCK = threading.Lock()
JOBS: Dict[str, Dict[str, Any]] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_job_id(job_id: str) -> str:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID format.")
    return job_id


def _job_dir(job_id: str) -> str:
    return os.path.join(OUTPUTS_DIR, job_id)


def _persist_job(job: Dict[str, Any]) -> None:
    job_dir = _job_dir(job["job_id"])
    os.makedirs(job_dir, exist_ok=True)
    meta_path = os.path.join(job_dir, "meta.json")
    tmp_path = meta_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2)
    os.replace(tmp_path, meta_path)


def _load_existing_jobs() -> None:
    if not os.path.isdir(OUTPUTS_DIR):
        return
    loaded = 0
    for entry in os.listdir(OUTPUTS_DIR):
        if not JOB_ID_PATTERN.fullmatch(entry):
            continue
        meta_path = os.path.join(OUTPUTS_DIR, entry, "meta.json")
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("status") in {"queued", "processing"}:
                data["status"] = "failed"
                data["error"] = "Server restarted before job completed."
            JOBS[entry] = data
            loaded += 1
        except Exception as exc:
            logger.warning("Skipping corrupt job metadata %s: %s", meta_path, exc)
    logger.info("Loaded %d historical job(s) from %s", loaded, OUTPUTS_DIR)


def _update_job(job_id: str, **updates: Any) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS[job_id]
        job.update(updates)
        job["updated_at"] = _utc_now()
        snapshot = json.loads(json.dumps(job))
    _persist_job(snapshot)
    return snapshot


def _set_stage(
    job_id: str,
    stage: str,
    state: str,
    detail: Optional[str] = None,
) -> None:
    with JOBS_LOCK:
        job = JOBS[job_id]
        job["current_stage"] = stage
        job["stages"][stage] = {
            "status": state,
            "detail": detail or "",
            "updated_at": _utc_now(),
        }
        job["updated_at"] = _utc_now()
        snapshot = json.loads(json.dumps(job))
    _persist_job(snapshot)


def load_models() -> None:
    hw = get_hardware_snapshot()
    MODELS.model_errors = {}
    logger.info("Hardware snapshot: %s", hw)

    if not MCUBES_AVAILABLE:
        MODELS.model_errors["mcubes"] = (
            f"PyMCubes ('mcubes') is missing or failed to import: {MCUBES_ERROR}. "
            "Install with: pip install PyMCubes"
        )
        logger.error(MODELS.model_errors["mcubes"])

    # 1. Load YOLOv8n on CPU
    try:
        yolo_src = YOLO_LOCAL_PATH if os.path.isfile(YOLO_LOCAL_PATH) else "yolov8n.pt"
        MODELS.yolo = YOLO(yolo_src)
        logger.info("Loaded YOLOv8n from %s (CPU)", yolo_src)
    except Exception as exc:
        MODELS.model_errors["yolo"] = f"YOLOv8n load failed: {exc}"
        logger.exception("Failed to load YOLOv8n")

    # 2. Load rembg u2net on CPUExecutionProvider
    try:
        MODELS.rembg_session = rembg.new_session(
            "u2net", providers=["CPUExecutionProvider"]
        )
        logger.info("Loaded rembg u2net session (CPUExecutionProvider)")
    except Exception as exc:
        MODELS.model_errors["rembg"] = f"rembg u2net load failed: {exc}"
        logger.exception("Failed to load rembg")

    # 3. Load TripoSR once and place on active device
    try:
        local_ckpt = os.path.join(PRETRAINED_DIR, "model.ckpt")
        local_cfg = os.path.join(PRETRAINED_DIR, "config.yaml")
        if os.path.isfile(local_ckpt) and os.path.isfile(local_cfg):
            tsr_source = PRETRAINED_DIR
        else:
            tsr_source = "stabilityai/TripoSR"

        logger.info("Loading TripoSR from %s ...", tsr_source)
        tsr_model = TSR.from_pretrained(
            tsr_source,
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        tsr_model.eval()
        tsr_model.renderer.set_chunk_size(hw["recommended_chunk_size"])
        target_device = hw["device"]
        tsr_model.to(target_device)
        MODELS.tsr = tsr_model
        MODELS.tsr_device = target_device
        logger.info(
            "Loaded TripoSR on %s (chunk_size=%d, resolution=%d)",
            target_device,
            hw["recommended_chunk_size"],
            hw["recommended_resolution"],
        )
    except Exception as exc:
        MODELS.model_errors["triposr"] = f"TripoSR load failed: {exc}"
        logger.exception("Failed to load TripoSR")

    MODELS.ready = (
        MCUBES_AVAILABLE
        and MODELS.tsr is not None
        and MODELS.rembg_session is not None
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_existing_jobs()
    load_models()
    print("[Text-to-Image] Route ready", flush=True)
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="Transform2Shape API - SimplyOne / Team SEMANTIC SHIFT",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")


# ---------------------------------------------------------------------------
# Pipeline Helper Functions
# ---------------------------------------------------------------------------
def _center_and_pad_rgba(rgba_image: Image.Image, ratio: float = 0.85) -> Image.Image:
    """Proportionally crop foreground and center it in a neutral gray 512x512 square."""
    arr = np.array(rgba_image)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError("Expected RGBA image after background removal.")

    alpha = arr[..., 3]
    fg_coords = np.where(alpha > 10)
    if len(fg_coords[0]) == 0:
        fg_coords = np.where(alpha > 0)

    if len(fg_coords[0]) == 0:
        raise ValueError("Foreground mask is empty.")

    y1, y2 = int(fg_coords[0].min()), int(fg_coords[0].max()) + 1
    x1, x2 = int(fg_coords[1].min()), int(fg_coords[1].max()) + 1
    fg = arr[y1:y2, x1:x2]

    h, w = fg.shape[:2]
    square_size = max(h, w, 1)
    ph0 = (square_size - h) // 2
    pw0 = (square_size - w) // 2
    ph1 = square_size - h - ph0
    pw1 = square_size - w - pw0
    sq = np.pad(
        fg,
        ((ph0, ph1), (pw0, pw1), (0, 0)),
        mode="constant",
        constant_values=0,
    )

    padded_size = max(int(round(square_size / ratio)), square_size)
    p2h0 = (padded_size - square_size) // 2
    p2w0 = (padded_size - square_size) // 2
    p2h1 = padded_size - square_size - p2h0
    p2w1 = padded_size - square_size - p2w0
    padded = np.pad(
        sq,
        ((p2h0, p2h1), (p2w0, p2w1), (0, 0)),
        mode="constant",
        constant_values=0,
    )

    fg_f = padded.astype(np.float32) / 255.0
    rgb = fg_f[:, :, :3] * fg_f[:, :, 3:4] + (1.0 - fg_f[:, :, 3:4]) * 0.5
    clean = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8))
    return clean.resize((512, 512), Image.Resampling.LANCZOS)


def _fallback_center_rgb(rgb_image: Image.Image, ratio: float = 0.85) -> Image.Image:
    """Proportionally pad an RGB image onto neutral gray if rembg finds no mask."""
    arr = np.array(rgb_image.convert("RGB"))
    h, w = arr.shape[:2]
    square_size = max(h, w, 1)
    target_size = max(int(round(square_size / ratio)), square_size)
    canvas = np.full((target_size, target_size, 3), 128, dtype=np.uint8)
    y0 = (target_size - h) // 2
    x0 = (target_size - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = arr
    return Image.fromarray(canvas).resize((512, 512), Image.Resampling.LANCZOS)


def _run_triposr_inference(
    clean_img: Image.Image,
    requested_device: str,
    requested_resolution: int,
    requested_chunk_size: int,
    allow_cpu_fallback: bool,
) -> Dict[str, Any]:
    if MODELS.tsr is None:
        raise RuntimeError(
            MODELS.model_errors.get("triposr", "TripoSR model is not loaded.")
        )

    cuda_ok = torch.cuda.is_available()
    if requested_device == "cuda" and not cuda_ok:
        raise RuntimeError("CUDA requested, but PyTorch CUDA is unavailable on this host.")

    use_device = (
        "cpu"
        if requested_device == "cpu" or not cuda_ok
        else "cuda:0"
    )

    def _exec_once(dev: str, res: int, chunk: int):
        if dev != "cpu":
            torch.cuda.empty_cache()
            free_b, total_b = torch.cuda.mem_get_info(0)
            logger.info(
                "Starting TripoSR on %s | free VRAM: %.2f / %.2f GB | chunk=%d | res=%d",
                dev,
                free_b / (1024**3),
                total_b / (1024**3),
                chunk,
                res,
            )

        if MODELS.tsr_device != dev:
            MODELS.tsr.to(dev)
            MODELS.tsr_device = dev

        MODELS.tsr.renderer.set_chunk_size(chunk)
        scene_codes = None
        try:
            with torch.inference_mode():
                scene_codes = MODELS.tsr([clean_img], device=dev)
                meshes = MODELS.tsr.extract_mesh(
                    scene_codes, has_vertex_color=True, resolution=res
                )
            if not meshes or len(meshes[0].vertices) == 0 or len(meshes[0].faces) == 0:
                raise RuntimeError(
                    "TripoSR extracted an empty mesh (0 vertices or 0 faces)."
                )
            mesh_copy = meshes[0].copy()
            return mesh_copy
        finally:
            if scene_codes is not None:
                del scene_codes
            gc.collect()
            if dev != "cpu":
                torch.cuda.empty_cache()

    notes: List[str] = []
    actual_device = use_device
    actual_res = requested_resolution
    actual_chunk = requested_chunk_size
    fallback_reason: Optional[str] = None

    with INFERENCE_LOCK:
        try:
            mesh = _exec_once(actual_device, actual_res, actual_chunk)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            err_msg = str(exc)
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
                "out of memory" in err_msg.lower()
            )
            if actual_device == "cpu" or not is_oom:
                raise

            logger.warning("CUDA OOM at res=%d chunk=%d: %s", actual_res, actual_chunk, err_msg)
            gc.collect()
            torch.cuda.empty_cache()

            retry_chunk = max(512, min(actual_chunk // 2, 1024))
            retry_res = 96 if actual_res <= 128 else 128
            notes.append(
                f"CUDA OOM at resolution={actual_res}, chunk_size={actual_chunk}; "
                f"retried on CUDA with resolution={retry_res}, chunk_size={retry_chunk}."
            )
            try:
                actual_res = retry_res
                actual_chunk = retry_chunk
                mesh = _exec_once("cuda:0", actual_res, actual_chunk)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as retry_exc:
                retry_msg = str(retry_exc)
                gc.collect()
                torch.cuda.empty_cache()

                if not allow_cpu_fallback:
                    raise RuntimeError(
                        f"CUDA_OOM: GPU inference ran out of memory even after retrying at "
                        f"resolution={retry_res}, chunk_size={retry_chunk}. Details: {retry_msg}. "
                        f"You can retry with CPU fallback enabled."
                    ) from retry_exc

                fallback_reason = (
                    f"CUDA inference failed due to out-of-memory error even at reduced "
                    f"settings (res={retry_res}, chunk={retry_chunk}): {retry_msg}"
                )
                notes.append(f"Switched to CPU fallback: {fallback_reason}")
                actual_device = "cpu"
                actual_res = 128
                actual_chunk = 1024
                try:
                    mesh = _exec_once("cpu", actual_res, actual_chunk)
                finally:
                    if torch.cuda.is_available():
                        try:
                            MODELS.tsr.to("cuda:0")
                            MODELS.tsr_device = "cuda:0"
                        except Exception:
                            pass

    return {
        "mesh": mesh,
        "device_used": actual_device,
        "resolution_used": actual_res,
        "chunk_size_used": actual_chunk,
        "fallback_reason": fallback_reason,
        "notes": notes,
    }


def _process_and_export_mesh(
    mesh: trimesh.Trimesh,
    job_dir: str,
    repair_mesh: bool,
    target_size_mm: float,
) -> Dict[str, Any]:
    nondegenerate_before = mesh.nondegenerate_faces()
    degenerate_removed = int((~nondegenerate_before).sum())
    if degenerate_removed > 0:
        mesh.update_faces(nondegenerate_before)
        mesh.remove_unreferenced_vertices()

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise RuntimeError("Mesh has no valid faces after removing degenerate triangles.")

    watertight_before = bool(mesh.is_watertight)

    if repair_mesh:
        trimesh.repair.fix_winding(mesh)
        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fill_holes(mesh)
        mask = mesh.nondegenerate_faces()
        if int((~mask).sum()) > 0:
            mesh.update_faces(mask)
            mesh.remove_unreferenced_vertices()

    max_ext = float(np.max(mesh.extents)) if len(mesh.extents) == 3 else 0.0
    if max_ext <= 0.0:
        raise RuntimeError("Mesh has zero bounding-box extent.")
    mesh.apply_scale(float(target_size_mm) / max_ext)

    is_watertight = bool(mesh.is_watertight)
    is_winding_consistent = bool(mesh.is_winding_consistent)
    broken_faces_count = int(len(trimesh.repair.broken_faces(mesh)))
    has_vertex_colors = (
        getattr(mesh.visual, "kind", None) == "vertex"
        and getattr(mesh.visual, "vertex_colors", None) is not None
        and len(mesh.visual.vertex_colors) == len(mesh.vertices)
    )

    watertight_warning = None
    if not is_watertight:
        watertight_warning = (
            "Mesh is not watertight (open edges or non-manifold boundaries detected). "
            "Inspect in your slicer and repair before 3D printing."
        )

    glb_path = os.path.join(job_dir, "model.glb")
    obj_path = os.path.join(job_dir, "model.obj")
    stl_path = os.path.join(job_dir, "model.stl")

    mesh.export(glb_path)
    mesh.export(obj_path)
    mesh.export(stl_path)

    for path in (glb_path, obj_path, stl_path):
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            raise RuntimeError(f"Export failed to produce non-empty file: {os.path.basename(path)}")

    return {
        "dimensions_mm": [round(float(x), 2) for x in mesh.extents],
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
        "degenerate_faces_removed": degenerate_removed,
        "broken_faces_count": broken_faces_count,
        "watertight_before_repair": watertight_before,
        "is_watertight": is_watertight,
        "is_winding_consistent": is_winding_consistent,
        "has_vertex_colors": bool(has_vertex_colors),
        "watertight_warning": watertight_warning,
        "file_sizes_bytes": {
            "glb": os.path.getsize(glb_path),
            "obj": os.path.getsize(obj_path),
            "stl": os.path.getsize(stl_path),
        },
    }


def _score_foreground_view(rgb_img: Image.Image, rgba_img: Image.Image) -> float:
    """Score image clarity via Laplacian variance + foreground coverage (0-100)."""
    gray = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_score = min(100.0, (lap_var / 500.0) * 100.0)

    alpha = np.array(rgba_img)[..., 3]
    coverage = float(np.mean(alpha > 10))
    if coverage <= 0.01:
        cov_score = 0.0
    elif 0.12 <= coverage <= 0.65:
        cov_score = 100.0
    elif coverage < 0.12:
        cov_score = (coverage / 0.12) * 100.0
    else:
        cov_score = max(20.0, 100.0 - ((coverage - 0.65) / 0.35) * 80.0)

    return round(sharpness_score * 0.65 + cov_score * 0.35, 1)


def _run_generation_pipeline(
    job_id: str,
    input_path: str,
    repair_mesh: bool,
    target_size_mm: float,
    requested_device: str,
    requested_resolution: int,
    requested_chunk_size: int,
    allow_cpu_fallback: bool,
    extra_view_paths: Optional[List[str]] = None,
) -> None:
    started = time.perf_counter()
    job_dir = _job_dir(job_id)
    warnings: List[str] = []

    try:
        _update_job(job_id, status="processing")

        # Stage 2: Object Detection (YOLOv8n on CPU)
        _set_stage(job_id, "object_detection", "in_progress", "Running YOLOv8n on CPU...")
        detected_label = "Unrecognized Object"
        confidence = 0.0
        detections: List[Dict[str, Any]] = []

        if MODELS.yolo is None:
            warnings.append("YOLOv8n unavailable; continuing without object label.")
            _set_stage(
                job_id,
                "object_detection",
                "warning",
                "YOLOv8n unavailable; continuing reconstruction.",
            )
        else:
            try:
                det_results = MODELS.yolo.predict(input_path, device="cpu", verbose=False)
                boxes = det_results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    sorted_boxes = sorted(
                        boxes, key=lambda b: float(b.conf[0]), reverse=True
                    )
                    for b in sorted_boxes[:5]:
                        detections.append(
                            {
                                "label": det_results[0].names[int(b.cls[0])].title(),
                                "confidence": round(float(b.conf[0]) * 100.0, 1),
                            }
                        )
                    detected_label = detections[0]["label"]
                    confidence = detections[0]["confidence"]
                    _set_stage(
                        job_id,
                        "object_detection",
                        "done",
                        f"Detected {detected_label} ({confidence}%)",
                    )
                else:
                    warnings.append(
                        "YOLOv8n did not recognize a standard COCO class; proceeding with TripoSR."
                    )
                    _set_stage(
                        job_id,
                        "object_detection",
                        "done",
                        "No standard COCO object detected; proceeding as Custom Object.",
                    )
            except Exception as exc:
                logger.warning("YOLOv8n failed for job %s: %s", job_id, exc)
                warnings.append(f"YOLOv8n error ({exc}); proceeding with TripoSR.")
                _set_stage(
                    job_id,
                    "object_detection",
                    "warning",
                    f"Detection skipped due to error: {exc}",
                )

        # Stage 3: Background Removal & Centering (rembg CPU + Multi-View Scoring)
        all_view_paths = [input_path] + (extra_view_paths or [])
        views_analyzed = len(all_view_paths)
        multi_view_score: Optional[float] = None
        selected_view_index = 0

        _set_stage(
            job_id,
            "background_removal",
            "in_progress",
            f"Removing background{' across ' + str(views_analyzed) + ' angles' if views_analyzed > 1 else ''}...",
        )
        if MODELS.rembg_session is None:
            raise RuntimeError(
                MODELS.model_errors.get("rembg", "rembg session is unavailable.")
            )

        if views_analyzed == 1:
            with Image.open(input_path) as raw_pil:
                image = raw_pil.convert("RGB")
            try:
                fg_rgba = remove_background(image, MODELS.rembg_session)
                clean_img = _center_and_pad_rgba(fg_rgba, ratio=0.85)
                _set_stage(
                    job_id,
                    "background_removal",
                    "done",
                    "Foreground isolated and centered (512x512).",
                )
            except Exception as exc:
                logger.warning("rembg centering fallback for job %s: %s", job_id, exc)
                warnings.append(f"Background removal fallback used: {exc}")
                clean_img = _fallback_center_rgb(image, ratio=0.85)
                _set_stage(
                    job_id,
                    "background_removal",
                    "warning",
                    f"Used centered RGB fallback: {exc}",
                )
        else:
            best_score = -1.0
            best_clean = None
            best_rgb = None
            for idx, vpath in enumerate(all_view_paths):
                with Image.open(vpath) as raw_pil:
                    v_rgb = raw_pil.convert("RGB")
                try:
                    v_rgba = remove_background(v_rgb, MODELS.rembg_session)
                    v_clean = _center_and_pad_rgba(v_rgba, ratio=0.85)
                    v_score = _score_foreground_view(v_rgb, v_rgba)
                except Exception:
                    v_clean = _fallback_center_rgb(v_rgb, ratio=0.85)
                    v_score = 0.0
                if v_score > best_score:
                    best_score = v_score
                    best_clean = v_clean
                    best_rgb = v_rgb
                    selected_view_index = idx
            clean_img = best_clean
            multi_view_score = round(best_score, 1)
            if best_rgb is not None and selected_view_index != 0:
                best_rgb.save(input_path)
            _set_stage(
                job_id,
                "background_removal",
                "done",
                f"Analyzed {views_analyzed} views; selected angle #{selected_view_index + 1} (score {multi_view_score}).",
            )

        clean_path = os.path.join(job_dir, "clean.png")
        clean_img.save(clean_path)

        # Stage 4: TripoSR Inference
        _set_stage(
            job_id,
            "triposr_inference",
            "in_progress",
            f"Running TripoSR ({requested_device}, res={requested_resolution}, chunk={requested_chunk_size})...",
        )
        inf_out = _run_triposr_inference(
            clean_img=clean_img,
            requested_device=requested_device,
            requested_resolution=requested_resolution,
            requested_chunk_size=requested_chunk_size,
            allow_cpu_fallback=allow_cpu_fallback,
        )
        warnings.extend(inf_out["notes"])
        _set_stage(
            job_id,
            "triposr_inference",
            "warning" if inf_out["fallback_reason"] else "done",
            f"Completed on {inf_out['device_used']} (res={inf_out['resolution_used']}, chunk={inf_out['chunk_size_used']})",
        )

        # Stage 5 & 6: Mesh Processing + Multi-Format Export
        _set_stage(
            job_id,
            "mesh_processing",
            "in_progress",
            "Checking watertightness, normals, and scaling to millimeters...",
        )
        _set_stage(
            job_id,
            "export_preparation",
            "in_progress",
            "Exporting GLB, OBJ, and STL...",
        )
        mesh_meta = _process_and_export_mesh(
            mesh=inf_out["mesh"],
            job_dir=job_dir,
            repair_mesh=repair_mesh,
            target_size_mm=target_size_mm,
        )
        if mesh_meta["watertight_warning"]:
            warnings.append(mesh_meta["watertight_warning"])

        _set_stage(
            job_id,
            "mesh_processing",
            "warning" if not mesh_meta["is_watertight"] else "done",
            f"{mesh_meta['vertex_count']:,} verts, {mesh_meta['face_count']:,} faces | "
            + ("Watertight" if mesh_meta["is_watertight"] else "Not watertight"),
        )
        _set_stage(
            job_id,
            "export_preparation",
            "done",
            "GLB, OBJ, and STL exported cleanly.",
        )

        elapsed = round(time.perf_counter() - started, 2)
        hw = get_hardware_snapshot()

        result_payload = {
            "job_id": job_id,
            "detected_object": detected_label,
            "confidence": confidence,
            "detections": detections,
            "hardware_mode": hw["hardware_mode"],
            "device_used": inf_out["device_used"],
            "resolution_used": inf_out["resolution_used"],
            "chunk_size_used": inf_out["chunk_size_used"],
            "fallback_reason": inf_out["fallback_reason"],
            "repair_mesh": repair_mesh,
            "target_size_mm": target_size_mm,
            "views_analyzed": views_analyzed,
            "multi_view_score": multi_view_score,
            "selected_view_index": selected_view_index,
            "processing_time_sec": elapsed,
            "warnings": warnings,
            **mesh_meta,
            "files": {
                "input_img": f"/outputs/{job_id}/input.png",
                "preview_img": f"/outputs/{job_id}/clean.png",
                "glb": f"/outputs/{job_id}/model.glb",
                "obj": f"/outputs/{job_id}/model.obj",
                "stl": f"/outputs/{job_id}/model.stl",
            },
            "downloads": {
                "glb": f"/api/download/{job_id}/glb",
                "obj": f"/api/download/{job_id}/obj",
                "stl": f"/api/download/{job_id}/stl",
            },
        }

        _update_job(
            job_id,
            status="completed",
            current_stage="completed",
            error=None,
            error_code=None,
            result=result_payload,
        )
        logger.info("Job %s completed in %.2fs", job_id, elapsed)

    except Exception as exc:
        logger.exception("Job %s failed: %s", job_id, exc)
        err_str = str(exc)
        err_code = "CUDA_OOM" if "CUDA_OOM" in err_str or "out of memory" in err_str.lower() else "PIPELINE_ERROR"

        with JOBS_LOCK:
            job = JOBS[job_id]
            active_stage = job.get("current_stage")
            if active_stage in job["stages"] and job["stages"][active_stage]["status"] == "in_progress":
                job["stages"][active_stage]["status"] = "failed"
                job["stages"][active_stage]["detail"] = err_str
        _update_job(
            job_id,
            status="failed",
            error=err_str,
            error_code=err_code,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# FastAPI Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health_check():
    hw = get_hardware_snapshot()
    return {
        "status": "online" if MODELS.ready else "degraded",
        "ready": MODELS.ready,
        "mcubes_available": MCUBES_AVAILABLE,
        "models_loaded": {
            "yolo": MODELS.yolo is not None,
            "rembg": MODELS.rembg_session is not None,
            "triposr": MODELS.tsr is not None,
        },
        "model_errors": MODELS.model_errors,
        **hw,
    }


class TextToImageRequest(BaseModel):
    prompt: str


def _ensure_png_bytes(raw_bytes: bytes) -> bytes:
    """Normalize downloaded image bytes (e.g. WebP/JPEG/PNG) to PNG bytes."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()


def _http_call(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    timeout: int = 30,
) -> tuple[bytes, str]:
    req_headers = {"User-Agent": "Transform2Shape/2.0", **(headers or {})}
    data = None
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_type = resp.headers.get("Content-Type", "")
        return resp.read(), content_type


def _generate_text_to_image_sync(enhanced_prompt: str) -> tuple[bytes, str]:
    errors: List[str] = []

    # Option A: Cloudflare Workers AI (Fastest)
    cf_account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if cf_account and cf_token:
        try:
            cf_url = (
                f"https://api.cloudflare.com/client/v4/accounts/{cf_account}"
                "/ai/run/@cf/black-forest-labs/flux-1-schnell"
            )
            raw, ctype = _http_call(
                cf_url,
                method="POST",
                headers={"Authorization": f"Bearer {cf_token}"},
                json_body={"prompt": enhanced_prompt, "num_steps": 4},
                timeout=30,
            )
            if "image/" in ctype.lower():
                return _ensure_png_bytes(raw), "cloudflare"
            parsed = json.loads(raw.decode("utf-8"))
            img_b64 = parsed.get("result", {}).get("image")
            if not img_b64:
                raise RuntimeError(f"Unexpected Cloudflare response: {parsed}")
            return _ensure_png_bytes(base64.b64decode(img_b64)), "cloudflare"
        except Exception as exc:
            errors.append(f"Cloudflare Workers AI: {exc}")

    # Option B: Pollinations new gateway (if API key configured)
    poll_key = os.environ.get("POLLINATIONS_API_KEY", "").strip()
    if poll_key:
        try:
            encoded = urllib.parse.quote(enhanced_prompt, safe="")
            poll_url = (
                f"https://gen.pollinations.ai/image/{encoded}"
                "?model=flux&width=512&height=512"
            )
            raw, _ = _http_call(
                poll_url,
                method="GET",
                headers={"Authorization": f"Bearer {poll_key}"},
                timeout=30,
            )
            return _ensure_png_bytes(raw), "pollinations"
        except Exception as exc:
            errors.append(f"Pollinations: {exc}")

    # Option C: Zero-Key Free Fallback — AI Horde
    try:
        horde_headers = {
            "apikey": "0000000000",
            "Client-Agent": "Transform2Shape:1.0:hackathon",
            "Content-Type": "application/json",
        }
        submit_raw, _ = _http_call(
            "https://aihorde.net/api/v2/generate/async",
            method="POST",
            headers=horde_headers,
            json_body={
                "prompt": enhanced_prompt,
                "params": {"width": 512, "height": 512, "steps": 20, "n": 1},
                "r2": True,
                "nsfw": False,
            },
            timeout=20,
        )
        submit_data = json.loads(submit_raw.decode("utf-8"))
        job_id = submit_data.get("id")
        if not job_id:
            raise RuntimeError(f"AI Horde did not return job id: {submit_data}")

        deadline = time.time() + 60.0
        done = False
        while time.time() < deadline:
            time.sleep(2.0)
            chk_raw, _ = _http_call(
                f"https://aihorde.net/api/v2/generate/check/{job_id}",
                method="GET",
                headers={"Client-Agent": "Transform2Shape:1.0:hackathon"},
                timeout=15,
            )
            chk = json.loads(chk_raw.decode("utf-8"))
            if chk.get("faulted"):
                raise RuntimeError("AI Horde job faulted.")
            if chk.get("done") is True:
                done = True
                break

        if not done:
            raise TimeoutError("AI Horde generation timed out after 60s.")

        status_raw, _ = _http_call(
            f"https://aihorde.net/api/v2/generate/status/{job_id}",
            method="GET",
            headers={"Client-Agent": "Transform2Shape:1.0:hackathon"},
            timeout=15,
        )
        status_data = json.loads(status_raw.decode("utf-8"))
        generations = status_data.get("generations") or []
        if not generations or not generations[0].get("img"):
            raise RuntimeError("AI Horde returned no image URL.")

        img_ref = generations[0]["img"]
        if img_ref.startswith("http://") or img_ref.startswith("https://"):
            img_raw, _ = _http_call(img_ref, method="GET", timeout=25)
        else:
            img_raw = base64.b64decode(img_ref)

        return _ensure_png_bytes(img_raw), "ai_horde"
    except Exception as exc:
        errors.append(f"AI Horde: {exc}")

    raise RuntimeError("All text-to-image providers failed: " + " | ".join(errors))


@app.post("/api/text-to-image")
@app.post("/text-to-image")
async def text_to_image(payload: TextToImageRequest):
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
    if len(prompt) > 400:
        raise HTTPException(status_code=400, detail="Prompt must be 400 characters or fewer.")

    enhanced_prompt = (
        f"3D product studio render of {prompt}, single centered object, "
        "plain solid white background, soft studio lighting, clean silhouette, no text"
    )

    try:
        png_bytes, provider = await asyncio.to_thread(
            _generate_text_to_image_sync, enhanced_prompt
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    encoded_b64 = base64.b64encode(png_bytes).decode("ascii")
    return {
        "image_base64": f"data:image/png;base64,{encoded_b64}",
        "provider": provider,
    }


@app.post("/api/generate", status_code=202)
async def generate_3d(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    extra_images: Optional[List[UploadFile]] = File(default=None),
    repair_mesh: bool = Form(True),
    target_size_mm: float = Form(100.0),
    resolution: int = Form(0),
    chunk_size: int = Form(0),
    device_mode: str = Form("auto"),
    allow_cpu_fallback: bool = Form(False),
):
    if not MCUBES_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail=f"PyMCubes ('mcubes') is not available: {MCUBES_ERROR}",
        )
    if MODELS.tsr is None:
        raise HTTPException(
            status_code=503,
            detail=MODELS.model_errors.get("triposr", "TripoSR model weights are not loaded."),
        )

    if not (1.0 <= target_size_mm <= 5000.0):
        raise HTTPException(
            status_code=422,
            detail="target_size_mm must be between 1.0 and 5000.0 mm.",
        )

    if device_mode not in {"auto", "cuda", "cpu"}:
        raise HTTPException(
            status_code=422,
            detail="device_mode must be one of: auto, cuda, cpu.",
        )

    hw = get_hardware_snapshot()
    effective_res = resolution if resolution > 0 else hw["recommended_resolution"]
    effective_chunk = chunk_size if chunk_size > 0 else hw["recommended_chunk_size"]

    if effective_res not in {64, 96, 128, 160, 192, 224, 256}:
        raise HTTPException(
            status_code=422,
            detail="resolution must be 0 (auto) or one of 64, 96, 128, 160, 192, 224, 256.",
        )
    if not (256 <= effective_chunk <= 16384):
        raise HTTPException(
            status_code=422,
            detail="chunk_size must be 0 (auto) or between 256 and 16384.",
        )

    filename = (file.filename or "").strip()
    ext = os.path.splitext(filename.lower())[1]
    content_type = (file.content_type or "").lower()
    if ext not in ALLOWED_EXTENSIONS and content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Please upload a PNG, JPG, JPEG, or WEBP image.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Uploaded image exceeds the 25 MB limit.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as verify_img:
            verify_img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            rgb_image = ImageOps.exif_transpose(opened).convert("RGB")
            if rgb_image.width < 16 or rgb_image.height < 16:
                raise HTTPException(
                    status_code=400,
                    detail="Image dimensions must be at least 16x16 pixels.",
                )
    except HTTPException:
        raise
    except (UnidentifiedImageError, Exception) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or corrupted image file: {exc}",
        ) from exc
    finally:
        del raw_bytes

    job_id = uuid.uuid4().hex[:8]
    job_dir = _job_dir(job_id)
    os.makedirs(job_dir, exist_ok=True)
    input_path = os.path.join(job_dir, "input.png")
    rgb_image.save(input_path)

    extra_view_paths: List[str] = []
    if extra_images:
        for idx, extra in enumerate(extra_images[:3]):
            extra_bytes = await extra.read()
            if not extra_bytes or len(extra_bytes) > MAX_UPLOAD_BYTES:
                continue
            try:
                with Image.open(io.BytesIO(extra_bytes)) as ex_img:
                    ex_rgb = ImageOps.exif_transpose(ex_img).convert("RGB")
                ex_path = os.path.join(job_dir, f"view_{idx + 1}.png")
                ex_rgb.save(ex_path)
                extra_view_paths.append(ex_path)
            except Exception:
                continue
            finally:
                del extra_bytes

    now = _utc_now()
    stages = {
        key: {"status": "pending", "detail": "", "updated_at": now}
        for key in STAGE_KEYS
    }
    stages["upload_validated"] = {
        "status": "done",
        "detail": f"Validated {rgb_image.width}x{rgb_image.height} image ({filename or 'upload'})",
        "updated_at": now,
    }

    job_record = {
        "job_id": job_id,
        "filename": filename or "upload.png",
        "status": "queued",
        "current_stage": "upload_validated",
        "stages": stages,
        "created_at": now,
        "updated_at": now,
        "error": None,
        "error_code": None,
        "warnings": [],
        "result": None,
    }
    with JOBS_LOCK:
        JOBS[job_id] = job_record
    _persist_job(job_record)

    background_tasks.add_task(
        _run_generation_pipeline,
        job_id,
        input_path,
        repair_mesh,
        float(target_size_mm),
        device_mode,
        effective_res,
        effective_chunk,
        allow_cpu_fallback,
        extra_view_paths,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "status_url": f"/api/status/{job_id}",
    }


@app.get("/api/status/{job_id}")
async def get_job_status(job_id: str):
    _validate_job_id(job_id)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return json.loads(json.dumps(job))


@app.get("/api/download/{job_id}/{fmt}")
async def download_model_file(job_id: str, fmt: str):
    _validate_job_id(job_id)
    fmt_clean = fmt.lower().strip()
    format_map = {
        "glb": ("model.glb", "model/gltf-binary"),
        "obj": ("model.obj", "text/plain; charset=utf-8"),
        "stl": ("model.stl", "application/sla"),
        "clean_png": ("clean.png", "image/png"),
        "input_png": ("input.png", "image/png"),
    }
    if fmt_clean not in format_map:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported download format '{fmt}'. Expected one of: {', '.join(format_map)}.",
        )

    filename, media_type = format_map[fmt_clean]
    file_path = os.path.join(_job_dir(job_id), filename)
    if not os.path.isfile(file_path):
        raise HTTPException(
            status_code=404,
            detail=f"File '{filename}' not found for job '{job_id}'.",
        )

    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=f"transform2shape_{job_id}_{filename}",
    )


@app.get("/api/jobs")
async def list_jobs():
    with JOBS_LOCK:
        jobs_list = [json.loads(json.dumps(j)) for j in JOBS.values()]
    jobs_list.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return {"jobs": jobs_list}


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    _validate_job_id(job_id)
    with JOBS_LOCK:
        existed_in_mem = JOBS.pop(job_id, None) is not None
    job_dir = _job_dir(job_id)
    existed_on_disk = os.path.isdir(job_dir)
    if not existed_in_mem and not existed_on_disk:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if existed_on_disk:
        shutil.rmtree(job_dir, ignore_errors=False)
    return {"deleted": True, "job_id": job_id}


class OctoPrintRequest(BaseModel):
    job_id: str
    octoprint_url: str
    api_key: str


def _upload_stl_to_octoprint(
    stl_path: str, job_id: str, octoprint_url: str, api_key: str
) -> Dict[str, Any]:
    with open(stl_path, "rb") as f:
        stl_bytes = f.read()

    boundary = f"----T2SOctoPrint{uuid.uuid4().hex}"
    body = bytearray()
    for field_name, field_val in (("select", "true"), ("print", "false")):
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(
            f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n{field_val}\r\n'.encode()
        )
    filename = f"transform2shape_{job_id}.stl"
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/sla\r\n\r\n".encode()
    )
    body.extend(stl_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode())

    target_url = f"{octoprint_url.rstrip('/')}/api/files/local"
    req = urllib.request.Request(
        target_url,
        data=bytes(body),
        headers={
            "X-Api-Key": api_key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return {"status": resp.status, "filename": filename, "body": raw}


@app.post("/api/print/octoprint")
async def send_to_octoprint(payload: OctoPrintRequest):
    _validate_job_id(payload.job_id)
    octo_url = payload.octoprint_url.strip()
    api_key = payload.api_key.strip()
    if not octo_url.startswith(("http://", "https://")):
        raise HTTPException(
            status_code=400, detail="OctoPrint URL must start with http:// or https://"
        )
    if not api_key:
        raise HTTPException(status_code=400, detail="OctoPrint API key is required.")

    stl_path = os.path.join(_job_dir(payload.job_id), "model.stl")
    if not os.path.isfile(stl_path):
        raise HTTPException(
            status_code=404, detail=f"STL file not found for job '{payload.job_id}'."
        )

    try:
        res = await asyncio.to_thread(
            _upload_stl_to_octoprint, stl_path, payload.job_id, octo_url, api_key
        )
        return {
            "ok": True,
            "message": f"Sent {res['filename']} to OctoPrint successfully.",
            "octoprint_status": res["status"],
        }
    except urllib.error.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"OctoPrint rejected upload (HTTP {exc.code}). Check your API key.",
        ) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise HTTPException(
            status_code=504,
            detail=f"Could not reach OctoPrint at {octo_url}: {exc}",
        ) from exc
