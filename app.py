"""
Microservice OCR FastAPI + PaddleOCR (CPU ou GPU selon l'installation Paddle).
"""

from __future__ import annotations

import os

# Paddle 3.x + inference statique : certains builds Docker CPU lèvent
# NotImplementedError dans oneDNN sans ce réglage.
os.environ.setdefault("FLAGS_use_mkldnn", "0")

import inspect
import io
import logging
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Callable, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError
from paddleocr import PaddleOCR

logger = logging.getLogger("ocr-service")
logging.basicConfig(level=logging.INFO)

# Instance PaddleOCR initialisée au démarrage
_ocr_engine: Optional[PaddleOCR] = None
# Second moteur (lazy) : reconnaissance latine sur le crop captcha (souvent plus fiable que fr).
_ocr_captcha_engine: Optional[PaddleOCR] = None
# Infos device (remplies au démarrage) pour /health
_runtime_device_info: dict[str, Any] = {}
# RapidOCR (https://github.com/RapidAI/RapidOCR) ONNX — lazy, optionnel si paquets présents.
_rapid_ocr: Any = None  # None=non testé, False=indisponible, sinon instance RapidOCR
# Seconde instance RapidOCR (même config) pour inférer deux crops en parallèle sans partager la session ONNX.
_rapid_ocr_b: Any = None


def _configure_paddle_device() -> dict[str, Any]:
    """
    Force GPU:0 si Paddle est compilé CUDA et qu'au moins un GPU est visible.
    Sinon reste en CPU (wheel CPU, ou Docker sans --gpus, ou pas de NVIDIA).
    """
    info: dict[str, Any] = {
        "paddle_compiled_with_cuda": False,
        "cuda_device_count": 0,
        "active_device": "cpu",
        "backend": "cpu",
    }
    try:
        import paddle

        compiled = bool(paddle.is_compiled_with_cuda())
        info["paddle_compiled_with_cuda"] = compiled
        n = 0
        if compiled:
            try:
                n = int(paddle.device.cuda.device_count())
            except Exception:  # noqa: BLE001
                n = 0
        info["cuda_device_count"] = n
        if compiled and n > 0:
            paddle.set_device("gpu:0")
            dev = str(paddle.device.get_device())
            info["active_device"] = dev
            info["backend"] = "gpu"
            logger.info(
                "Paddle utilisera le GPU (%d carte(s) visible(s)), device=%s.",
                n,
                dev,
            )
        else:
            logger.warning(
                "Paddle en CPU uniquement (wheel paddlepaddle CPU, ou aucun GPU "
                "visible dans le conteneur). compiled_cuda=%s cuda_count=%s. "
                "Pour le GPU : image paddlepaddle-gpu + docker run --gpus all.",
                compiled,
                n,
            )
    except Exception as exc:  # noqa: BLE001
        info["probe_error"] = str(exc)
        logger.info("Sonde device Paddle ignorée: %s", exc)
    return info


def _paddleocr_use_gpu_kwarg() -> dict[str, Any]:
    """Passe use_gpu à PaddleOCR si le paramètre existe (certaines versions)."""
    try:
        sig = inspect.signature(PaddleOCR.__init__)
        if "use_gpu" in sig.parameters and _runtime_device_info.get("backend") == "gpu":
            return {"use_gpu": True}
    except Exception:  # noqa: BLE001
        pass
    return {}


def _build_paddle_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "lang": "fr",
        "use_angle_cls": True,
        # Paddle 3.3 + PaddleX : oneDNN/PIR peut lever NotImplementedError en CPU Docker ;
        # ce flag force run_mode "paddle" côté PaddleX (voir Paddle issue #77340).
        "enable_mkldnn": False,
    }
    sig = inspect.signature(PaddleOCR.__init__)
    params = sig.parameters
    if "show_log" in params:
        kwargs["show_log"] = False
    optional_flags: dict[str, Any] = {
        # Screenshots / captchas : la désorientation « document » et le dewarp
        # dégradent souvent les captchas artistiques.
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
    }
    for name, value in optional_flags.items():
        if name in params:
            kwargs[name] = value
        else:
            logger.info(
                "PaddleOCR sans option %s (non supportée par cette version).",
                name,
            )
    kw_gpu = _paddleocr_use_gpu_kwarg()
    for k, v in kw_gpu.items():
        if k in params:
            kwargs[k] = v
    return kwargs


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _ocr_engine, _runtime_device_info
    try:
        _runtime_device_info = _configure_paddle_device()
        _ocr_engine = PaddleOCR(**_build_paddle_kwargs())
        logger.info("PaddleOCR initialisé (backend=%s).", _runtime_device_info.get("backend", "?"))
        if _runtime_device_info.get("backend") == "gpu":
            _warmup_paddle_gpu()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Échec d'initialisation PaddleOCR: %s", exc)
        raise
    yield
    _ocr_engine = None


app = FastAPI(title="OCR Service", lifespan=lifespan)


def get_ocr() -> PaddleOCR:
    if _ocr_engine is None:
        raise HTTPException(status_code=503, detail="OCR non initialisé")
    return _ocr_engine


def get_ocr_captcha_crop() -> PaddleOCR:
    """PaddleOCR anglais pour le crop captcha (initialisation au premier appel)."""
    global _ocr_captcha_engine
    if _ocr_captcha_engine is None:
        logger.info("Initialisation PaddleOCR secondaire (lang=en) pour le crop captcha.")
        kwargs = dict(_build_paddle_kwargs())
        kwargs["lang"] = "en"
        _ocr_captcha_engine = PaddleOCR(**kwargs)
    return _ocr_captcha_engine


def _onnxruntime_cuda_ready() -> bool:
    """
    True si ONNX Runtime expose CUDA et se déclare en mode GPU.
    RapidOCR n'active CUDA que si use_cuda est True *et* que cette condition est remplie
    (sinon il reste sur CPU même avec onnxruntime-gpu installé).
    """
    try:
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return False
        dev = ort.get_device()
        return str(dev).upper() == "GPU"
    except Exception:  # noqa: BLE001
        return False


def _rapid_ocr_gpu_kwargs() -> dict[str, Any]:
    """Kwargs RapidOCR pour utiliser CUDA sur det/cls/rec (défaut upstream : use_cuda false)."""
    if not _onnxruntime_cuda_ready():
        return {}
    return {
        "det_use_cuda": True,
        "cls_use_cuda": True,
        "rec_use_cuda": True,
    }


def get_rapid_captcha_ocr() -> Optional[Any]:
    """RapidOCR ONNX (RapidAI/RapidOCR sur GitHub) — second avis sur le crop, sans bloquer si absent."""
    global _rapid_ocr
    if _rapid_ocr is False:
        return None
    if _rapid_ocr is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            ro_kw = _rapid_ocr_gpu_kwargs()
            _rapid_ocr = RapidOCR(**ro_kw)
            logger.info(
                "RapidOCR ONNX initialisé (%s, complément captcha crop).",
                "CUDA det/cls/rec" if ro_kw else "CPU par défaut upstream",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("RapidOCR indisponible, suite sans ONNX OCR: %s", exc)
            _rapid_ocr = False
    return _rapid_ocr if _rapid_ocr is not False else None


def get_rapid_captcha_ocr_b() -> Optional[Any]:
    """Deuxième session RapidOCR (lazy) — parallélisation des deux pré-traitements crop sans contention ONNX."""
    global _rapid_ocr_b
    if _rapid_ocr is False:
        return None
    if _rapid_ocr_b is False:
        return None
    if _rapid_ocr_b is None:
        if get_rapid_captcha_ocr() is None:
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR

            ro_kw = _rapid_ocr_gpu_kwargs()
            _rapid_ocr_b = RapidOCR(**ro_kw)
            logger.info(
                "RapidOCR ONNX instance B (%s, parallèle captcha).",
                "CUDA det/cls/rec" if ro_kw else "CPU",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("RapidOCR instance B indisponible: %s", exc)
            _rapid_ocr_b = False
    return _rapid_ocr_b if _rapid_ocr_b is not False else None


def _env_captcha_parallel_rapid() -> bool:
    """Deux passes RapidOCR (image + XL) en parallèle si 1|true (défaut) ; 0|false pour l’ancien enchaînement."""
    v = os.environ.get("OCR_CAPTCHA_PARALLEL_RAPID", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _flatten_rapid_ocr_result(raw: Any) -> list[dict[str, Any]]:
    """Normalise la sortie RapidOCR en lignes compatibles Paddle (text, confidence, box)."""
    if raw is None:
        return []
    if isinstance(raw, tuple) and raw:
        raw = raw[0]
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        box, text = item[0], item[1]
        conf = float(item[2]) if len(item) > 2 else 0.9
        if not isinstance(box, list) or len(box) < 4:
            continue
        poly: list[list[float]] = []
        for p in box[:4]:
            if isinstance(p, (list, tuple)) and len(p) > 1:
                poly.append([float(p[0]), float(p[1])])
        if len(poly) < 4:
            continue
        out.append(
            {
                "text": str(text),
                "confidence": round(min(1.0, max(0.0, conf)), 4),
                "box": poly,
            }
        )
    return out


def remove_paths(paths: list[str]) -> None:
    for path in paths:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def save_upload_to_temp(upload: UploadFile, paths: list[str]) -> str:
    if not upload.filename:
        raise HTTPException(status_code=400, detail="Fichier invalide: nom manquant")
    fd, path = tempfile.mkstemp(suffix=os.path.splitext(upload.filename)[1] or ".bin")
    os.close(fd)
    paths.append(path)
    try:
        with open(path, "wb") as f:
            while chunk := upload.file.read(1024 * 1024):
                f.write(chunk)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Fichier invalide: lecture impossible") from exc
    return path


def get_image_size(path: str) -> tuple[int, int]:
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            return im.size
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Fichier invalide: image illisible",
        ) from exc


def normalize_upload_to_exif_upright(src_path: str, paths: list[str]) -> str:
    """
    Ré-applique l’orientation EXIF (téléphones, captures) pour que largeur/hauteur
    et coordonnées OCR correspondent à l’affichage humain.
    """
    try:
        with Image.open(src_path) as im:
            upright = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Fichier invalide: image illisible",
        ) from exc
    return save_pil_png(upright, paths)


def clamp_roi(
    x: int,
    y: int,
    width: int,
    height: int,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    if width <= 0 or height <= 0:
        raise HTTPException(
            status_code=400,
            detail="ROI invalide: width et height doivent être strictement positifs",
        )
    x0 = max(0, min(x, image_width))
    y0 = max(0, min(y, image_height))
    x1 = max(0, min(x + width, image_width))
    y1 = max(0, min(y + height, image_height))
    cw = x1 - x0
    ch = y1 - y0
    if cw <= 0 or ch <= 0:
        raise HTTPException(
            status_code=400,
            detail="ROI invalide après intersection avec l'image",
        )
    return x0, y0, cw, ch


def crop_image(src_path: str, box: tuple[int, int, int, int]) -> Image.Image:
    x, y, w, h = box
    with Image.open(src_path) as im:
        im = ImageOps.exif_transpose(im)
        return im.crop((x, y, x + w, y + h))


def preprocess_image(path: str, paths: list[str]) -> str:
    """
    Prétraitement minimal : RGB + PNG temporaire propre.

    TODO futur: grayscale, contraste, threshold, resize x2,
    correction perspective, suppression de bruit.
    """
    try:
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Fichier invalide: image illisible",
        ) from exc
    fd, out_path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    paths.append(out_path)
    rgb.save(out_path, format="PNG")
    return out_path


def save_pil_png(image: Image.Image, paths: list[str]) -> str:
    fd, out_path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    paths.append(out_path)
    rgb = image.convert("RGB")
    rgb.save(out_path, format="PNG")
    return out_path


def run_paddle_ocr(
    image_path: str,
    predict_kwargs: Optional[dict[str, Any]] = None,
    *,
    engine: Optional[PaddleOCR] = None,
) -> Any:
    ocr = engine if engine is not None else get_ocr()
    kwargs = dict(predict_kwargs or {})
    try:
        if hasattr(ocr, "predict"):
            return ocr.predict(image_path, **kwargs)
        if hasattr(ocr, "ocr"):
            sig = inspect.signature(ocr.ocr)
            ocr_kw: dict[str, Any] = {}
            if "cls" in sig.parameters:
                ocr_kw["cls"] = True
            return ocr.ocr(image_path, **ocr_kw)
    except Exception as exc:  # noqa: BLE001
        logger.exception("OCR échoué")
        raise HTTPException(
            status_code=500,
            detail="OCR échoué sur l'image",
        ) from exc
    raise HTTPException(status_code=500, detail="API PaddleOCR non reconnue")


def _warmup_paddle_gpu() -> None:
    """Une passe OCR minuscule pour charger noyaux / graphes GPU avant la première requête réelle."""
    try:
        import numpy as np
        from PIL import Image as PILImage

        fd, warm_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        paths_acc: list[str] = [warm_path]
        PILImage.fromarray(np.full((48, 200, 3), 255, dtype=np.uint8)).save(warm_path)
        run_paddle_ocr(warm_path)
        remove_paths(paths_acc)
        logger.info("Warmup GPU Paddle effectué.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Warmup GPU Paddle ignoré: %s", exc)


def _poly_to_quad_points(poly: Any) -> list[list[float]]:
    """Convertit un polygone (liste ou ndarray) en 4 points [x, y]."""
    if poly is None:
        return []
    seq = poly.tolist() if hasattr(poly, "tolist") else poly
    if not isinstance(seq, list):
        return []
    pts: list[list[float]] = []
    for p in seq[:4]:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            pts.append([float(p[0]), float(p[1])])
    return pts if len(pts) == 4 else []


def _flatten_paddlex_style(obj: Any) -> list[tuple[list[list[float]], str, float]]:
    """Sortie PaddleOCR 3.x / PaddleX : dict ou liste de résultats avec rec_*."""
    if obj is None:
        return []
    if isinstance(obj, list):
        acc: list[tuple[list[list[float]], str, float]] = []
        for item in obj:
            acc.extend(_flatten_paddlex_style(item))
        return acc

    mapping: Any = obj if isinstance(obj, dict) else None
    if mapping is None and hasattr(obj, "keys") and hasattr(obj, "__getitem__"):
        try:
            if "rec_texts" in obj.keys():  # type: ignore[union-attr]
                mapping = obj
        except (TypeError, AttributeError):
            mapping = None

    if mapping is None:
        return []
    if isinstance(mapping, dict) and mapping.get("error"):
        return []
    try:
        texts = mapping["rec_texts"]
        scores = mapping["rec_scores"]
        polys = mapping["rec_polys"]
    except (TypeError, KeyError):
        return []
    lines: list[tuple[list[list[float]], str, float]] = []
    for i, text in enumerate(texts):
        if isinstance(text, tuple):
            text = text[0]
        conf = float(scores[i]) if i < len(scores) else 1.0
        poly = polys[i] if i < len(polys) else None
        box = _poly_to_quad_points(poly)
        if len(box) == 4:
            lines.append((box, str(text), conf))
    return lines


def _flatten_ocr_lines(raw: Any) -> list[tuple[list[list[float]], str, float]]:
    """Normalise la sortie PaddleOCR en liste de (box4, texte, score)."""
    px = _flatten_paddlex_style(raw)
    if px:
        return px

    lines: list[tuple[list[list[float]], str, float]] = []
    if raw is None:
        return lines
    if not isinstance(raw, list):
        return lines

    # PaddleOCR 2.x classique: [ page0, page1, ... ] où chaque page est
    # [ [box, (texte, score)], ... ] ou None.
    for page in raw:
        if page is None:
            continue
        if not isinstance(page, list):
            continue
        for item in page:
            if item is None:
                continue
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            box, rec = item[0], item[1]
            if not isinstance(rec, (list, tuple)) or len(rec) < 2:
                continue
            text, conf = rec[0], float(rec[1])
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            pts: list[list[float]] = []
            for p in box[:4]:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    pts.append([float(p[0]), float(p[1])])
                else:
                    break
            if len(pts) != 4:
                continue
            lines.append((pts, str(text), conf))
    return lines


def add_absolute_boxes(
    lines: list[dict[str, Any]],
    offset_x: int,
    offset_y: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in lines:
        new_line = dict(line)
        box = line.get("box")
        if isinstance(box, list) and len(box) == 4:
            new_line["box_absolute"] = [
                [float(p[0]) + offset_x, float(p[1]) + offset_y]
                if isinstance(p, (list, tuple)) and len(p) >= 2
                else p
                for p in box
            ]
        out.append(new_line)
    return out


def normalize_ocr_result(
    raw: Any,
    filename: str,
    crop: Optional[dict[str, Any]],
    absolute_boxes: bool,
) -> dict[str, Any]:
    flat = _flatten_ocr_lines(raw)
    line_dicts: list[dict[str, Any]] = [
        {
            "text": t,
            "confidence": round(c, 4),
            "box": b,
        }
        for b, t, c in flat
    ]
    full_text = "\n".join(t for _, t, _ in flat)

    if crop is not None and absolute_boxes:
        ox = int(crop["x"])
        oy = int(crop["y"])
        line_dicts = add_absolute_boxes(line_dicts, ox, oy)

    return {
        "filename": filename,
        "crop": crop,
        "text": full_text,
        "lines": line_dicts,
    }


def parse_bool_absolute_boxes(
    query_val: Optional[bool],
    form_val: Optional[str],
) -> bool:
    if query_val is not None:
        return bool(query_val)
    if form_val is None:
        return True
    s = str(form_val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise HTTPException(
        status_code=400,
        detail="absolute_boxes doit être true ou false",
    )


def ratios_to_pixels(
    x_ratio: float,
    y_ratio: float,
    w_ratio: float,
    h_ratio: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    for name, v in (
        ("x_ratio", x_ratio),
        ("y_ratio", y_ratio),
        ("w_ratio", w_ratio),
        ("h_ratio", h_ratio),
    ):
        if v < 0 or v > 1:
            raise HTTPException(
                status_code=400,
                detail=f"Ratios hors limites: {name} doit être entre 0 et 1",
            )
    if x_ratio + w_ratio > 1.0 + 1e-9 or y_ratio + h_ratio > 1.0 + 1e-9:
        raise HTTPException(
            status_code=400,
            detail="Ratios invalides: x_ratio+w_ratio et y_ratio+h_ratio doivent être <= 1",
        )
    x = int(round(x_ratio * image_width))
    y = int(round(y_ratio * image_height))
    w = int(round(w_ratio * image_width))
    h = int(round(h_ratio * image_height))
    return x, y, w, h


def _filter_predict_kwargs(ocr: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    if not kwargs:
        return {}
    sig = inspect.signature(ocr.predict)
    allowed = set(sig.parameters.keys()) - {"self", "input"}
    return {k: v for k, v in kwargs.items() if k in allowed}


def _captcha_predict_page() -> dict[str, Any]:
    return {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "text_det_thresh": 0.12,
        "text_det_box_thresh": 0.22,
        "text_rec_score_thresh": 0.08,
    }


def _captcha_predict_sensitive() -> dict[str, Any]:
    """Seuils plus bas pour rattraper des caractères faibles (V, c, etc.)."""
    return {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "text_det_thresh": 0.08,
        "text_det_box_thresh": 0.18,
        "text_rec_score_thresh": 0.05,
    }


def _captcha_predict_with_textline() -> dict[str, Any]:
    """Optionnel : orientation par ligne (utile sur certains crops)."""
    d = dict(_captcha_predict_page())
    d["use_textline_orientation"] = True
    return d


def _line_xy_bounds(line: dict[str, Any]) -> tuple[float, float, float, float]:
    box = line.get("box")
    if not isinstance(box, list) or len(box) < 2:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [float(p[0]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
    ys = [float(p[1]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
    if not xs or not ys:
        return (0.0, 0.0, 0.0, 0.0)
    return min(xs), min(ys), max(xs), max(ys)


def _line_y_bounds(line: dict[str, Any]) -> tuple[float, float]:
    box = line.get("box")
    if not isinstance(box, list) or len(box) < 2:
        return (0.0, 0.0)
    ys = [float(p[1]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
    if not ys:
        return (0.0, 0.0)
    return min(ys), max(ys)


def captcha_match_key(s: str) -> str:
    """
    Clé pour comparer au texte attendu : uniquement caractères alphanumériques,
    insensible à la casse (MTCaptcha / nom de fichier).
    """
    return "".join(re.findall(r"[A-Za-z0-9]", s or "")).casefold()


def _env_captcha_fast_default() -> bool:
    """Mode rapide par défaut si OCR_CAPTCHA_FAST=1|true|yes|on."""
    v = os.environ.get("OCR_CAPTCHA_FAST", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _fallback_captcha_roi(img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Bande par défaut si aucune ancre ni détection géométrique (dépend du ratio)."""
    portrait = img_h > img_w * 1.12
    if portrait:
        return (
            int(img_w * 0.06),
            int(img_h * 0.18),
            int(img_w * 0.88),
            int(img_h * 0.18),
        )
    return (
        int(img_w * 0.05),
        int(img_h * 0.19),
        int(img_w * 0.90),
        int(img_h * 0.22),
    )


def _matches_privacy_anchor(t_compact: str) -> bool:
    """Ligne type « Confidentialité » / conditions (OCR bruité)."""
    needles = (
        "confidentialit",
        "confidentia",
        "nfidential",
        "onfident",
        "confid",
        "conditions",
        "conditgener",
        "politique",
    )
    return any(n in t_compact for n in needles)


def _matches_instruction_anchor(t_compact: str) -> bool:
    """Ligne sous le captcha : consigne de saisie (OCR bruité)."""
    tc = t_compact.replace("'", "").replace("`", "")
    if "texte" in tc and any(
        x in tc for x in ("image", "1mage", "lmage", "imag", "1mag")
    ):
        return True
    if tc.startswith("entrer") and len(tc) <= 40:
        return True
    if tc.startswith("entree") and len(tc) <= 40:
        return True
    if "sais" in tc and "texte" in tc:
        return True
    if "tapez" in tc or "saisissez" in tc:
        return True
    return False


def _anchor_band_roi(
    privacy_bottom_y: float,
    instruct_top_y: float,
    img_w: int,
    img_h: int,
) -> Optional[tuple[int, int, int, int]]:
    """
    Bande entre le bas du bloc « confidentialité » et le haut de la consigne.
    Gère l’ordre inversé en y (capture retournée / ordre de lignes OCR atypique).
    """
    margin_y = max(6, img_h // 160)
    margin_x = max(6, img_w // 100)
    if privacy_bottom_y < instruct_top_y:
        y0 = int(privacy_bottom_y + margin_y)
        y1 = int(instruct_top_y - margin_y)
    else:
        y0 = int(instruct_top_y + margin_y)
        y1 = int(privacy_bottom_y - margin_y)
    if y1 <= y0 + 14:
        return None
    h = y1 - y0
    if h > img_h * 0.72 or h < img_h * 0.04:
        return None
    return (margin_x, y0, img_w - 2 * margin_x, h)


def find_captcha_roi_geometric(
    lines: list[dict[str, Any]],
    img_w: int,
    img_h: int,
) -> Optional[tuple[int, int, int, int]]:
    """
    Sans ancres lisibles : repère la ligne la plus « large » type mot-captcha
    (lettres collées, hors libellés UI évidents).
    """
    noise_sub = (
        "confidential",
        "condition",
        "entrer",
        "entree",
        "texte",
        "image",
        "mtcaptcha",
        "propuls",
        "serveur",
        "requ",
        "verif",
        "etape",
        "automati",
        "pourquoi",
        "fiche",
        "vote",
    )
    best: Optional[tuple[float, float, float, float, float]] = None
    for line in lines:
        raw = (line.get("text") or "").strip()
        tc = re.sub(r"\s+", "", raw.casefold())
        if any(ns in tc for ns in noise_sub):
            continue
        conf = float(line.get("confidence") or 0)
        if conf < 0.18:
            continue
        alnum = "".join(re.findall(r"[A-Za-z0-9]", raw))
        if len(alnum) < 4 or len(alnum) > 12:
            continue
        letters = sum(1 for c in alnum if c.isalpha())
        if letters < max(3, int(len(alnum) * 0.75)):
            continue
        mn_x, mn_y, mx_x, mx_y = _line_xy_bounds(line)
        bw, bh = mx_x - mn_x, mx_y - mn_y
        if bw < img_w * 0.10 or bh < 7 or bh > img_h * 0.42:
            continue
        cy = (mn_y + mx_y) / 2.0
        if cy < img_h * 0.04 or cy > img_h * 0.94:
            continue
        span = bw
        score = span - 2.2 * bh
        if best is None or score > best[0]:
            best = (score, mn_x, mn_y, mx_x, mx_y)
    if best is None:
        return None
    _, mn_x, mn_y, mx_x, mx_y = best
    pad_x = max(10, int((mx_x - mn_x) * 0.12))
    pad_y = max(8, int((mx_y - mn_y) * 0.55))
    x0 = int(max(0, mn_x - pad_x))
    y0 = int(max(0, mn_y - pad_y))
    x1 = int(min(img_w, mx_x + pad_x))
    y1 = int(min(img_h, mx_y + pad_y))
    return clamp_roi(x0, y0, x1 - x0, y1 - y0, img_w, img_h)


def _resolve_captcha_roi(
    lines: list[dict[str, Any]],
    img_w: int,
    img_h: int,
) -> tuple[tuple[int, int, int, int], str]:
    """Retourne (x, y, w, h) et la méthode utilisée pour le debug."""
    privacy_bottom: Optional[float] = None
    instruct_y1_candidates: list[float] = []
    for line in lines:
        t_compact = re.sub(r"\s+", "", (line.get("text") or "").casefold())
        y1, y2 = _line_y_bounds(line)
        if _matches_privacy_anchor(t_compact) and y2 < img_h * 0.88:
            privacy_bottom = y2 if privacy_bottom is None else max(privacy_bottom, y2)
        if _matches_instruction_anchor(t_compact) and y1 > img_h * 0.12:
            instruct_y1_candidates.append(float(y1))
    instruct_top: Optional[float] = None
    if instruct_y1_candidates:
        if privacy_bottom is not None:
            below_priv = [
                y for y in instruct_y1_candidates if y > float(privacy_bottom) + 25.0
            ]
            instruct_top = min(below_priv) if below_priv else min(instruct_y1_candidates)
        else:
            instruct_top = min(instruct_y1_candidates)
    if privacy_bottom is not None and instruct_top is not None:
        band = _anchor_band_roi(privacy_bottom, instruct_top, img_w, img_h)
        if band is not None:
            if privacy_bottom < instruct_top:
                return band, "anchor"
            return band, "anchor_inverted_y"
    geo = find_captcha_roi_geometric(lines, img_w, img_h)
    if geo is not None:
        return geo, "geometric"
    return _fallback_captcha_roi(img_w, img_h), "fallback"


def find_captcha_roi_pixels(
    lines: list[dict[str, Any]],
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    roi, _method = _resolve_captcha_roi(lines, img_w, img_h)
    return roi


def expand_captcha_roi_clamped(
    rect: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    """
    Agrandit le ROI : plus de marge en bas (souvent le dernier caractère est coupé)
    et un peu sur les côtés.
    """
    x, y, w, h = rect
    px = max(10, int(w * 0.075))
    py_top = max(8, int(h * 0.08))
    py_bot = max(16, int(h * 0.24))
    return clamp_roi(x - px, y - py_top, w + 2 * px, h + py_top + py_bot, img_w, img_h)


def _merge_captcha_tokens(
    lines: list[dict[str, Any]],
    strict_ui: bool,
    crop_w: int,
) -> str:
    noise = (
        "entrer",
        "texte",
        "image",
        "confidential",
        "condition",
        "mtcaptcha",
        "propuls",
        "serveur",
        "vote",
        "fiche",
        "requ",
        "verif",
        "cette",
        "etape",
        "automati",
        "pourquoi",
        "story",
        "immers",
        "serieux",
        "staff",
        "ecoute",
        "optim",
        "pousse",
        "classe",
        "ameliore",
        "http",
        "top-serveurs",
    )
    max_span = max(100, int(crop_w * 0.62))
    items: list[tuple[float, float, str, float]] = []
    for line in lines:
        t_raw = (line.get("text") or "").strip()
        conf = float(line.get("confidence") or 0)
        if not t_raw:
            continue
        if strict_ui:
            tl = t_raw.casefold()
            if any(s in tl for s in noise):
                continue
        box = line.get("box") or []
        xs = [float(p[0]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
        ys = [float(p[1]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
        if not xs or not ys:
            continue
        span_x = max(xs) - min(xs)
        if span_x > max_span:
            continue
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        items.append((cy, cx, t_raw, conf))
    if not items:
        return ""
    items.sort(key=lambda z: (round(z[0] / 48.0), z[1]))
    raw_join = "".join(z[2] for z in items)
    return "".join(re.findall(r"[A-Za-z0-9]", raw_join))


def _best_captcha_token_line(lines: list[dict[str, Any]], crop_w: int) -> str:
    """Choisit une seule ligne plausible (captcha court, boîte pas trop large)."""
    max_span = max(100, int(crop_w * 0.85))
    candidates: list[tuple[float, int, float, str]] = []
    for line in lines:
        t_raw = (line.get("text") or "").strip()
        conf = float(line.get("confidence") or 0)
        if not t_raw or conf < 0.14:
            continue
        alnum = "".join(re.findall(r"[A-Za-z0-9]", t_raw))
        if len(alnum) < 3 or len(alnum) > 16:
            continue
        box = line.get("box") or []
        xs = [float(p[0]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
        if not xs:
            continue
        span_x = max(xs) - min(xs)
        if span_x > max_span:
            continue
        len_score = -abs(len(alnum) - 6)
        candidates.append((conf, len_score, -span_x, alnum))
    if not candidates:
        return ""
    candidates.sort(reverse=True)
    return candidates[0][3]


def _merge_captcha_row_clusters(lines: list[dict[str, Any]], crop_w: int) -> str:
    """Regroupe les petites détections sur une même ligne (y proche) pour reconstituer le mot."""
    max_span = max(100, int(crop_w * 0.62))
    clusters: dict[int, list[tuple[float, str, float]]] = {}
    for line in lines:
        t_raw = (line.get("text") or "").strip()
        conf = float(line.get("confidence") or 0)
        if not t_raw or conf < 0.08:
            continue
        box = line.get("box") or []
        xs = [float(p[0]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
        ys = [float(p[1]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
        if not xs or not ys:
            continue
        span_x = max(xs) - min(xs)
        if span_x > max_span * 1.25:
            continue
        cy = sum(ys) / len(ys)
        cx = min(xs)
        bucket = int(round(cy / 18.0)) * 18
        clusters.setdefault(bucket, []).append((cx, t_raw, conf))
    best = ""
    for _bk, parts in clusters.items():
        parts.sort(key=lambda z: z[0])
        joined = "".join(re.findall(r"[A-Za-z0-9]", "".join(p[1] for p in parts)))
        if len(joined) > len(best):
            best = joined
    return best


def _concat_xsorted_small_fragments_only(lines: list[dict[str, Any]]) -> str:
    """Concatène des fragments courts (1–4 caractères) triés par x (ex. R,J,V,Y séparés)."""
    parts: list[tuple[float, str]] = []
    for line in lines:
        conf = float(line.get("confidence") or 0)
        if conf < 0.12:
            continue
        t_raw = (line.get("text") or "").strip()
        alnum = "".join(re.findall(r"[A-Za-z0-9]", t_raw))
        if not alnum or len(alnum) > 6:
            continue
        box = line.get("box") or []
        xs = [float(p[0]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
        if not xs:
            continue
        parts.append((min(xs), alnum))
    if len(parts) < 2:
        return ""
    parts.sort(key=lambda z: z[0])
    joined = "".join(p[1] for p in parts)
    if len(joined) < 4:
        return ""
    return joined


def preprocess_captcha_crop_soft(cropped: Image.Image, paths: list[str]) -> str:
    """Variante plus douce (moins de contraste) pour traits fins."""
    im = cropped.convert("RGB")
    w, h = im.size
    max_side = min(560, int(max(w, h) * 2.0))
    scale = max_side / max(max(w, h), 1)
    nw = max(40, min(920, int(w * scale)))
    nh = max(40, min(340, int(h * scale)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    im = ImageEnhance.Contrast(im).enhance(1.16)
    im = ImageEnhance.Sharpness(im).enhance(1.32)
    return save_pil_png(im, paths)


def preprocess_captcha_crop_gray(cropped: Image.Image, paths: list[str]) -> str:
    """Niveaux de gris + autocontrast : parfois meilleur sur captchas colorés."""
    im = cropped.convert("L")
    im = ImageOps.autocontrast(im, cutoff=1)
    im = im.convert("RGB")
    w, h = im.size
    scale = min(2.25, 540 / max(max(w, h), 1))
    nw = max(48, int(w * scale))
    nh = max(48, int(h * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    im = ImageEnhance.Contrast(im).enhance(1.4)
    return save_pil_png(im, paths)


def preprocess_captcha_crop_image(cropped: Image.Image, paths: list[str]) -> str:
    im = cropped.convert("RGB")
    w, h = im.size
    # Ne pas agrandir excessivement (évite halucinations type « pleine largeur »).
    max_side = min(520, int(max(w, h) * 1.9))
    if max(w, h) < 180:
        max_side = min(480, int(max(w, h) * 2.1))
    scale = max_side / max(max(w, h), 1)
    nw = max(40, min(960, int(w * scale)))
    nh = max(40, min(360, int(h * scale)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    im = ImageEnhance.Contrast(im).enhance(1.38)
    im = ImageEnhance.Sharpness(im).enhance(1.15)
    return save_pil_png(im, paths)


def preprocess_captcha_crop_xl(cropped: Image.Image, paths: list[str]) -> str:
    """Agrandit fortement le crop (traits fins / petits captchas)."""
    im = cropped.convert("RGB")
    w, h = im.size
    max_side = min(760, int(max(w, h) * 2.55))
    if max(w, h) < 200:
        max_side = min(800, int(max(w, h) * 2.75))
    scale = max_side / max(max(w, h), 1)
    nw = max(56, min(980, int(w * scale)))
    nh = max(44, min(380, int(h * scale)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    im = ImageEnhance.Contrast(im).enhance(1.28)
    im = ImageEnhance.Sharpness(im).enhance(1.38)
    return save_pil_png(im, paths)


def _dedupe_captcha_lines(lines: list[dict[str, Any]], cell: int = 18) -> list[dict[str, Any]]:
    """Fusionne les doublons issus de passes multiples (même texte + position proche)."""
    best: dict[tuple[int, int, str], dict[str, Any]] = {}
    for line in lines:
        t = (line.get("text") or "").strip()
        box = line.get("box") or []
        xs = [float(p[0]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
        ys = [float(p[1]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
        if not t or not xs or not ys:
            continue
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        mk = captcha_match_key(t)
        key = (int(cx // cell), int(cy // cell), mk if mk else t.casefold())
        conf = float(line.get("confidence") or 0)
        prev = best.get(key)
        if prev is None or conf > float(prev.get("confidence") or 0):
            best[key] = line
    return list(best.values())


def _fix_leading_lowercase_mixed(s: str) -> str:
    """Corrige 'rLJW' -> 'RLJW' quand le reste du token est en majuscules."""
    if len(s) < 2:
        return s
    if s[0].islower() and sum(1 for c in s[1:] if c.isupper()) >= max(1, len(s) // 3):
        return s[0].upper() + s[1:]
    return s


def _lines_fullpage_to_crop_space(
    lines: list[dict[str, Any]],
    rect: tuple[int, int, int, int],
    *,
    inflate_ratio: float = 0.035,
) -> list[dict[str, Any]]:
    ox, oy, cw, ch = rect
    ix = max(4.0, cw * inflate_ratio)
    iy = max(4.0, ch * inflate_ratio)
    out: list[dict[str, Any]] = []
    for line in lines:
        box = line.get("box")
        if not isinstance(box, list) or len(box) < 2:
            continue
        xs = [float(p[0]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
        ys = [float(p[1]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
        if not xs or not ys:
            continue
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        if not (
            ox - ix <= cx <= ox + cw + ix and oy - iy <= cy <= oy + ch + iy
        ):
            continue
        new_box = [
            [float(p[0]) - ox, float(p[1]) - oy]
            if isinstance(p, (list, tuple)) and len(p) > 1
            else p
            for p in box
        ]
        out.append(
            {
                "text": line.get("text", ""),
                "confidence": line.get("confidence", 0.0),
                "box": new_box,
            }
        )
    return out


def _score_captcha_string(s: str) -> float:
    """Score un token alphanumérique (captcha MTCaptcha : surtout des lettres, ~5 car.)."""
    al = "".join(re.findall(r"[A-Za-z0-9]", s))
    L = len(al)
    if L < 3:
        return -1.0e6
    if L > 14:
        return -1.0e5 - float(L)
    digits = sum(c.isdigit() for c in al)
    letters = sum(c.isalpha() for c in al)
    score = 3.5 * float(letters) - 6.5 * float(digits) - 0.75 * abs(float(L) - 5.5)
    if digits >= 2 and letters >= L - 1:
        score -= 4.0 * float(digits)
    if digits >= 3 and letters <= 3:
        score -= 25.0
    low = s.casefold()
    for junk in ("http", "www.", ".com", "top-", "serveur"):
        if junk in low:
            score -= 80.0
    return score


def _pick_best_captcha_pool(parts: list[str]) -> str:
    """Choisit la meilleure chaîne parmi fusion / cluster / ligne unique (crop + pleine page)."""
    best_by_key: dict[str, tuple[float, str]] = {}
    for p in parts:
        t = (p or "").strip()
        al = "".join(re.findall(r"[A-Za-z0-9]", t))
        if len(al) < 3:
            continue
        k = al.casefold()
        sc = _score_captcha_string(al)
        prev = best_by_key.get(k)
        if prev is None or sc > prev[0]:
            best_by_key[k] = (sc, al)
    if not best_by_key:
        return ""
    return max(best_by_key.values(), key=lambda z: z[0])[1]


def _pick_captcha_from_candidates(parts: list[str]) -> str:
    pool = [p for p in parts if p and len(p) >= 2]
    if not pool:
        pool = [p for p in parts if p]
    if not pool:
        return ""

    def score_alnum(s: str) -> float:
        al = "".join(re.findall(r"[A-Za-z0-9]", s))
        if not al:
            return -1e9
        letters = sum(1 for c in al if c.isalpha())
        digits = sum(1 for c in al if c.isdigit())
        return letters - 2.5 * digits - abs(len(al) - 5.0)

    dedup: list[str] = []
    seen_k: set[str] = set()
    for p in pool:
        k = captcha_match_key(p)
        if not k or k in seen_k:
            continue
        seen_k.add(k)
        dedup.append(p)
    if not dedup:
        dedup = pool
    return max(dedup, key=score_alnum)


def _merge_fullpage_lines_for_roi(
    a: list[dict[str, Any]],
    b: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fusionne deux passes page entière (ancres) en gardant la meilleure conf par grappe."""
    best: dict[tuple[int, int, str], dict[str, Any]] = {}
    for line in a + b:
        t = (line.get("text") or "").strip()
        if not t:
            continue
        mn_x, mn_y, mx_x, mx_y = _line_xy_bounds(line)
        if mx_x <= mn_x:
            continue
        cx = (mn_x + mx_x) / 2.0
        cy = (mn_y + mx_y) / 2.0
        key = (int(cx // 28), int(cy // 28), captcha_match_key(t))
        conf = float(line.get("confidence") or 0)
        prev = best.get(key)
        if prev is None or conf > float(prev.get("confidence") or 0):
            best[key] = line
    return list(best.values())


def run_captcha_mtcaptcha_pipeline(
    upload: UploadFile,
    *,
    fast: bool = False,
) -> dict[str, Any]:
    paths: list[str] = []
    ocr = get_ocr()
    pk = _filter_predict_kwargs(ocr, _captcha_predict_page())
    filename = upload.filename or "upload"
    is_fast = bool(fast)
    try:
        src_path = save_upload_to_temp(upload, paths)
        src_path = normalize_upload_to_exif_upright(src_path, paths)
        img_w, img_h = get_image_size(src_path)
        prepped_full = preprocess_image(src_path, paths)
        raw_full = run_paddle_ocr(prepped_full, pk)
        lines_pass1 = [
            {"text": t, "confidence": round(c, 4), "box": b}
            for b, t, c in _flatten_ocr_lines(raw_full)
        ]
        if is_fast:
            lines_full = list(lines_pass1)
        else:
            pk_sensitive = _filter_predict_kwargs(ocr, _captcha_predict_sensitive())
            raw_full2 = run_paddle_ocr(prepped_full, pk_sensitive)
            lines_pass2 = [
                {"text": t, "confidence": round(c, 4), "box": b}
                for b, t, c in _flatten_ocr_lines(raw_full2)
            ]
            lines_full = _merge_fullpage_lines_for_roi(lines_pass1, lines_pass2)
        roi_rect, roi_method = _resolve_captcha_roi(lines_full, img_w, img_h)
        x, y, w, h = roi_rect
        clamped0 = clamp_roi(x, y, w, h, img_w, img_h)
        clamped = expand_captcha_roi_clamped(clamped0, img_w, img_h)
        cropped = crop_image(src_path, clamped)
        ocr_crop = get_ocr_captcha_crop()

        if is_fast:
            rounds = [
                (preprocess_captcha_crop_xl, _captcha_predict_sensitive()),
            ]
        else:
            rounds = [
                (preprocess_captcha_crop_image, _captcha_predict_page()),
                (preprocess_captcha_crop_xl, _captcha_predict_sensitive()),
                (preprocess_captcha_crop_soft, _captcha_predict_page()),
                (preprocess_captcha_crop_gray, _captcha_predict_sensitive()),
            ]
            tl_f = _filter_predict_kwargs(ocr_crop, _captcha_predict_with_textline())
            if tl_f.get("use_textline_orientation"):
                rounds.append(
                    (preprocess_captcha_crop_soft, _captcha_predict_with_textline())
                )

        merged_raw_lines: list[dict[str, Any]] = []
        for prep_fn, kw_raw in rounds:
            pk2 = _filter_predict_kwargs(ocr_crop, kw_raw)
            cap_path = prep_fn(cropped, paths)
            raw_cap = run_paddle_ocr(cap_path, pk2, engine=ocr_crop)
            for b, t, c in _flatten_ocr_lines(raw_cap):
                merged_raw_lines.append(
                    {"text": t, "confidence": round(c, 4), "box": b}
                )

        rapid_used = False
        if not is_fast:
            ro = get_rapid_captcha_ocr()
            if ro is not None:
                try:
                    rpath_img = preprocess_captcha_crop_image(cropped, paths)
                    rpath_xl = preprocess_captcha_crop_xl(cropped, paths)

                    def _rapid_lines(path: str, inst: Any) -> list[dict[str, Any]]:
                        return list(_flatten_rapid_ocr_result(inst(path)))

                    if _env_captcha_parallel_rapid():
                        rob = get_rapid_captcha_ocr_b()
                        if rob is not None:
                            with ThreadPoolExecutor(max_workers=2) as pool:
                                fut_img = pool.submit(_rapid_lines, rpath_img, ro)
                                fut_xl = pool.submit(_rapid_lines, rpath_xl, rob)
                                for line in fut_img.result() + fut_xl.result():
                                    merged_raw_lines.append(line)
                            rapid_used = True
                        else:
                            for line in _rapid_lines(rpath_img, ro) + _rapid_lines(rpath_xl, ro):
                                merged_raw_lines.append(line)
                            rapid_used = True
                    else:
                        for line in _rapid_lines(rpath_img, ro) + _rapid_lines(rpath_xl, ro):
                            merged_raw_lines.append(line)
                        rapid_used = True
                except Exception as exc:  # noqa: BLE001
                    logger.warning("RapidOCR sur crop captcha a échoué: %s", exc)

        lines_cap = _dedupe_captcha_lines(merged_raw_lines)
        cw, ch = clamped[2], clamped[3]
        lines_fb_crop = _lines_fullpage_to_crop_space(lines_full, clamped)

        def _line_sort_key(line: dict[str, Any]) -> tuple[float, float]:
            box = line.get("box") or []
            xs = [float(p[0]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
            ys = [float(p[1]) for p in box if isinstance(p, (list, tuple)) and len(p) > 1]
            if xs and ys:
                return (sum(ys) / len(ys), min(xs))
            return (0.0, 0.0)

        lines_cap_sorted = sorted(lines_cap, key=_line_sort_key)

        def pack(lines_local: list[dict[str, Any]]) -> tuple[str, str, str, str, str]:
            s = _best_captcha_token_line(lines_local, cw)
            m = _merge_captcha_tokens(lines_local, strict_ui=True, crop_w=cw)
            c = _merge_captcha_row_clusters(lines_local, cw)
            xfrag = _concat_xsorted_small_fragments_only(lines_local)
            return s, m, c, xfrag, _pick_captcha_from_candidates([s, m, c, xfrag])

        s1, m1, c1, x1, p1 = pack(lines_cap_sorted)
        s2, m2, c2, x2, p2 = pack(lines_fb_crop)
        voted = _pick_best_captcha_pool([p1, p2, m1, c1, s1, x1, m2, c2, s2, x2])
        legacy = _pick_captcha_from_candidates([p1, p2])
        captcha_text = voted
        if legacy and _score_captcha_string(legacy) > _score_captcha_string(voted) + 0.5:
            captcha_text = legacy
        if not captcha_text:
            captcha_text = legacy
        if not captcha_text:
            captcha_text = _merge_captcha_tokens(lines_cap_sorted, strict_ui=False, crop_w=cw)
        if not captcha_text:
            captcha_text = _pick_captcha_from_candidates(
                [
                    _best_captcha_token_line(lines_fb_crop, cw),
                    _concat_xsorted_small_fragments_only(lines_fb_crop),
                ]
            )
        if not captcha_text:
            captcha_text = _best_captcha_token_line(lines_full, img_w) or _merge_captcha_tokens(
                lines_full, strict_ui=True, crop_w=img_w
            )
        captcha_text = _fix_leading_lowercase_mixed(captcha_text)
        meta: dict[str, Any] = {
            "mode": "pixels",
            "x": clamped[0],
            "y": clamped[1],
            "width": clamped[2],
            "height": clamped[3],
            "image_width": img_w,
            "image_height": img_h,
            "roi_method": roi_method,
            "rapidocr_enrichment": rapid_used,
            "pipeline": "fast" if is_fast else "full",
        }
        return {
            "filename": filename,
            "crop": meta,
            "captcha_text": captcha_text,
            "captcha_match_key": captcha_match_key(captcha_text),
            "lines": lines_cap_sorted,
        }
    finally:
        remove_paths(paths)


def run_ocr_pipeline(
    upload: UploadFile,
    *,
    crop_pixels: Optional[tuple[int, int, int, int]],
    crop_meta: Optional[dict[str, Any]],
    absolute_boxes: bool,
    predict_kwargs: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    paths: list[str] = []
    try:
        src_path = save_upload_to_temp(upload, paths)
        filename = upload.filename or "upload"

        if crop_pixels is None:
            prepped = preprocess_image(src_path, paths)
            raw = run_paddle_ocr(prepped, predict_kwargs)
            return normalize_ocr_result(raw, filename, crop=None, absolute_boxes=False)

        img_w, img_h = get_image_size(src_path)
        x, y, w, h = crop_pixels
        clamped = clamp_roi(x, y, w, h, img_w, img_h)
        cropped = crop_image(src_path, clamped)
        crop_path = save_pil_png(cropped, paths)
        prepped = preprocess_image(crop_path, paths)
        raw = run_paddle_ocr(prepped, predict_kwargs)

        meta = dict(crop_meta or {})
        meta.update(
            {
                "x": clamped[0],
                "y": clamped[1],
                "width": clamped[2],
                "height": clamped[3],
                "image_width": img_w,
                "image_height": img_h,
            }
        )
        return normalize_ocr_result(
            raw,
            filename,
            crop=meta,
            absolute_boxes=absolute_boxes,
        )
    finally:
        remove_paths(paths)


def _multipart_boundary_param(content_type: str) -> Optional[str]:
    """Extrait boundary=… du Content-Type, ou None si absent / invalide."""
    if not content_type or "multipart/form-data" not in content_type.lower():
        return None
    for segment in content_type.split(";")[1:]:
        segment = segment.strip()
        low = segment.lower()
        if low.startswith("boundary="):
            b = segment.split("=", 1)[1].strip().strip('"')
            return b if b else None
    return None


def _sniff_image_suffix(data: bytes) -> str:
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".bin"


def _upload_from_bytes(body: bytes, hint_name: Optional[str]) -> UploadFile:
    if not body:
        raise HTTPException(status_code=400, detail="Corps de requête vide")
    ext = _sniff_image_suffix(body)
    base = (hint_name or "upload").strip() or "upload"
    low = base.lower()
    if not any(low.endswith(s) for s in (".jpg", ".jpeg", ".png", ".webp", ".bin")):
        root, _old = os.path.splitext(base)
        base = f"{root}{ext}" if root else f"upload{ext}"
    buf = io.BytesIO(body)
    return UploadFile(filename=base, file=buf)


async def _parse_captcha_upload(
    request: Request,
    *,
    filename_hint: Optional[str],
) -> UploadFile:
    """
    Accepte :
    - multipart/form-data avec boundary + champ ``file`` (cas standard) ;
    - image/* ou application/octet-stream : corps brut = fichier image ;
    - multipart/form-data **sans** boundary (souvent n8n / clients qui fixent mal le header) :
      corps brut traité comme image (JPEG/PNG/WebP détecté par magic bytes).
    """
    ct_raw = request.headers.get("content-type") or ""
    ct = ct_raw.lower()
    boundary = _multipart_boundary_param(ct_raw)

    if "multipart/form-data" in ct:
        if boundary:
            try:
                form = await request.form()
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(
                    status_code=400,
                    detail=f"Multipart invalide: {exc}",
                ) from exc
            f = form.get("file")
            if f is None:
                raise HTTPException(
                    status_code=400,
                    detail="Champ multipart 'file' manquant (boundary présent).",
                )
            if not isinstance(f, UploadFile):
                raise HTTPException(
                    status_code=400,
                    detail="Le champ 'file' doit être un fichier (multipart).",
                )
            return f
        # multipart déclaré sans boundary (ex. « missing boundary » côté client)
        body = await request.body()
        return _upload_from_bytes(body, filename_hint)

    if ct.startswith("image/") or ct == "application/octet-stream":
        body = await request.body()
        return _upload_from_bytes(body, filename_hint)

    raise HTTPException(
        status_code=415,
        detail=(
            "Content-Type non supporté. Utiliser multipart/form-data avec champ "
            "'file' et boundary, ou image/jpeg|png|webp / application/octet-stream "
            "avec le corps brut de l'image. Query optionnelle : filename=nom.jpg"
        ),
    )


@app.post("/ocr/captcha")
async def ocr_captcha(
    request: Request,
    fast: Optional[bool] = Query(
        None,
        description="true=rapide, false=complet. Omis → variable OCR_CAPTCHA_FAST ou mode complet.",
    ),
    filename: Optional[str] = Query(
        None,
        description="Nom de fichier hint si corps brut (octet-stream / multipart sans boundary).",
    ),
) -> JSONResponse:
    """OCR ciblé zone MTCaptcha entre « Confidentialité » et « texte de l'image » / « Entrer »."""
    upload = await _parse_captcha_upload(request, filename_hint=filename)
    if not upload.filename:
        raise HTTPException(status_code=400, detail="Fichier manquant")
    if fast is None:
        use_fast = _env_captcha_fast_default()
    else:
        use_fast = bool(fast)
    result = run_captcha_mtcaptcha_pipeline(upload, fast=use_fast)
    return JSONResponse(result)


@app.get("/health")
def health() -> dict[str, Any]:
    out: dict[str, Any] = {"status": "ok"}
    if _runtime_device_info:
        out["paddle"] = {
            "backend": _runtime_device_info.get("backend"),
            "active_device": _runtime_device_info.get("active_device"),
            "compiled_with_cuda": _runtime_device_info.get("paddle_compiled_with_cuda"),
            "cuda_device_count": _runtime_device_info.get("cuda_device_count"),
        }
        if _runtime_device_info.get("probe_error"):
            out["paddle"]["probe_error"] = _runtime_device_info["probe_error"]
    try:
        import onnxruntime as ort  # noqa: PLC0415

        prov = ort.get_available_providers()
        out["onnxruntime"] = {
            "available_providers": prov,
            "device": str(getattr(ort, "get_device", lambda: "?")()),
            "rapidocr_will_use_cuda": _onnxruntime_cuda_ready(),
        }
    except Exception as exc:  # noqa: BLE001
        out["onnxruntime"] = {"error": str(exc)}
    out["note"] = (
        "Paddle : voir paddle.backend (gpu si CUDA visible au démarrage). "
        "RapidOCR : par défaut use_cuda=false ; le service passe det/cls/rec_use_cuda "
        "si rapidocr_will_use_cuda (CUDAExecutionProvider + get_device()==GPU). "
        "Image Dockerfile.gpu : remplacer onnxruntime par onnxruntime-gpu. "
        "Latence captcha : POST /ocr/captcha?fast=true ou OCR_CAPTCHA_FAST=1."
    )
    return out


@app.post("/ocr")
async def ocr_full(file: UploadFile = File(...)) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Fichier manquant")
    result = run_ocr_pipeline(
        file,
        crop_pixels=None,
        crop_meta=None,
        absolute_boxes=False,
    )
    return JSONResponse(result)


@app.post("/ocr/roi")
async def ocr_roi(
    file: UploadFile = File(...),
    x: int = Form(...),
    y: int = Form(...),
    width: int = Form(...),
    height: int = Form(...),
    absolute_boxes: Optional[bool] = Query(default=None),
    absolute_boxes_form: Optional[str] = Form(default=None, alias="absolute_boxes"),
) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Fichier manquant")
    abs_boxes = parse_bool_absolute_boxes(absolute_boxes, absolute_boxes_form)
    result = run_ocr_pipeline(
        file,
        crop_pixels=(x, y, width, height),
        crop_meta={"mode": "pixels"},
        absolute_boxes=abs_boxes,
    )
    return JSONResponse(result)


@app.post("/ocr/roi-ratio")
async def ocr_roi_ratio(
    file: UploadFile = File(...),
    x_ratio: float = Form(...),
    y_ratio: float = Form(...),
    w_ratio: float = Form(...),
    h_ratio: float = Form(...),
    absolute_boxes: Optional[bool] = Query(default=None),
    absolute_boxes_form: Optional[str] = Form(default=None, alias="absolute_boxes"),
) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Fichier manquant")
    abs_boxes = parse_bool_absolute_boxes(absolute_boxes, absolute_boxes_form)

    paths: list[str] = []
    try:
        src_path = save_upload_to_temp(file, paths)
        img_w, img_h = get_image_size(src_path)
        px = ratios_to_pixels(x_ratio, y_ratio, w_ratio, h_ratio, img_w, img_h)
    finally:
        remove_paths(paths)

    # Réinitialiser le flux du fichier pour la seconde lecture
    await file.seek(0)
    result = run_ocr_pipeline(
        file,
        crop_pixels=px,
        crop_meta={"mode": "pixels"},
        absolute_boxes=abs_boxes,
    )
    return JSONResponse(result)


@app.post("/ocr/debug-crop")
async def ocr_debug_crop(
    file: UploadFile = File(...),
    x: int = Form(...),
    y: int = Form(...),
    width: int = Form(...),
    height: int = Form(...),
) -> Response:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Fichier manquant")
    paths: list[str] = []
    try:
        src_path = save_upload_to_temp(file, paths)
        img_w, img_h = get_image_size(src_path)
        clamped = clamp_roi(x, y, width, height, img_w, img_h)
        cropped = crop_image(src_path, clamped)
        buf = io.BytesIO()
        cropped.convert("RGB").save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")
    finally:
        remove_paths(paths)
