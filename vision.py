"""Vision : détection (YOLO, optionnelle), recadrage, embeddings (CLIP optionnel, sinon descripteur léger).

LF_VISION=auto (défaut) essaie CLIP + YOLO s'ils sont installés, sinon bascule sur le mode « light »
(histogramme de couleurs + grille spatiale), qui fonctionne partout sans GPU ni téléchargement.
Pense à ré-entraîner le modèle (train.py) si tu changes de backend.
"""
import os
import pickle

import numpy as np
from PIL import Image

import config

_S = {"backend": None, "clip": None, "yolo": None, "cache": None, "dirty": False}


def _load():
    if _S["backend"]:
        return
    mode = os.getenv("LF_VISION", "auto").lower()
    if mode in ("auto", "clip"):
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            name = "openai/clip-vit-base-patch32"
            _S["clip"] = (CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name), torch)
            _S["backend"] = "clip"
        except Exception:
            pass
    if mode in ("auto", "clip", "yolo"):
        try:
            from ultralytics import YOLO
            _S["yolo"] = YOLO("yolov8n.pt")
        except Exception:
            pass
    _S["backend"] = _S["backend"] or "light"


def backend_name():
    _load()
    return _S["backend"] + ("+yolo" if _S["yolo"] is not None else "")


def _fg_crop(img):
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    mask = np.linalg.norm(a - np.median(border, axis=0), axis=2) > 40
    if mask.sum() < 0.01 * mask.size:
        return img
    ys, xs = np.where(mask)
    return img.crop((max(xs.min() - 4, 0), max(ys.min() - 4, 0), xs.max() + 4, ys.max() + 4))


def detect_crop(img):
    """Retourne (image recadrée sur l'objet, étiquette YOLO ou None)."""
    _load()
    if _S["yolo"] is not None:
        try:
            res = _S["yolo"](img, verbose=False)[0]
            best = max(((float(b.conf), res.names[int(b.cls)], b.xyxy[0].tolist()) for b in res.boxes), default=None)
            if best and best[0] >= 0.25:
                x1, y1, x2, y2 = [int(v) for v in best[2]]
                return img.crop((x1, y1, x2, y2)), best[1]
        except Exception:
            pass
    return _fg_crop(img), None


def _embed_light(crop):
    a = np.asarray(crop.convert("RGB").resize((48, 48)), dtype=np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    mask = np.linalg.norm(a - np.median(border, axis=0), axis=2) > 35
    px = a[mask] if mask.sum() > 20 else a.reshape(-1, 3)
    q = np.clip((px // 43).astype(int), 0, 5)
    hist = np.bincount(q[:, 0] * 36 + q[:, 1] * 6 + q[:, 2], minlength=216).astype(np.float32)
    hist /= hist.sum()
    grid = a.reshape(3, 16, 3, 16, 3).mean(axis=(1, 3)).reshape(-1) / 255.0
    v = np.concatenate([np.sqrt(hist), grid * 0.5])
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def embed(img):
    _load()
    crop, _ = detect_crop(img)
    if _S["clip"] is not None:
        model, proc, torch = _S["clip"]
        with torch.no_grad():
            v = model.get_image_features(**proc(images=crop.convert("RGB"), return_tensors="pt"))[0].numpy()
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)
    return _embed_light(crop)


def _cache_file():
    return config.DATA_DIR / f"emb_{backend_name().replace('+', '_')}.pkl"


def get_embedding(rel_path):
    if not rel_path:
        return None
    if _S["cache"] is None:
        f = _cache_file()
        _S["cache"] = pickle.loads(f.read_bytes()) if f.exists() else {}
    key = str(rel_path)
    if key not in _S["cache"]:
        p = config.abs_path(rel_path)
        if not p.exists():
            return None
        _S["cache"][key] = embed(Image.open(p))
        _S["dirty"] = True
    return _S["cache"][key]


def flush():
    if _S["dirty"] and _S["cache"] is not None:
        _cache_file().write_bytes(pickle.dumps(_S["cache"]))
        _S["dirty"] = False


def reset_cache():
    _S["cache"], _S["dirty"] = None, False
