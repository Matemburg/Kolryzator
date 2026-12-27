"""Automatyczne pobieranie i weryfikacja wag modeli ColorMNet, CMNET2 i DeOldify.

Wszystkie pliki są zapisywane w obrębie folderu projektu na dysku E:,
dzięki czemu dysk C: pozostaje czysty.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

BASE_DIR = Path(__file__).resolve().parent
CMNET2_DIR = BASE_DIR / "engines" / "cmnet2"
CMNET2_WEIGHTS = CMNET2_DIR / "weights"
CMNET2_MODELS = CMNET2_DIR / "models"
CMNET2_CKPTS = CMNET2_MODELS / "checkpoints"
DEOLDIFY_MODELS = BASE_DIR / "cache" / "models" / "deoldify"

ProgressFn = Optional[Callable[[float, str], None]]

# Pliki wspólne dla ColorMNet (DINOv2) i CMNET2 (DINOv3)
_SHARED_CMNET_FILES = [
    (
        "https://github.com/dan64/cmnet2/releases/download/v1.0.0/resnet18-5c106cde.pth",
        CMNET2_CKPTS / "resnet18-5c106cde.pth",
        None,
    ),
    (
        "https://github.com/dan64/cmnet2/releases/download/v1.0.0/resnet50-19c8e357.pth",
        CMNET2_CKPTS / "resnet50-19c8e357.pth",
        None,
    ),
]

ENGINE_DOWNLOADS: dict[str, list[tuple[str, Path, Optional[Path]]]] = {
    "colormnet": [
        *_SHARED_CMNET_FILES,
        (
            "https://github.com/dan64/cmnet2/releases/download/v1.0.0/DINOv2FeatureV6_LocalAtten_s2_154000.pth",
            CMNET2_WEIGHTS / "DINOv2FeatureV6_LocalAtten_s2_154000.pth",
            None,
        ),
        (
            "https://github.com/dan64/cmnet2/releases/download/v1.0.0/dinov2_vits14_pretrain.pth",
            CMNET2_CKPTS / "dinov2_vits14_pretrain.pth",
            None,
        ),
        (
            "https://github.com/dan64/cmnet2/releases/download/v1.0.0/facebookresearch_dinov2_main.zip",
            CMNET2_MODELS / "facebookresearch_dinov2_main.zip",
            CMNET2_MODELS / "facebookresearch_dinov2_main",
        ),
    ],
    "cmnet2": [
        *_SHARED_CMNET_FILES,
        (
            "https://github.com/dan64/cmnet2/releases/download/v1.3.0/DINOv3FeatureV6_LocalAtten_p374099.pth",
            CMNET2_WEIGHTS / "DINOv3FeatureV6_LocalAtten_p374099.pth",
            None,
        ),
        (
            "https://github.com/dan64/cmnet2/releases/download/v1.1.0/dinov3-vitb16.zip",
            CMNET2_WEIGHTS / "dinov3-vitb16.zip",
            CMNET2_WEIGHTS / "dinov3-vitb16",
        ),
    ],
    "deoldify": [
        (
            "https://data.deepai.org/deoldify/ColorizeVideo_gen.pth",
            DEOLDIFY_MODELS / "ColorizeVideo_gen.pth",
            None,
        ),
    ],
}

ENGINE_APPROX_SIZE: dict[str, str] = {
    "ddcolor": "już pobrany (DDColor ModelScope ~900 MB)",
    "colormnet": "~700 MB (DINOv2 + ColorMNet + ResNet)",
    "cmnet2": "~1,0 GB (DINOv3 ViT-B/16 + CMNET2 + ResNet)",
    "deoldify": "~834 MB (DeOldify ColorizeVideo_gen.pth)",
}


def _has_real_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(p.name != ".gitkeep" for p in directory.iterdir())


def is_engine_ready(engine_key: str) -> bool:
    if engine_key == "ddcolor":
        return True
    items = ENGINE_DOWNLOADS.get(engine_key, [])
    if not items:
        return False
    for _, dest, unzip_check in items:
        if unzip_check is not None:
            if not _has_real_files(unzip_check):
                return False
        else:
            if not dest.is_file() or dest.stat().st_size < 1024:
                return False
    return True


def _download_file(url: str, dest: Path, label: str, progress_cb: ProgressFn = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    try:
        import ssl
        import truststore
        ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        ctx = None

    req = urllib.request.Request(url, headers={"User-Agent": "KoloryzatorFilmow/1.0"})
    with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1 MB
        with open(part, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if progress_cb and total > 0:
                    mb_done = downloaded / (1024 * 1024)
                    mb_tot = total / (1024 * 1024)
                    progress_cb(downloaded / total, f"Pobieram {label}: {mb_done:.1f} / {mb_tot:.1f} MB")

    os.replace(part, dest)


def _extract_zip_clean(zip_path: Path, expected_dir: Path) -> None:
    expected_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = expected_dir.with_name(expected_dir.name + "_tmp_extract")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)

        entries = [p for p in tmp_dir.iterdir() if p.name != "__MACOSX"]
        if expected_dir.exists():
            shutil.rmtree(expected_dir)

        if len(entries) == 1 and entries[0].is_dir():
            shutil.move(str(entries[0]), str(expected_dir))
        else:
            shutil.move(str(tmp_dir), str(expected_dir))
            tmp_dir = None
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        # Usuń archiwum zip po poprawnym rozpakowaniu
        if zip_path.exists():
            try:
                zip_path.unlink()
            except OSError:
                pass


def ensure_engine_weights(engine_key: str, progress_cb: ProgressFn = None) -> None:
    """Pobiera brakujące pliki wag dla wybranego silnika."""
    if engine_key == "ddcolor":
        return

    items = ENGINE_DOWNLOADS.get(engine_key)
    if not items:
        raise ValueError(f"Nieznany silnik: {engine_key}")

    pending = []
    for url, dest, unzip_dir in items:
        if unzip_dir is not None:
            if not _has_real_files(unzip_dir):
                pending.append((url, dest, unzip_dir))
        else:
            if not dest.is_file() or dest.stat().st_size < 1024:
                pending.append((url, dest, None))

    if not pending:
        return

    n = len(pending)
    for idx, (url, dest, unzip_dir) in enumerate(pending):
        fname = dest.name
        base_f = idx / n
        span = 1.0 / n

        def sub_cb(frac: float, msg: str, _b=base_f, _s=span) -> None:
            if progress_cb:
                progress_cb(_b + frac * _s, msg)

        if progress_cb:
            progress_cb(base_f, f"Pobieram ({idx + 1}/{n}): {fname}...")

        _download_file(url, dest, fname, progress_cb=sub_cb)

        if unzip_dir is not None:
            if progress_cb:
                progress_cb(base_f + span * 0.95, f"Rozpakowuję {fname}...")
            _extract_zip_clean(dest, unzip_dir)

    if progress_cb:
        progress_cb(1.0, f"Wagi silnika '{engine_key}' są gotowe!")


def get_deoldify_weights_path() -> Path:
    return DEOLDIFY_MODELS / "ColorizeVideo_gen.pth"


def get_engines_status_markdown() -> str:
    labels = [
        ("ddcolor", "DDColor (zdjęciowy + anti-flicker)"),
        ("colormnet", "ColorMNet (DINOv2 + DDColor)"),
        ("cmnet2", "CMNET2 (DINOv3 + DDColor)"),
        ("deoldify", "DeOldify Video"),
    ]
    lines = []
    for key, name in labels:
        icon = "✅ gotowy" if is_engine_ready(key) else f"⬇️ do pobrania ({ENGINE_APPROX_SIZE[key]})"
        lines.append(f"- **{name}:** {icon}")
    return "\n".join(lines)
