"""Silnik koloryzacji filmów AI obsługujący 4 modele:

1. DDColor          — klatka po klatce + opcjonalna stabilizacja Optical Flow / EMA
2. ColorMNet        — DINOv2 + bank pamięci czasowej (klatka kluczowa z DDColor lub własna referencja)
3. CMNET2           — DINOv3 ViT-B/16 + bank pamięci XMem++ (najnowsza ewolucja ColorMNet)
4. DeOldify Video   — model wideo DynamicUnetWide w czystym PyTorch (bez legacy fastai)

Cechy wspólne:
- Strumieniowanie klatek przez wbudowany FFmpeg (bez zaśmiecania dysku).
- Pełna obsługa polskich znaków w ścieżkach na Windows.
- Zachowanie oryginalnej ścieżki dźwiękowej.
- Pełna ostrość oryginalnego kanału jasności L.
"""

from __future__ import annotations

import gc
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
HF_CACHE_DIR = CACHE_DIR / "hf"
TMP_DIR = CACHE_DIR / "tmp"
DDCOLOR_DIR = BASE_DIR / "DDColor"
CMNET2_DIR = BASE_DIR / "engines" / "cmnet2"
CMNET2_MODELS = CMNET2_DIR / "models"

# Przechowuj cache modeli i pliki tymczasowe na dysku E: (nie zaśmiecaj dysku C:)
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

if str(DDCOLOR_DIR) not in sys.path:
    sys.path.insert(0, str(DDCOLOR_DIR))

import cv2
import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from PIL import Image

from ddcolor import DDColor
from deoldify_torch import DeOldifyVideoPipeline
from model_downloads import ensure_engine_weights, get_deoldify_weights_path

# Główne silniki koloryzacji wideo
ENGINE_CHOICES: dict[str, str] = {
    "ColorMNet + DDColor (DINOv2 – stabilne kolory, bez migotania)": "colormnet",
    "CMNET2 + DDColor (DINOv3 – najwyższa jakość, zalecane ≥12 GB VRAM)": "cmnet2",
    "DeOldify Video (klasyczny model wideo, spokojne barwy)": "deoldify",
    "DDColor (najszybszy, klatka po klatce + anti-flicker)": "ddcolor",
}
DEFAULT_ENGINE_LABEL = "ColorMNet + DDColor (DINOv2 – stabilne kolory, bez migotania)"

# Dostępne warianty modeli DDColor (używane solo oraz do klatek kluczowych w ColorMNet/CMNET2)
MODEL_OPTIONS: dict[str, str] = {
    "DDColor ModelScope (zalecany – naturalne kolory)": "piddnad/ddcolor_modelscope",
    "DDColor Artistic (żywsze, cieplejsze kolory)": "piddnad/ddcolor_artistic",
    "DDColor Paper (wierny publikacji)": "piddnad/ddcolor_paper",
    "DDColor Tiny (szybszy, mniej VRAM)": "piddnad/ddcolor_paper_tiny",
}
DEFAULT_MODEL_LABEL = "DDColor ModelScope (zalecany – naturalne kolory)"


class DDColorHF(DDColor, PyTorchModelHubMixin):
    def __init__(self, config=None, **kwargs):
        if isinstance(config, dict):
            kwargs = {**config, **kwargs}
        super().__init__(**kwargs)


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool
    raw_codec: str = ""

    @property
    def estimated_frames(self) -> int:
        if self.duration <= 0 or self.fps <= 0:
            return 0
        return max(1, int(round(self.duration * self.fps)))


def get_ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def _parse_fps(text: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*fps", text)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*tbr", text)
    if m:
        return float(m.group(1))
    return 25.0


def probe_video(video_path: str) -> VideoInfo:
    """Odczytuje podstawowe metadane filmu bez wymagania ffprobe."""
    if not video_path or not os.path.isfile(video_path):
        raise FileNotFoundError(f"Nie znaleziono pliku: {video_path}")

    ffmpeg = get_ffmpeg_exe()
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", video_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    info = proc.stderr

    duration = 0.0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
    if m_dur:
        h, mn, s = m_dur.groups()
        duration = int(h) * 3600 + int(mn) * 60 + float(s)

    video_line = ""
    has_audio = False
    for line in info.splitlines():
        if "Stream #" in line and "Video:" in line and not video_line:
            video_line = line
        elif "Stream #" in line and "Audio:" in line:
            has_audio = True

    if not video_line:
        raise ValueError("Plik nie zawiera rozpoznawalnego strumienia wideo.")

    m_size = re.search(r"(?:,\s|\s)(\d{2,5})x(\d{2,5})(?:[\s,\[])", video_line)
    if not m_size:
        raise ValueError(f"Nie udało się odczytać rozdzielczości ze strumienia: {video_line}")
    width, height = int(m_size.group(1)), int(m_size.group(2))

    m_rot = re.search(r"rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees", info, re.IGNORECASE)
    if m_rot and abs(float(m_rot.group(1))) in (90.0, 270.0):
        width, height = height, width

    fps = _parse_fps(video_line)
    m_codec = re.search(r"Video:\s*([a-zA-Z0-9_]+)", video_line)
    codec = m_codec.group(1) if m_codec else ""

    return VideoInfo(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        has_audio=has_audio,
        raw_codec=codec,
    )


def extract_frame_bgr(video_path: str, timestamp_sec: float = 0.0) -> np.ndarray:
    """Wyciąga pojedynczą klatkę filmu jako obraz BGR uint8."""
    ffmpeg = get_ffmpeg_exe()
    ts = max(0.0, float(timestamp_sec))
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{ts:.3f}",
        "-i",
        video_path,
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    if proc.returncode != 0 or not proc.stdout:
        if ts > 0:
            return extract_frame_bgr(video_path, 0.0)
        raise RuntimeError(
            f"Nie udało się odczytać klatki z filmu: {proc.stderr.decode('utf-8', errors='replace')}"
        )
    buf = np.frombuffer(proc.stdout, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Dekodowanie klatki PNG nie powiodło się.")
    return img


def get_device_summary() -> str:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return f"GPU: {name} ({vram_gb:.1f} GB VRAM) – CUDA {torch.version.cuda}"
    return "CPU (brak dostępnego GPU CUDA – przetwarzanie będzie wolniejsze)"


def _get_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


def _even_dim(n: int) -> int:
    return n if n % 2 == 0 else n - 1


def _round_mult(n: int, mult: int) -> int:
    return max(mult, int(round(n / mult)) * mult)


def _lab_to_bgr_uint8(l_ch: np.ndarray, ab_ch: np.ndarray) -> np.ndarray:
    lab = np.concatenate([l_ch, ab_ch], axis=-1).astype(np.float32)
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return np.clip(bgr * 255.0, 0, 255).round().astype(np.uint8)


def _detect_scene_cut(curr_l_u8: np.ndarray, prev_l_u8: np.ndarray, threshold: float = 28.0) -> bool:
    small_curr = cv2.resize(curr_l_u8, (160, 90), interpolation=cv2.INTER_AREA)
    small_prev = cv2.resize(prev_l_u8, (160, 90), interpolation=cv2.INTER_AREA)
    mad = float(np.mean(np.abs(small_curr.astype(np.float32) - small_prev.astype(np.float32))))
    if mad > threshold:
        return True
    hist_c = cv2.calcHist([small_curr], [0], None, [32], [0, 256])
    hist_p = cv2.calcHist([small_prev], [0], None, [32], [0, 256])
    corr = float(cv2.compareHist(hist_c, hist_p, cv2.HISTCMP_CORREL))
    return corr < 0.72


def _compute_proc_size(w: int, h: int, max_side: int, align: int) -> tuple[int, int]:
    """Oblicza wymiary robocze dla sieci propagation (z zachowaniem proporcji i wyrównaniem do patch_size)."""
    if max_side and max_side > 0 and max(w, h) > max_side:
        scale = float(max_side) / float(max(w, h))
        pw = _round_mult(int(round(w * scale)), align)
        ph = _round_mult(int(round(h * scale)), align)
    else:
        pw = _round_mult(w, align)
        ph = _round_mult(h, align)
    return pw, ph


def _install_corr_sampler_shim() -> None:
    """Czysty zamiennik PyTorch dla opcjonalnego spatial_correlation_sampler (bez kompilacji CUDA C++)."""
    if "spatial_correlation_sampler" in sys.modules:
        return
    try:
        import spatial_correlation_sampler  # noqa: F401
        return
    except ImportError:
        pass

    import types

    class SpatialCorrelationSampler(torch.nn.Module):
        def __init__(self, kernel_size=1, patch_size=1, stride=1, padding=0, dilation=1, dilation_patch=1):
            super().__init__()
            self.kernel_size = kernel_size
            self.patch_size = patch_size
            self.stride = stride
            self.padding = padding
            self.dilation = dilation
            self.dilation_patch = dilation_patch

        def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
            b, c, h, w = input1.shape
            p = self.patch_size
            d = self.dilation_patch
            pad = ((p - 1) // 2) * d
            if self.padding:
                input1 = F.pad(input1, (self.padding, self.padding, self.padding, self.padding))
            padded2 = F.pad(input2, (pad + self.padding, pad + self.padding, pad + self.padding, pad + self.padding))
            # unfold -> (b, c * p * p, h * w)
            unfolded = F.unfold(padded2, kernel_size=p, dilation=d, stride=self.stride)
            unfolded = unfolded.view(b, c, p, p, h, w)
            # (b, p, p, h, w)
            out = (input1.unsqueeze(2).unsqueeze(3) * unfolded).sum(dim=1)
            return out

    mod = types.ModuleType("spatial_correlation_sampler")
    mod.SpatialCorrelationSampler = SpatialCorrelationSampler
    sys.modules["spatial_correlation_sampler"] = mod


def _ensure_cmnet2_imports():
    """Dodaje engines/cmnet2 do sys.path i kieruje torch.hub na katalog projektu na dysku E:."""
    _install_corr_sampler_shim()
    if str(CMNET2_DIR) not in sys.path:
        sys.path.insert(0, str(CMNET2_DIR))
    CMNET2_MODELS.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(CMNET2_MODELS))
    os.environ["TORCH_HOME"] = str(CMNET2_MODELS)

    # Upewnij się, że Segmentor DINOv2 używa lokalnego repo/wag (bez pobierania do C:\Users\...)
    from colormnet.model import resnet as cm_resnet

    local_repo = CMNET2_MODELS / "facebookresearch_dinov2_main"
    local_weights = CMNET2_MODELS / "checkpoints" / "dinov2_vits14_pretrain.pth"
    if local_repo.is_dir() and local_weights.is_file() and not getattr(cm_resnet, "_patched_local", False):
        _orig_load = cm_resnet.load

        def _local_hub_load(repo_or_dir, model_name, *args, **kwargs):
            if repo_or_dir == "facebookresearch/dinov2" and model_name == "dinov2_vits14":
                m = torch.hub.load(str(local_repo), model_name, source="local", pretrained=False, verbose=False)
                sd = torch.load(str(local_weights), map_location="cpu", weights_only=False)
                m.load_state_dict(sd, strict=True)
                return m
            return _orig_load(repo_or_dir, model_name, *args, **kwargs)

        cm_resnet.load = _local_hub_load
        cm_resnet._patched_local = True

    from colormnet.colormnet_render import ColorMNetRender
    from colormnet.inference.inference_core import InferenceCore

    return ColorMNetRender, InferenceCore


class TemporalColorStabilizer:
    """Wygładza migotanie kolorów między klatkami w przestrzeni LAB (kanały a, b)."""

    def __init__(self, mode: str = "flow", strength: float = 0.5, scene_threshold: float = 28.0):
        self.mode = mode
        self.strength = float(np.clip(strength, 0.0, 0.9))
        self.scene_threshold = float(scene_threshold)
        self.prev_l_u8: Optional[np.ndarray] = None
        self.prev_ab: Optional[np.ndarray] = None
        self._dis = None
        if self.mode == "flow":
            self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def reset(self) -> None:
        self.prev_l_u8 = None
        self.prev_ab = None

    def _warp_ab_flow(self, prev_l_u8: np.ndarray, curr_l_u8: np.ndarray, prev_ab: np.ndarray) -> np.ndarray:
        h, w = curr_l_u8.shape
        scale = min(1.0, 480.0 / max(w, 1))
        if scale < 1.0:
            fw, fh = max(16, int(w * scale)), max(16, int(h * scale))
            p_small = cv2.resize(prev_l_u8, (fw, fh), interpolation=cv2.INTER_AREA)
            c_small = cv2.resize(curr_l_u8, (fw, fh), interpolation=cv2.INTER_AREA)
            flow_small = self._dis.calc(c_small, p_small, None)
            flow = cv2.resize(flow_small, (w, h), interpolation=cv2.INTER_LINEAR)
            flow[..., 0] *= w / float(fw)
            flow[..., 1] *= h / float(fh)
        else:
            flow = self._dis.calc(curr_l_u8, prev_l_u8, None)

        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = grid_x + flow[..., 0]
        map_y = grid_y + flow[..., 1]
        return cv2.remap(
            prev_ab,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def smooth(self, curr_l_0_100: np.ndarray, curr_ab: np.ndarray) -> np.ndarray:
        if self.mode == "off" or self.strength <= 0.0:
            return curr_ab

        curr_l_u8 = np.clip(curr_l_0_100[..., 0] * 2.55, 0, 255).astype(np.uint8)
        if self.prev_ab is None or self.prev_l_u8 is None or self.prev_ab.shape != curr_ab.shape:
            self.prev_l_u8 = curr_l_u8
            self.prev_ab = curr_ab.copy()
            return curr_ab

        if _detect_scene_cut(curr_l_u8, self.prev_l_u8, self.scene_threshold):
            self.prev_l_u8 = curr_l_u8
            self.prev_ab = curr_ab.copy()
            return curr_ab

        if self.mode == "flow":
            prev_aligned = self._warp_ab_flow(self.prev_l_u8, curr_l_u8, self.prev_ab)
        else:
            prev_aligned = self.prev_ab

        diff_l = np.abs(curr_l_u8.astype(np.float32) - self.prev_l_u8.astype(np.float32)) / 255.0
        local_weight = self.strength * np.clip(1.0 - diff_l * 3.0, 0.0, 1.0)[..., None]

        smoothed = curr_ab * (1.0 - local_weight) + prev_aligned * local_weight
        self.prev_l_u8 = curr_l_u8
        self.prev_ab = smoothed
        return smoothed


class VideoColorizerEngine:
    """Zarządza wszystkimi 4 silnikami z bezpiecznym czyszczeniem pamięci VRAM przy zmianie."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._ddcolor: Optional[DDColorHF] = None
        self._ddcolor_id: Optional[str] = None
        self._deoldify: Optional[DeOldifyVideoPipeline] = None
        self._cmnet_renderer = None
        self._cmnet_backbone: Optional[str] = None
        self._cmnet_prox: Optional[bool] = None

    def _free_cmnet(self) -> None:
        if self._cmnet_renderer is not None:
            try:
                from colormnet.colormnet_render import ColorMNetRender

                ColorMNetRender._instance = None
                ColorMNetRender._initialized = False
            except Exception:
                pass
            del self._cmnet_renderer
            self._cmnet_renderer = None
            self._cmnet_backbone = None
            self._cmnet_prox = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _free_deoldify(self) -> None:
        if self._deoldify is not None:
            del self._deoldify
            self._deoldify = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _free_ddcolor(self) -> None:
        if self._ddcolor is not None:
            del self._ddcolor
            self._ddcolor = None
            self._ddcolor_id = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def load_ddcolor(self, model_id: str, keep_other_engines: bool = False) -> DDColorHF:
        with self._lock:
            if not keep_other_engines:
                self._free_cmnet()
                self._free_deoldify()
            if self._ddcolor is not None and self._ddcolor_id == model_id:
                self._ddcolor.to(self.device)
                return self._ddcolor
            self._free_ddcolor()
            model = DDColorHF.from_pretrained(model_id).to(self.device).eval()
            self._ddcolor = model
            self._ddcolor_id = model_id
            return model

    def load_deoldify(self, progress_cb: Optional[Callable[[float, str], None]] = None) -> DeOldifyVideoPipeline:
        with self._lock:
            self._free_cmnet()
            self._free_ddcolor()
            if self._deoldify is not None:
                return self._deoldify
            ensure_engine_weights("deoldify", progress_cb=progress_cb)
            if progress_cb:
                progress_cb(0.0, "Ładuję model DeOldify Video...")
            self._deoldify = DeOldifyVideoPipeline(get_deoldify_weights_path(), device=self.device)
            return self._deoldify

    def _load_cmnet(
        self,
        engine_key: str,
        vid_length: int,
        enable_proximity_bias: bool = False,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("Silniki ColorMNet i CMNET2 wymagają karty graficznej NVIDIA CUDA.")
        backbone = "dinov2" if engine_key == "colormnet" else "dinov3"
        prox = bool(enable_proximity_bias) if backbone == "dinov3" else False

        with self._lock:
            self._free_deoldify()
            ensure_engine_weights(engine_key, progress_cb=progress_cb)
            ColorMNetRender, InferenceCore = _ensure_cmnet2_imports()

            # Zawsze resetujemy stan pamięci (singleton) przed nowym filmem
            self._free_cmnet()

            if progress_cb:
                progress_cb(0.0, f"Ładuję {engine_key.upper()} ({backbone})...")

            renderer = ColorMNetRender(
                image_size=-1,  # Zawsze -1 (unikamy bugu z brakiem RGB2Lab); sami skalujemy!
                vid_length=max(2, int(vid_length)),
                enable_resize=False,
                encode_mode=0,
                propagate=True,
                max_memory_frames=min(1000, max(10, int(vid_length))),
                reset_on_ref_update=False,
                project_dir=str(CMNET2_DIR),
                backbone=backbone,
                enable_proximity_bias=prox,
            )
            self._cmnet_renderer = renderer
            self._cmnet_backbone = backbone
            self._cmnet_prox = prox
            return renderer, InferenceCore

    def predict_ab_ddcolor(
        self,
        img_bgr: np.ndarray,
        model: DDColorHF,
        input_size: int = 512,
        saturation: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        height, width = img_bgr.shape[:2]
        img = img_bgr.astype(np.float32) / 255.0
        orig_l = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)[:, :, :1]

        img_resized = cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_AREA)
        img_l = cv2.cvtColor(img_resized, cv2.COLOR_BGR2Lab)[:, :, :1]
        img_gray_lab = np.concatenate((img_l, np.zeros_like(img_l), np.zeros_like(img_l)), axis=-1)
        img_gray_rgb = cv2.cvtColor(img_gray_lab, cv2.COLOR_LAB2RGB)

        tensor_gray_rgb = (
            torch.from_numpy(img_gray_rgb.transpose((2, 0, 1)))
            .float()
            .unsqueeze(0)
            .to(self.device, non_blocking=True)
        )

        with torch.inference_mode():
            output_ab = model(tensor_gray_rgb)
            output_ab_resized = (
                F.interpolate(output_ab, size=(height, width), mode="bilinear", align_corners=False)[0]
                .cpu()
                .float()
                .numpy()
                .transpose(1, 2, 0)
            )

        if saturation != 1.0:
            output_ab_resized = output_ab_resized * float(saturation)
        output_ab_resized = np.clip(output_ab_resized, -110.0, 110.0)
        return orig_l, output_ab_resized

    def colorize_frame(
        self,
        img_bgr: np.ndarray,
        *,
        engine_key: str = "ddcolor",
        model_id: str = "piddnad/ddcolor_modelscope",
        input_size: int = 512,
        deoldify_render_factor: int = 21,
        saturation: float = 1.0,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> np.ndarray:
        """Podgląd pojedynczej klatki (dla ColorMNet/CMNET2 pokazuje klatkę kluczową z DDColor)."""
        if engine_key == "deoldify":
            pipe = self.load_deoldify(progress_cb=progress_cb)
            orig_l, pred_ab = pipe.predict_ab(
                img_bgr,
                render_factor=int(deoldify_render_factor),
                saturation=float(saturation),
            )
            return _lab_to_bgr_uint8(orig_l, pred_ab)

        model = self.load_ddcolor(model_id)
        orig_l, pred_ab = self.predict_ab_ddcolor(
            img_bgr,
            model,
            input_size=int(input_size),
            saturation=float(saturation),
        )
        return _lab_to_bgr_uint8(orig_l, pred_ab)

    def _colorize_keyframe_ddcolor_lowvram(
        self,
        frame_bgr: np.ndarray,
        model_id: str,
        input_size: int,
        saturation: float,
        offload_after: bool,
    ) -> np.ndarray:
        model = self.load_ddcolor(model_id, keep_other_engines=True)
        orig_l, ab = self.predict_ab_ddcolor(
            frame_bgr,
            model,
            input_size=input_size,
            saturation=saturation,
        )
        out_bgr = _lab_to_bgr_uint8(orig_l, ab)
        if offload_after and torch.cuda.is_available():
            model.cpu()
            torch.cuda.empty_cache()
        return out_bgr

    def colorize_video(
        self,
        input_path: str,
        output_path: str,
        *,
        engine_key: str = "colormnet",
        model_id: str = "piddnad/ddcolor_modelscope",
        input_size: int = 512,
        deoldify_render_factor: int = 21,
        cmnet_max_side: int = 540,
        cmnet_proximity_bias: bool = False,
        ref_image_rgb: Optional[np.ndarray] = None,
        scene_cut_threshold: float = 28.0,
        saturation: float = 1.0,
        temporal_mode: str = "flow",
        temporal_strength: float = 0.55,
        side_by_side: bool = False,
        start_sec: float = 0.0,
        duration_sec: float = 0.0,
        crf: int = 18,
        preset: str = "medium",
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> str:
        info = probe_video(input_path)
        w = _even_dim(info.width)
        h = _even_dim(info.height)
        if w <= 0 or h <= 0:
            raise ValueError(f"Nieprawidłowe wymiary wideo: {info.width}x{info.height}")

        start = max(0.0, float(start_sec))
        eff_duration = max(0.0, info.duration - start) if info.duration > 0 else 0.0
        if duration_sec and duration_sec > 0:
            eff_duration = min(eff_duration, float(duration_sec)) if eff_duration > 0 else float(duration_sec)
        est_frames = max(1, int(round(eff_duration * info.fps))) if eff_duration > 0 else info.estimated_frames

        # Przygotowanie wybranego silnika
        is_memory_engine = engine_key in ("colormnet", "cmnet2")
        ddcolor_model = None
        deoldify_pipe = None
        cmnet_renderer = None
        cmnet_inf_cls = None
        low_vram_offload = _get_vram_gb() < 12.0
        align = 14 if engine_key == "colormnet" else 16
        proc_w, proc_h = _compute_proc_size(w, h, int(cmnet_max_side), align) if is_memory_engine else (w, h)

        if is_memory_engine:
            cmnet_renderer, cmnet_inf_cls = self._load_cmnet(
                engine_key,
                vid_length=max(2, est_frames),
                enable_proximity_bias=cmnet_proximity_bias,
                progress_cb=progress_cb,
            )
        elif engine_key == "deoldify":
            deoldify_pipe = self.load_deoldify(progress_cb=progress_cb)
        else:
            if progress_cb:
                progress_cb(0.0, "Ładuję model DDColor...")
            ddcolor_model = self.load_ddcolor(model_id)

        ffmpeg = get_ffmpeg_exe()
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

        dec_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
        if start > 0:
            dec_cmd += ["-ss", f"{start:.3f}"]
        dec_cmd += ["-i", input_path]
        if duration_sec and duration_sec > 0:
            dec_cmd += ["-t", f"{float(duration_sec):.3f}"]
        if w != info.width or h != info.height:
            dec_cmd += ["-vf", f"crop={w}:{h}:0:0"]
        dec_cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

        out_w = w * 2 if side_by_side else w
        out_path_obj = Path(output_path)
        out_path_obj.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = str(out_path_obj.with_suffix(".part.mp4"))

        enc_cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{h}",
            "-r",
            f"{info.fps:.6f}",
            "-i",
            "-",
        ]
        if info.has_audio:
            if start > 0:
                enc_cmd += ["-ss", f"{start:.3f}"]
            enc_cmd += ["-i", input_path]
            if duration_sec and duration_sec > 0:
                enc_cmd += ["-t", f"{float(duration_sec):.3f}"]
            enc_cmd += ["-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k", "-shortest"]
        else:
            enc_cmd += ["-map", "0:v:0"]

        enc_cmd += [
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            tmp_out,
        ]

        frame_size = w * h * 3
        stabilizer = (
            TemporalColorStabilizer(mode=temporal_mode, strength=temporal_strength, scene_threshold=scene_cut_threshold)
            if not is_memory_engine
            else None
        )

        # Przygotuj opcjonalną referencję użytkownika dla ColorMNet / CMNET2
        user_ref_pil: Optional[Image.Image] = None
        if is_memory_engine and ref_image_rgb is not None:
            ref_resized = cv2.resize(ref_image_rgb, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            user_ref_pil = Image.fromarray(ref_resized)
            cmnet_renderer.preload_reference(user_ref_pil, frame_idx=0)

        dec = subprocess.Popen(
            dec_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )
        enc = subprocess.Popen(
            enc_cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )

        frames_done = 0
        scene_cuts = 0
        prev_l_u8: Optional[np.ndarray] = None
        t0 = time.monotonic()
        cancelled = False

        try:
            assert dec.stdout is not None and enc.stdin is not None
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                raw = dec.stdout.read(frame_size)
                if len(raw) < frame_size:
                    break

                frame_bgr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))

                if is_memory_engine:
                    curr_gray_u8 = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                    is_cut = (
                        frames_done > 0
                        and prev_l_u8 is not None
                        and _detect_scene_cut(curr_gray_u8, prev_l_u8, scene_cut_threshold)
                    )
                    if is_cut:
                        scene_cuts += 1

                    # Skalujemy klatkę do (proc_w, proc_h) dla pamięci ColorMNet/CMNET2
                    small_bgr = (
                        cv2.resize(frame_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
                        if (proc_w != w or proc_h != h)
                        else frame_bgr
                    )
                    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
                    small_pil = Image.fromarray(small_rgb)

                    if user_ref_pil is not None:
                        # Użytkownik podał własną referencję — propagujemy ją po całym fragmencie
                        if frames_done == 0:
                            cmnet_renderer.set_ref_frame(user_ref_pil, frame_propagate=False)
                        else:
                            cmnet_renderer.set_ref_frame(None, frame_propagate=False)
                    elif frames_done == 0 or is_cut:
                        if progress_cb:
                            label = "Pierwsza klatka kluczowa" if frames_done == 0 else f"Nowa scena #{scene_cuts + 1} – klatka kluczowa"
                            progress_cb(min(0.98, frames_done / float(max(1, est_frames))), f"{label} (DDColor)...")
                        if is_cut:
                            # Reset pamięci na cięciu sceny, żeby kolory z poprzedniego ujęcia nie wyciekały
                            cmnet_renderer.frame_count = 0
                            cmnet_renderer.first_mask_loaded = False
                            del cmnet_renderer.processor
                            gc.collect()
                            torch.cuda.empty_cache()
                            cmnet_renderer.processor = cmnet_inf_cls(
                                cmnet_renderer.network, config=cmnet_renderer.config
                            )
                        key_bgr = self._colorize_keyframe_ddcolor_lowvram(
                            small_bgr,
                            model_id=model_id,
                            input_size=int(input_size),
                            saturation=float(saturation),
                            offload_after=low_vram_offload,
                        )
                        key_pil = Image.fromarray(cv2.cvtColor(key_bgr, cv2.COLOR_BGR2RGB))
                        cmnet_renderer.set_ref_frame(key_pil, frame_propagate=True)
                    else:
                        cmnet_renderer.set_ref_frame(None, frame_propagate=False)

                    col_pil = cmnet_renderer.colorize_frame(ti=frames_done, frame_i=small_pil, lab_mode="gpu")
                    col_small_bgr = cv2.cvtColor(np.array(col_pil), cv2.COLOR_RGB2BGR)

                    # Łączymy ostrą oryginalną jasność L (pełna rozdzielczość!) z chrominancją (a, b) z ColorMNet/CMNET2
                    orig_l = cv2.cvtColor(frame_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[:, :, :1]
                    col_full_bgr = (
                        cv2.resize(col_small_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
                        if (proc_w != w or proc_h != h)
                        else col_small_bgr
                    )
                    col_ab = cv2.cvtColor(col_full_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[:, :, 1:]
                    if saturation != 1.0 and user_ref_pil is not None:
                        col_ab = col_ab * float(saturation)
                    col_ab = np.clip(col_ab, -110.0, 110.0)
                    out_bgr = _lab_to_bgr_uint8(orig_l, col_ab)
                    prev_l_u8 = curr_gray_u8

                elif engine_key == "deoldify":
                    assert deoldify_pipe is not None and stabilizer is not None
                    orig_l, pred_ab = deoldify_pipe.predict_ab(
                        frame_bgr,
                        render_factor=int(deoldify_render_factor),
                        saturation=float(saturation),
                    )
                    stable_ab = stabilizer.smooth(orig_l, pred_ab)
                    out_bgr = _lab_to_bgr_uint8(orig_l, stable_ab)
                else:
                    assert ddcolor_model is not None and stabilizer is not None
                    orig_l, pred_ab = self.predict_ab_ddcolor(
                        frame_bgr,
                        ddcolor_model,
                        input_size=int(input_size),
                        saturation=float(saturation),
                    )
                    stable_ab = stabilizer.smooth(orig_l, pred_ab)
                    out_bgr = _lab_to_bgr_uint8(orig_l, stable_ab)

                out_frame = np.hstack([frame_bgr, out_bgr]) if side_by_side else out_bgr
                enc.stdin.write(out_frame.tobytes())
                frames_done += 1

                if progress_cb and (frames_done == 1 or frames_done % 2 == 0):
                    elapsed = max(1e-6, time.monotonic() - t0)
                    fps_proc = frames_done / elapsed
                    if est_frames > 0:
                        frac = min(0.99, frames_done / float(est_frames))
                        rem = max(0, est_frames - frames_done)
                        eta_s = rem / max(fps_proc, 1e-3)
                        extra = f", cięcia: {scene_cuts}" if is_memory_engine else ""
                        msg = (
                            f"Klatka {frames_done}/{est_frames} "
                            f"({fps_proc:.2f} kl./s{extra}, pozostało ok. {_fmt_time(eta_s)})"
                        )
                    else:
                        frac = 0.5
                        msg = f"Klatka {frames_done} ({fps_proc:.2f} kl./s)"
                    progress_cb(frac, msg)

        except Exception:
            dec.kill()
            enc.kill()
            dec.wait()
            enc.wait()
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            raise
        finally:
            if dec.stdout:
                dec.stdout.close()
            if enc.stdin:
                enc.stdin.close()

        if cancelled:
            dec.kill()
            enc.kill()
            dec.wait()
            enc.wait()
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            raise InterruptedError("Koloryzacja została anulowana przez użytkownika.")

        dec_err = dec.stderr.read().decode("utf-8", errors="replace") if dec.stderr else ""
        enc_err = enc.stderr.read().decode("utf-8", errors="replace") if enc.stderr else ""
        dec_rc = dec.wait()
        enc_rc = enc.wait()

        if frames_done == 0:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
            raise RuntimeError(f"Nie przetworzono żadnej klatki. Błąd dekodera: {dec_err}")

        if enc_rc != 0:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
            raise RuntimeError(f"Błąd zapisu FFmpeg (kod {enc_rc}): {enc_err}")

        if dec_rc != 0 and dec_err.strip():
            raise RuntimeError(f"Błąd odczytu FFmpeg (kod {dec_rc}): {dec_err}")

        if os.path.exists(output_path):
            os.remove(output_path)
        os.replace(tmp_out, output_path)

        # Zwolnij bank pamięci po zakończonym klipie (bezpieczne dla kart 8 GB VRAM)
        if is_memory_engine:
            self._free_cmnet()

        total_t = time.monotonic() - t0
        if progress_cb:
            progress_cb(1.0, f"Gotowe! {frames_done} klatek w {_fmt_time(total_t)}.")
        return output_path


def _fmt_time(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"
