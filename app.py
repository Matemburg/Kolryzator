"""Lokalny interfejs webowy (Gradio) do koloryzacji starych filmów AI.

Obsługiwane silniki:
- ColorMNet + DDColor (DINOv2 – stabilne kolory, brak migotania)
- CMNET2 + DDColor    (DINOv3 ViT-B/16 – najwyższa jakość, zalecane ≥12 GB VRAM)
- DeOldify Video      (klasyczny model wideo, czysty PyTorch)
- DDColor             (najszybszy, klatka po klatce + anti-flicker)
"""

from __future__ import annotations

import faulthandler
import logging
import os
import re
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import gradio as gr
import numpy as np

from colorizer import (
    DEFAULT_ENGINE_LABEL,
    DEFAULT_MODEL_LABEL,
    ENGINE_CHOICES,
    MODEL_OPTIONS,
    TMP_DIR,
    VideoColorizerEngine,
    extract_frame_bgr,
    get_device_summary,
    probe_video,
)
from model_downloads import ensure_engine_weights, get_engines_status_markdown

LOGS_DIR = Path(__file__).resolve().parent / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOGS_DIR / "app.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8")],
)
_log = logging.getLogger("koloryzator")
try:
    _fault_fp = open(LOGS_DIR / "crash.log", "a", encoding="utf-8")
    faulthandler.enable(_fault_fp)
except Exception:
    pass


def _safe_filename_stem(name: str, max_len: int = 40) -> str:
    """Tworzy krótką, bezpieczną dla Windowsa i URL nazwę pliku (bez nawiasów i długiej cyrylicy)."""
    norm = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    norm = re.sub(r"[^A-Za-z0-9_-]+", "_", norm).strip("_")
    if not norm:
        norm = "film"
    return norm[:max_len].strip("_") or "film"

GRADIO_TEMP = TMP_DIR / "gradio"
GRADIO_TEMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("GRADIO_TEMP_DIR", str(GRADIO_TEMP))

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

ENGINE = VideoColorizerEngine()
_CANCEL_EVENT = threading.Event()
_JOB_LOCK = threading.Lock()

TEMPORAL_CHOICES = {
    "Optical Flow + EMA (zalecany – najpłynniejsze kolory)": "flow",
    "EMA (szybszy – do statycznych ujęć)": "ema",
    "Wyłączona (każda klatka osobno)": "off",
}

CMNET_RES_CHOICES = {
    "480 px (najmniej VRAM – super pod 8 GB)": 480,
    "540 px (zalecany balans pod 8–12 GB)": 540,
    "720 px (mocniejsze karty 12–16 GB+)": 720,
    "1080 px (stacje 16–24 GB+)": 1080,
    "Oryginalna (maksimum detalu, dużo VRAM)": 0,
}


def _fmt_mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    m, s = divmod(sec, 60.0)
    h, m = divmod(int(m), 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:04.1f}"
    return f"{m:02d}:{s:04.1f}"


def _format_range_summary(
    mode: str, start_sec: float, end_sec: float, fps: float, total_dur: float
) -> str:
    if mode == "Cały film":
        dur_txt = f"{total_dur:.1f} s" if total_dur > 0 else "całość"
        est = f"ok. {int(round(total_dur * fps))} klatek" if total_dur > 0 and fps > 0 else "nieznana liczba klatek"
        return f"**Zakres:** cały film (`{dur_txt}`, {est})"
    s = max(0.0, float(start_sec or 0.0))
    e = max(s, float(end_sec or 0.0))
    if total_dur > 0:
        s = min(s, total_dur)
        e = min(e, total_dur)
    dur = max(0.0, e - s)
    if dur <= 0:
        return "⚠️ Ustaw czas **Do** większy niż **Od**, aby wybrać fragment."
    est = f"ok. {max(1, int(round(dur * fps)))} klatek" if fps > 0 else ""
    extra = f", {est}" if est else ""
    return f"**Zakres:** `{_fmt_mmss(s)}` → `{_fmt_mmss(e)}` (długość: **{dur:.1f} s**{extra})"


def _on_engine_change(engine_label: str):
    key = ENGINE_CHOICES[engine_label]
    is_mem = key in ("colormnet", "cmnet2")
    is_cmnet2 = key == "cmnet2"
    is_deoldify = key == "deoldify"
    show_ddcolor = key in ("ddcolor", "colormnet", "cmnet2")
    show_temporal = key in ("ddcolor", "deoldify")
    return (
        gr.update(visible=show_ddcolor),     # ddcolor_group
        gr.update(visible=is_mem),           # memory_group
        gr.update(visible=is_cmnet2),        # proximity_cb
        gr.update(visible=is_deoldify),      # deoldify_group
        gr.update(visible=show_temporal),    # temporal_group
    )


def _download_selected_weights(engine_label: str, progress=gr.Progress(track_tqdm=False)):
    key = ENGINE_CHOICES[engine_label]
    if key == "ddcolor":
        return get_engines_status_markdown(), "ℹ️ DDColor pobiera wagi automatycznie przy pierwszym użyciu (ModelScope jest już pobrany)."

    last_t = [0.0]

    def cb(frac: float, msg: str) -> None:
        now = time.monotonic()
        if frac >= 1.0 or frac == 0.0 or (now - last_t[0]) >= 0.25:
            progress(frac, desc=msg)
            last_t[0] = now

    try:
        ensure_engine_weights(key, progress_cb=cb)
        return get_engines_status_markdown(), f"✅ Wagi silnika `{key}` są gotowe!"
    except Exception as e:
        raise gr.Error(f"Błąd pobierania wag: {e}")


def _on_video_upload(video_path: Optional[str]):
    if not video_path:
        return (
            "Wgraj plik wideo, aby zobaczyć parametry filmu.",
            {"duration": 0.0, "fps": 0.0},
            gr.update(maximum=60, value=0),
            gr.update(maximum=60, value=0),
            gr.update(maximum=60, value=5),
            "Wybrany fragment (szybki test)",
            "**Zakres:** wgraj plik wideo",
        )
    try:
        info = probe_video(video_path)
        audio_txt = "tak" if info.has_audio else "brak"
        dur_txt = f"{info.duration:.1f} s" if info.duration > 0 else "nieznany"
        summary = (
            f"**Parametry filmu:** {info.width}×{info.height} px • "
            f"{info.fps:.2f} kl./s • długość: {dur_txt} • "
            f"ok. {info.estimated_frames} klatek • dźwięk: {audio_txt} • kodek: `{info.raw_codec}`"
        )
        max_ts = max(1.0, round(info.duration, 1)) if info.duration > 0 else 60.0
        default_ts = round(min(2.0, max_ts * 0.15), 1)
        default_end = round(min(5.0, max_ts), 1)
        meta_state = {"duration": float(info.duration), "fps": float(info.fps)}
        range_txt = _format_range_summary(
            "Wybrany fragment (szybki test)", 0.0, default_end, info.fps, info.duration
        )
        return (
            summary,
            meta_state,
            gr.update(maximum=max_ts, value=default_ts),
            gr.update(maximum=max_ts, value=0.0),
            gr.update(maximum=max_ts, value=default_end),
            "Wybrany fragment (szybki test)",
            range_txt,
        )
    except Exception as e:
        return (
            f"⚠️ Nie udało się odczytać metadanych filmu: {e}",
            {"duration": 0.0, "fps": 0.0},
            gr.update(maximum=60, value=0),
            gr.update(maximum=60, value=0),
            gr.update(maximum=60, value=5),
            "Wybrany fragment (szybki test)",
            "",
        )


def _update_range_ui(mode: str, start_sec: float, end_sec: float, meta_state: dict):
    total_dur = float((meta_state or {}).get("duration", 0.0))
    fps = float((meta_state or {}).get("fps", 0.0))
    is_clip = mode != "Cały film"
    range_txt = _format_range_summary(mode, start_sec, end_sec, fps, total_dur)
    btn_txt = "🎨 Koloryzuj fragment" if is_clip else "🎨 Koloryzuj cały film"
    return gr.update(visible=is_clip), range_txt, gr.update(value=btn_txt)


def _apply_preset(preset_sec: float, start_sec: float, meta_state: dict):
    total_dur = float((meta_state or {}).get("duration", 0.0))
    fps = float((meta_state or {}).get("fps", 0.0))
    if preset_sec <= 0:
        end_val = round(total_dur, 1) if total_dur > 0 else 60.0
        txt = _format_range_summary("Cały film", 0.0, end_val, fps, total_dur)
        return "Cały film", 0.0, end_val, gr.update(visible=False), txt, gr.update(value="🎨 Koloryzuj cały film")
    s = max(0.0, float(start_sec or 0.0))
    if total_dur > 0 and s >= total_dur:
        s = 0.0
    e = s + preset_sec
    if total_dur > 0:
        e = min(e, total_dur)
    s, e = round(s, 1), round(e, 1)
    txt = _format_range_summary("Wybrany fragment (szybki test)", s, e, fps, total_dur)
    return "Wybrany fragment (szybki test)", s, e, gr.update(visible=True), txt, gr.update(value="🎨 Koloryzuj fragment")


def _set_start_from_preview(preview_ts: float, end_sec: float, meta_state: dict):
    total_dur = float((meta_state or {}).get("duration", 0.0))
    fps = float((meta_state or {}).get("fps", 0.0))
    s = max(0.0, float(preview_ts or 0.0))
    if total_dur > 0:
        s = min(s, max(0.0, total_dur - 0.5))
    e = s + 5.0 if end_sec <= s else float(end_sec)
    if total_dur > 0:
        e = min(e, total_dur)
    s, e = round(s, 1), round(e, 1)
    txt = _format_range_summary("Wybrany fragment (szybki test)", s, e, fps, total_dur)
    return "Wybrany fragment (szybki test)", s, e, gr.update(visible=True), txt, gr.update(value="🎨 Koloryzuj fragment")


def _preview_frame(
    video_path: Optional[str],
    timestamp_sec: float,
    engine_label: str,
    model_label: str,
    input_size: int,
    deoldify_rf: int,
    saturation: float,
    progress=gr.Progress(track_tqdm=False),
):
    if not video_path:
        raise gr.Error("Najpierw wgraj plik wideo.")
    engine_key = ENGINE_CHOICES[engine_label]
    model_id = MODEL_OPTIONS[model_label]
    progress(0.15, desc="Wyciągam wybraną klatkę z filmu...")
    orig_bgr = extract_frame_bgr(video_path, timestamp_sec=float(timestamp_sec))

    last_t = [0.0]

    def cb(frac: float, msg: str) -> None:
        now = time.monotonic()
        if frac >= 1.0 or frac == 0.0 or (now - last_t[0]) >= 0.25:
            progress(0.2 + 0.75 * frac, desc=msg)
            last_t[0] = now

    progress(0.35, desc="Koloruję klatkę podglądu...")
    out_bgr = ENGINE.colorize_frame(
        orig_bgr,
        engine_key="deoldify" if engine_key == "deoldify" else "ddcolor",
        model_id=model_id,
        input_size=int(input_size),
        deoldify_render_factor=int(deoldify_rf),
        saturation=float(saturation),
        progress_cb=cb,
    )
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    progress(1.0, desc="Gotowe!")

    if engine_key == "deoldify":
        info_txt = f"Podgląd klatki z **{timestamp_sec:.1f} s** (`DeOldify Video`, render_factor=`{deoldify_rf}`)"
    elif engine_key in ("colormnet", "cmnet2"):
        info_txt = (
            f"Podgląd klatki kluczowej z **{timestamp_sec:.1f} s** "
            f"(generowana przez `{model_id}`; później `{engine_key.upper()}` przeniesie te kolory na kolejne klatki sceny)"
        )
    else:
        info_txt = f"Podgląd klatki z **{timestamp_sec:.1f} s** (`{model_id}`, rozdz. `{input_size}`)"
    return (orig_rgb, out_rgb), info_txt


def _run_video_colorization(
    video_path: Optional[str],
    engine_label: str,
    model_label: str,
    input_size: int,
    cmnet_res_label: str,
    scene_cut_thr: float,
    proximity_bias: bool,
    ref_image_rgb: Optional[np.ndarray],
    deoldify_rf: int,
    saturation: float,
    temporal_label: str,
    temporal_strength: float,
    side_by_side: bool,
    range_mode: str,
    start_sec: float,
    end_sec: float,
    crf: int,
    progress=gr.Progress(track_tqdm=False),
):
    if not video_path:
        raise gr.Error("Najpierw wgraj plik wideo.")

    is_clip = range_mode != "Cały film"
    eff_start = 0.0
    eff_duration = 0.0
    if is_clip:
        eff_start = max(0.0, float(start_sec or 0.0))
        eff_end = float(end_sec or 0.0)
        if eff_end <= eff_start:
            raise gr.Error("Czas 'Do (sekundy)' musi być większy niż 'Od (sekundy)'.")
        eff_duration = eff_end - eff_start

    if not _JOB_LOCK.acquire(blocking=False):
        raise gr.Error("Trwa już inna koloryzacja. Poczekaj na jej zakończenie lub kliknij Anuluj.")

    _CANCEL_EVENT.clear()
    try:
        engine_key = ENGINE_CHOICES[engine_label]
        model_id = MODEL_OPTIONS[model_label]
        temporal_mode = TEMPORAL_CHOICES[temporal_label]
        cmnet_max_side = CMNET_RES_CHOICES[cmnet_res_label]

        stem = _safe_filename_stem(Path(video_path).stem)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "_porownanie" if side_by_side else "_kolor"
        range_tag = f"_{int(eff_start)}s-{int(round(eff_start + eff_duration))}s" if is_clip else ""
        out_name = f"{stem}_{engine_key}{range_tag}{suffix}_{stamp}.mp4"
        out_path = str(OUTPUTS_DIR / out_name)
        _log.info("Start colorize: engine=%s, range=%s-%s, out=%s", engine_key, eff_start, eff_start + eff_duration, out_path)

        last_update = [0.0]

        def cb(frac: float, msg: str) -> None:
            now = time.monotonic()
            if frac >= 1.0 or frac == 0.0 or (now - last_update[0]) >= 0.25:
                progress(frac, desc=msg)
                last_update[0] = now

        result_path = ENGINE.colorize_video(
            video_path,
            out_path,
            engine_key=engine_key,
            model_id=model_id,
            input_size=int(input_size),
            deoldify_render_factor=int(deoldify_rf),
            cmnet_max_side=int(cmnet_max_side),
            cmnet_proximity_bias=bool(proximity_bias),
            ref_image_rgb=ref_image_rgb,
            scene_cut_threshold=float(scene_cut_thr),
            saturation=float(saturation),
            temporal_mode=temporal_mode,
            temporal_strength=float(temporal_strength),
            side_by_side=bool(side_by_side),
            start_sec=eff_start,
            duration_sec=eff_duration,
            crf=int(crf),
            cancel_event=_CANCEL_EVENT,
            progress_cb=cb,
        )
        _log.info("Finished colorize: %s", result_path)
        return result_path, result_path, f"✅ Zapisano: `{result_path}`", get_engines_status_markdown()
    except InterruptedError:
        _log.info("Cancelled by user")
        return None, None, "⏹️ Koloryzacja została anulowana.", get_engines_status_markdown()
    except Exception as e:
        _log.exception("Colorize failed: %s", e)
        raise gr.Error(f"Błąd koloryzacji: {e}")
    finally:
        _JOB_LOCK.release()


def _cancel_job():
    _CANCEL_EVENT.set()
    return "⏳ Wysyłam żądanie anulowania... (zatrzyma się po bieżącej klatce)"


def _preview_image(
    img_rgb: Optional[np.ndarray],
    engine_label: str,
    model_label: str,
    input_size: int,
    deoldify_rf: int,
    saturation: float,
    progress=gr.Progress(track_tqdm=False),
):
    if img_rgb is None:
        raise gr.Error("Najpierw wgraj zdjęcie.")
    key = ENGINE_CHOICES[engine_label]
    model_id = MODEL_OPTIONS[model_label]
    progress(0.3, desc="Koloruję zdjęcie...")
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    out_bgr = ENGINE.colorize_frame(
        bgr,
        engine_key="deoldify" if key == "deoldify" else "ddcolor",
        model_id=model_id,
        input_size=int(input_size),
        deoldify_render_factor=int(deoldify_rf),
        saturation=float(saturation),
    )
    out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    progress(1.0, desc="Gotowe!")
    return (img_rgb, out_rgb), out_rgb


def build_ui() -> gr.Blocks:
    device_txt = get_device_summary()

    with gr.Blocks(title="Koloryzator Filmów AI") as demo:
        gr.Markdown(
            f"""
            # 🎬 Koloryzator Filmów AI (DDColor • ColorMNet • CMNET2 • DeOldify)
            Lokalna koloryzacja czarno-białych filmów i zdjęć z zachowaniem dźwięku i ostrości oryginału.  
            **Sprzęt:** `{device_txt}` • **Folder wyników:** `{OUTPUTS_DIR}`
            """
        )

        with gr.Tabs():
            with gr.Tab("🎥 Koloryzacja filmu"):
                with gr.Row():
                    with gr.Column(scale=5):
                        video_in = gr.Video(label="Wgraj stary film (MP4, AVI, MOV, MKV…)", interactive=True)
                        video_meta = gr.Markdown("Wgraj plik wideo, aby zobaczyć parametry filmu.")

                        with gr.Group():
                            gr.Markdown("### Zakres do pokolorowania")
                            meta_state = gr.State({"duration": 0.0, "fps": 0.0})
                            range_mode = gr.Radio(
                                choices=["Wybrany fragment (szybki test)", "Cały film"],
                                value="Wybrany fragment (szybki test)",
                                label="Co chcesz pokolorować?",
                            )
                            with gr.Row():
                                preset_5_btn = gr.Button("5 s", size="sm")
                                preset_10_btn = gr.Button("10 s", size="sm")
                                preset_30_btn = gr.Button("30 s", size="sm")
                                preset_full_btn = gr.Button("Cały film", size="sm")
                            with gr.Group(visible=True) as clip_controls:
                                with gr.Row():
                                    start_sec = gr.Slider(
                                        minimum=0.0, maximum=60.0, value=0.0, step=0.1, label="Od (sekundy)"
                                    )
                                    end_sec = gr.Slider(
                                        minimum=0.0, maximum=60.0, value=5.0, step=0.1, label="Do (sekundy)"
                                    )
                            range_summary = gr.Markdown("**Zakres:** wgraj plik wideo")

                        with gr.Group():
                            engine_dd = gr.Dropdown(
                                choices=list(ENGINE_CHOICES.keys()),
                                value=DEFAULT_ENGINE_LABEL,
                                label="Silnik AI do koloryzacji",
                                info="ColorMNet i CMNET2 pamiętają kolory między klatkami — nie migoczą!",
                            )
                            with gr.Row():
                                dl_btn = gr.Button("⬇️ Pobierz wagi wybranego silnika", size="sm")
                            with gr.Accordion("Status pobranych silników (na dysku E:)", open=False):
                                engines_status_md = gr.Markdown(get_engines_status_markdown())
                                dl_status_md = gr.Markdown("")

                            with gr.Group(visible=True) as ddcolor_group:
                                model_dd = gr.Dropdown(
                                    choices=list(MODEL_OPTIONS.keys()),
                                    value=DEFAULT_MODEL_LABEL,
                                    label="Model DDColor (solo lub do klatek kluczowych)",
                                )
                                input_size = gr.Radio(
                                    choices=[256, 384, 512],
                                    value=512,
                                    label="Rozdzielczość analizy DDColor",
                                )

                            with gr.Group(visible=True) as memory_group:
                                cmnet_res_dd = gr.Dropdown(
                                    choices=list(CMNET_RES_CHOICES.keys()),
                                    value="540 px (zalecany balans pod 8–12 GB)",
                                    label="Rozdzielczość koloru w pamięci (ColorMNet / CMNET2)",
                                    info="Ostrość oryginału (kanał L) jest zawsze zachowana w pełnej rozdzielczości!",
                                )
                                scene_cut_thr = gr.Slider(
                                    minimum=10.0,
                                    maximum=60.0,
                                    value=28.0,
                                    step=1.0,
                                    label="Czułość wykrywania cięć scen",
                                    info="Mniej = częściej tworzy nową klatkę kluczową z DDColor.",
                                )
                                proximity_cb = gr.Checkbox(
                                    value=False,
                                    label="Proximity bias (tylko CMNET2 / DINOv3 – lepsze długie sceny)",
                                    visible=False,
                                )
                                ref_img_in = gr.Image(
                                    label="Opcjonalna własna klatka referencyjna w kolorze (zamiast auto DDColor)",
                                    type="numpy",
                                )

                            with gr.Group(visible=False) as deoldify_group:
                                deoldify_rf = gr.Slider(
                                    minimum=10,
                                    maximum=45,
                                    value=21,
                                    step=1,
                                    label="DeOldify render_factor (21 domyślnie, 30–35 wyższa jakość)",
                                )

                            saturation = gr.Slider(
                                minimum=0.6,
                                maximum=1.5,
                                value=1.0,
                                step=0.05,
                                label="Nasycenie kolorów",
                            )

                        with gr.Group(visible=False) as temporal_group:
                            gr.Markdown("### Stabilizacja kolorów (anti-flicker)")
                            temporal_dd = gr.Dropdown(
                                choices=list(TEMPORAL_CHOICES.keys()),
                                value="Optical Flow + EMA (zalecany – najpłynniejsze kolory)",
                                label="Tryb stabilizacji między klatkami",
                            )
                            temporal_strength = gr.Slider(
                                minimum=0.0,
                                maximum=0.85,
                                value=0.60,
                                step=0.05,
                                label="Siła stabilizacji kolorów",
                            )

                        with gr.Row():
                            crf_slider = gr.Slider(
                                minimum=14, maximum=26, value=18, step=1, label="Jakość MP4 (CRF – mniej = lepiej)"
                            )
                            side_by_side = gr.Checkbox(value=False, label="Film porównawczy (przed | po)")

                        with gr.Row():
                            run_btn = gr.Button("🎨 Koloryzuj fragment", variant="primary", scale=3)
                            cancel_btn = gr.Button("⏹️ Anuluj", variant="stop", scale=1)

                        status_md = gr.Markdown("")

                    with gr.Column(scale=6):
                        with gr.Group():
                            gr.Markdown("### 1. Szybki podgląd pojedynczej klatki")
                            with gr.Row():
                                preview_ts = gr.Slider(
                                    minimum=0.0,
                                    maximum=60.0,
                                    value=0.0,
                                    step=0.1,
                                    label="Moment w filmie (sekundy)",
                                    scale=3,
                                )
                                preview_btn = gr.Button("👁️ Podgląd klatki", scale=1)
                            use_preview_btn = gr.Button("📍 Ustaw początek fragmentu ('Od') z tego momentu", size="sm")
                            preview_slider = gr.ImageSlider(
                                label="Porównanie (lewo: oryginał, prawo: kolor)",
                                type="numpy",
                            )
                            preview_info = gr.Markdown("")

                        with gr.Group():
                            gr.Markdown("### 2. Gotowy pokolorowany film")
                            video_out = gr.Video(label="Wynik")
                            file_out = gr.File(label="Pobierz plik MP4")

                engine_dd.change(
                    fn=_on_engine_change,
                    inputs=engine_dd,
                    outputs=[ddcolor_group, memory_group, proximity_cb, deoldify_group, temporal_group],
                )
                dl_btn.click(
                    fn=_download_selected_weights,
                    inputs=engine_dd,
                    outputs=[engines_status_md, dl_status_md],
                )
                video_in.change(
                    fn=_on_video_upload,
                    inputs=video_in,
                    outputs=[video_meta, meta_state, preview_ts, start_sec, end_sec, range_mode, range_summary],
                )
                for ctrl in (range_mode, start_sec, end_sec):
                    ctrl.change(
                        fn=_update_range_ui,
                        inputs=[range_mode, start_sec, end_sec, meta_state],
                        outputs=[clip_controls, range_summary, run_btn],
                    )
                preset_5_btn.click(
                    fn=lambda s, st: _apply_preset(5.0, s, st),
                    inputs=[start_sec, meta_state],
                    outputs=[range_mode, start_sec, end_sec, clip_controls, range_summary, run_btn],
                )
                preset_10_btn.click(
                    fn=lambda s, st: _apply_preset(10.0, s, st),
                    inputs=[start_sec, meta_state],
                    outputs=[range_mode, start_sec, end_sec, clip_controls, range_summary, run_btn],
                )
                preset_30_btn.click(
                    fn=lambda s, st: _apply_preset(30.0, s, st),
                    inputs=[start_sec, meta_state],
                    outputs=[range_mode, start_sec, end_sec, clip_controls, range_summary, run_btn],
                )
                preset_full_btn.click(
                    fn=lambda s, st: _apply_preset(0.0, s, st),
                    inputs=[start_sec, meta_state],
                    outputs=[range_mode, start_sec, end_sec, clip_controls, range_summary, run_btn],
                )
                use_preview_btn.click(
                    fn=_set_start_from_preview,
                    inputs=[preview_ts, end_sec, meta_state],
                    outputs=[range_mode, start_sec, end_sec, clip_controls, range_summary, run_btn],
                )
                preview_btn.click(
                    fn=_preview_frame,
                    inputs=[video_in, preview_ts, engine_dd, model_dd, input_size, deoldify_rf, saturation],
                    outputs=[preview_slider, preview_info],
                )
                run_btn.click(
                    fn=_run_video_colorization,
                    inputs=[
                        video_in,
                        engine_dd,
                        model_dd,
                        input_size,
                        cmnet_res_dd,
                        scene_cut_thr,
                        proximity_cb,
                        ref_img_in,
                        deoldify_rf,
                        saturation,
                        temporal_dd,
                        temporal_strength,
                        side_by_side,
                        range_mode,
                        start_sec,
                        end_sec,
                        crf_slider,
                    ],
                    outputs=[video_out, file_out, status_md, engines_status_md],
                )
                cancel_btn.click(fn=_cancel_job, inputs=None, outputs=status_md)

            with gr.Tab("🖼️ Koloryzacja zdjęcia"):
                with gr.Row():
                    with gr.Column():
                        img_in = gr.Image(label="Wgraj czarno-białe zdjęcie", type="numpy")
                        img_engine_dd = gr.Dropdown(
                            choices=["DDColor", "DeOldify Video"],
                            value="DDColor",
                            label="Silnik",
                        )
                        img_model_dd = gr.Dropdown(
                            choices=list(MODEL_OPTIONS.keys()),
                            value=DEFAULT_MODEL_LABEL,
                            label="Model DDColor",
                        )
                        with gr.Row():
                            img_input_size = gr.Radio(choices=[256, 384, 512], value=512, label="Rozdzielczość DDColor")
                            img_deoldify_rf = gr.Slider(10, 45, value=25, step=1, label="DeOldify render_factor")
                        img_sat = gr.Slider(0.6, 1.5, value=1.0, step=0.05, label="Nasycenie kolorów")
                        img_btn = gr.Button("🎨 Koloryzuj zdjęcie", variant="primary")
                    with gr.Column():
                        img_compare = gr.ImageSlider(label="Porównanie (przed / po)", type="numpy")
                        img_out = gr.Image(label="Wynik do pobrania", type="numpy")

                def _img_run(im, eng_lbl, mod_lbl, sz, rf, sat):
                    key = "deoldify" if eng_lbl == "DeOldify Video" else "ddcolor"
                    return _preview_image(im, next(k for k, v in ENGINE_CHOICES.items() if v == key), mod_lbl, sz, rf, sat)

                img_btn.click(
                    fn=_img_run,
                    inputs=[img_in, img_engine_dd, img_model_dd, img_input_size, img_deoldify_rf, img_sat],
                    outputs=[img_compare, img_out],
                )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.queue(default_concurrency_limit=1)
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
        allowed_paths=[str(OUTPUTS_DIR)],
    )
