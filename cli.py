"""Wiersz poleceń (CLI) do koloryzacji filmów (DDColor, ColorMNet, CMNET2, DeOldify)."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from colorizer import MODEL_OPTIONS, VideoColorizerEngine, get_device_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Koloryzator Filmów AI (DDColor / ColorMNet / CMNET2 / DeOldify)")
    parser.add_argument("input", help="Ścieżka do pliku wideo wejściowego")
    parser.add_argument("-o", "--output", help="Ścieżka do pliku MP4 wyjściowego")
    parser.add_argument(
        "--engine",
        default="colormnet",
        choices=["colormnet", "cmnet2", "deoldify", "ddcolor"],
        help="Silnik koloryzacji (domyślnie: colormnet)",
    )
    parser.add_argument(
        "--model",
        default="piddnad/ddcolor_modelscope",
        choices=list(MODEL_OPTIONS.values()),
        help="Model DDColor (solo lub do klatek kluczowych w ColorMNet/CMNET2)",
    )
    parser.add_argument("--size", type=int, default=512, choices=[256, 384, 512], help="Rozdzielczość analizy DDColor")
    parser.add_argument("--max-side", type=int, default=540, help="Maks. bok dla ColorMNet/CMNET2 (0 = oryginał)")
    parser.add_argument("--render-factor", type=int, default=21, help="DeOldify render_factor (domyślnie 21)")
    parser.add_argument("--proximity-bias", action="store_true", help="Włącz proximity bias (CMNET2 / DINOv3)")
    parser.add_argument("--scene-threshold", type=float, default=28.0, help="Próg wykrywania cięcia sceny")
    parser.add_argument("--saturation", type=float, default=1.0, help="Mnożnik nasycenia kolorów")
    parser.add_argument("--temporal", default="flow", choices=["flow", "ema", "off"], help="Stabilizacja (DDColor/DeOldify)")
    parser.add_argument("--strength", type=float, default=0.60, help="Siła stabilizacji (0.0 – 0.85)")
    parser.add_argument("--side-by-side", action="store_true", help="Zapisz porównanie (oryginał | kolor)")
    parser.add_argument("--start", type=float, default=0.0, help="Start w sekundach")
    parser.add_argument("--duration", type=float, default=0.0, help="Długość w sekundach (0 = cały film)")
    parser.add_argument("--crf", type=int, default=18, help="Jakość H.264 (mniej = lepiej)")
    args = parser.parse_args()

    in_path = Path(args.input)
    if args.output:
        out_path = Path(args.output)
    else:
        suffix = "_porownanie" if args.side_by_side else "_kolor"
        out_path = Path(__file__).resolve().parent / "outputs" / f"{in_path.stem}_{args.engine}{suffix}.mp4"

    print(get_device_summary())
    print(f"Silnik:  {args.engine}")
    print(f"Wejście: {in_path}")
    print(f"Wyjście: {out_path}")

    engine = VideoColorizerEngine()
    pbar = tqdm(total=100, unit="%", ncols=90)
    last_pct = [0]

    def cb(frac: float, msg: str) -> None:
        pct = int(round(frac * 100))
        if pct > last_pct[0]:
            pbar.update(pct - last_pct[0])
            last_pct[0] = pct
        pbar.set_postfix_str(msg[:55])

    try:
        engine.colorize_video(
            str(in_path),
            str(out_path),
            engine_key=args.engine,
            model_id=args.model,
            input_size=args.size,
            deoldify_render_factor=args.render_factor,
            cmnet_max_side=args.max_side,
            cmnet_proximity_bias=args.proximity_bias,
            scene_cut_threshold=args.scene_threshold,
            saturation=args.saturation,
            temporal_mode=args.temporal,
            temporal_strength=args.strength,
            side_by_side=args.side_by_side,
            start_sec=args.start,
            duration_sec=args.duration,
            crf=args.crf,
            progress_cb=cb,
        )
    finally:
        pbar.close()

    print(f"Gotowe: {out_path}")


if __name__ == "__main__":
    main()
