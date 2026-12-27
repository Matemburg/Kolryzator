# 🎬 Koloryzator Filmów AI

Lokalna aplikacja (Gradio + CLI) do kolorowania starych, czarno-białych filmów i zdjęć z zachowaniem oryginalnego dźwięku i ostrości obrazu.

## Obsługiwane silniki AI
1. **ColorMNet + DDColor (`DINOv2`)** *(domyślny)* — DDColor koloruje klatkę kluczową na każdej scenie (albo używasz własnego zdjęcia referencyjnego), a ColorMNet przenosi kolory przez całą scenę bez migotania.
2. **CMNET2 + DDColor (`DINOv3 ViT-B/16`)** — nowsza, dokładniejsza wersja ColorMNet (świetna na karty **≥12–16 GB VRAM**, z opcją `proximity bias`).
3. **DeOldify Video** (`ColorizeVideo_gen.pth`) — czysta implementacja PyTorch (`strict=True`), bez przestarzałego `fastai==1.0.60`.
4. **DDColor** — najszybszy, klatka po klatce z opcjonalną stabilizacją `DIS Optical Flow + EMA`.

## Najważniejsze funkcje
- **Bez kopiowania filmu na dysk** — wybierasz plik bezpośrednio z dysku (natywne okno wyboru lub wklejona ścieżka, także z cudzysłowami z „Kopiuj jako ścieżkę”); możesz też wskazać dowolny folder zapisu i jednym kliknięciem wyczyścić stary cache Gradio.
- **Koloryzacja krótkich fragmentów** (`Od` / `Do`, skróty `5 s`, `10 s`, `30 s`, `Cały film`, przycisk ustawiania startu z klatki podglądu).
- **Własna klatka referencyjna w kolorze** dla ColorMNet / CMNET2.
- **Skalowalna rozdzielczość koloru** (`480 / 540 / 720 / 1080 / Oryginalna`) przy zachowaniu pełnej ostrości oryginalnego kanału jasności `L`.
- **Zero kompilacji CUDA C++** — zawiera czysty zamiennik PyTorch dla `spatial_correlation_sampler`.
- **Pełne logowanie** (`logs/app.log`, `logs/crash.log`), bezpieczne krótkie nazwy plików wynikowych i obsługa polskich znaków w ścieżkach Windows.
- **Zachowanie dźwięku** przez wbudowany FFmpeg (`imageio-ffmpeg`).

## Instalacja na nowym komputerze (Windows + NVIDIA GPU)
1. Sklonuj repozytorium:
   ```powershell
   git clone <URL_TWOJEGO_REPO>
   cd "Koloryzator Filmów"
   ```
2. Uruchom dwuklikiem **`instaluj.bat`** (pobierze `DDColor`, `cmnet2`, utworzy `.venv` i zainstaluje PyTorch CUDA 12.1 + zależności).
3. Uruchom **`uruchom.bat`** — otworzy się interfejs w przeglądarce: `http://127.0.0.1:7860`.
   *(Wagi modeli pobierają się automatycznie na żądanie do folderu projektu — bez zaśmiecania dysku `C:`.)*

## Uruchomienie przez CLI
```powershell
.\.venv\Scripts\python.exe cli.py "sciezka\do\filmu.mp4" --engine cmnet2 --max-side 720 --start 10 --duration 5 --side-by-side
```

## Wymagania sprzętowe
- **8 GB VRAM (np. GTX 1070 Ti):** `ColorMNet` / `CMNET2` przy `480–540 px`, `DeOldify`, `DDColor`.
- **16 GB VRAM+ (np. RTX 4060 Ti 16GB / 4070 Ti Super / 4080):** `CMNET2 (DINOv3)` przy `720–1080 px` + `proximity bias`.
