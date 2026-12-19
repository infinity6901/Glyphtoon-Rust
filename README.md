# GlyphToon (Rust)

A pure-Rust port of [GlyphToon](https://github.com/infinity6901/GlyphToon): scan comic/manhwa/webtoon pages,
OCR the text, translate it, and re-letter the cleaned page. It ships as one binary with the web UI embedded
and exposes the same HTTP API as the Python version, so the UI is unchanged.

```
cargo build --release
./target/release/glyphtoon            # opens http://127.0.0.1:8765
./target/release/glyphtoon --port 9000 --no-browser
```

`GLYPHTOON_HOME` chooses where `fonts/`, `models/`, `output/` and `settings.json` live (default: current directory).
No Python, no ONNX Runtime and no C++ toolchain are needed: neural models run on [`tract`](https://github.com/sonos/tract).

## What is ported

- Server and API (pages, CBZ open/save, thumbs, scan/detect, OCR of a drawn box, render/save PNG/JPG/WebP/PSD, settings, models, fonts, translate)
- Detection and OCR: RapidOCR (PP-OCR det/rec/cls), CTD and YSGYolo bubble detection, tiled detection, seam stitching across pages, line grouping
- Cleaning: flat fill / Telea (own implementation), LaMa and MI-GAN through tract, feathered compositing, byte-bounded caches
- Lettering: layout and fitting, SFX classification and styled redraw, floating mode, manual bubbles, mask brush
- Translate: Gemini and OpenAI-compatible servers, pacing, retries, cancel
- Layered PSD export (original, cleaned page, lettering)

## Differences from the Python version

- OCR uses PP-OCRv3 models (downloaded from the `rapidocr_onnxruntime` wheel); the v5 and LaMa/MI-GAN downloads come from Hugging Face.
- Koharu layout detection and Manga-OCR are not available. The VLM recogniser is.
- Dictionary-based OCR autocorrect and word-cost fixes are skipped.
- No GPU execution; everything runs on CPU. WebP output is lossless.
- Neural inpainting (LaMa, MI-GAN) and CTD/YSGYolo were written to match the Python code but have only been exercised
  where models were reachable; treat them as less tested than the OCR, render and PSD paths.

## Development

```
cargo test
scripts/smoke_test.py --exe target/release/glyphtoon   # needs Python + Pillow
cargo clippy
```
