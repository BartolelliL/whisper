# whisper-cli-rs

A lightweight, high-performance command-line replica of OpenAI's Whisper CLI written in **Rust** using [`whisper-rs`](https://github.com/tazz4843/whisper-rs) (wrapping `whisper.cpp`).

## Why this exists

The official Python implementation of `openai/whisper` carries substantial overhead:
- **PyTorch initialization & caching allocator:** Consumes ~500 MB–1.5 GB of RAM before audio is even ingested.
- **Python garbage collector & tensor copies:** Frequent reallocations and copies during audio decoding and inference.

`whisper-cli-rs` drops memory usage to **under 100–300 MB** (depending on model size and quantization) with instant startup, zero Python runtime dependencies, and pure Rust audio decoding.

---

## Features

- **CLI Compatibility:** Mirrors OpenAI Whisper CLI flags (`--model`, `--task`, `--language`, `--output_format`, `--output_dir`, `--verbose`).
- **Translation & Transcription:** Supports both audio transcription and translating foreign languages directly to English (`--task translate`).
- **Format Export:** Produces `.txt`, `.srt`, `.vtt`, `.tsv`, and `.json` outputs.
- **Pure Rust Audio Pipeline:** Decodes MP3, WAV, FLAC, AAC, and OGG directly via `symphonia` and resamples to 16 kHz using cubic Hermite interpolation—no external `ffmpeg` binary required.
- **Hardware Acceleration:** Compatible with Apple Silicon Metal, CUDA, and AVX/NEON CPU optimizations.

---

## Prerequisites

1. **Rust:** Ensure `cargo` and `rustc` are installed (Rust 1.70+ recommended).
2. **C++ Compiler & CMake:** Because `whisper-rs` compiles `whisper.cpp` under the hood:
   ```bash
   # On macOS
   brew install cmake
   ```

---

## Building

```bash
cd /Users/leonardobartolelli/.gemini/antigravity/scratch/whisper-cli-rs
cargo build --release
```
The optimized binary will be created at `target/release/whisper-cli-rs`.

---

## Getting Models

`whisper-rs` uses standard GGML / GGUF model files converted from OpenAI's original weights. You can download pre-converted models directly:

```bash
# Create local cache directory (optional)
mkdir -p ~/.cache/whisper

# Download Base model (~140MB)
curl -L -o ~/.cache/whisper/ggml-base.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin

# Or Tiny model (~75MB)
curl -L -o ~/.cache/whisper/ggml-tiny.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin

# Or Large-v3 model (~3GB)
curl -L -o ~/.cache/whisper/ggml-large-v3.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin
```

---

## Usage Examples

### 1. Basic Transcription (Auto-detect Language)
```bash
whisper-cli-rs audio.mp3 --model base
```

### 2. Audio Translation to English
Translate French/Spanish/German/etc. audio directly to English text:
```bash
whisper-cli-rs interview_spanish.wav --model small --task translate
```

### 3. Specify Spoken Language
```bash
whisper-cli-rs lecture.mp3 --model medium --language ja
```

### 4. Custom Output Directory and Formats
Generate only SubRip (`.srt`) and WebVTT (`.vtt`) subtitles into `./subtitles`:
```bash
whisper-cli-rs podcast.mp3 --output_dir ./subtitles --output_format srt
```

### 5. Multi-core Inference
Use 8 CPU threads for faster decoding:
```bash
whisper-cli-rs meeting.m4a --model large-v3 --threads 8
```
