# Whisper CLI (Rust) — Apple A18 Pro Optimization, Build, Deployment & Verification Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade, optimize, build, deploy, and end-to-end verify this Rust Whisper CLI (`whisper`) for an Apple A18 Pro MacBook Neo with 8 GB unified memory, replacing `~/.local/bin/whisper` and passing a full 69-minute Italian `.mov` Shipping Gate.

**Architecture:** Upgrade `whisper-rs` from `0.11.1` (`whisper.cpp 1.5.4`) to the locally cached `0.16.0` (`whisper.cpp 1.8.3`) with Metal (embedded shaders + Flash Attention), Core ML (16-core ANE encoder support with automatic fallback), and Apple Accelerate/NEON/SME2 CPU fallback. Replace whole-file decoding in `src/audio.rs` with an O(1)-memory streaming pipeline (`ffmpeg` audio-only pipe for video containers to avoid reading 6.55 GB of H.264 packets + improved anti-aliased `symphonia` fallback) feeding silence-aware 5-minute chunks into a single reused `WhisperState`, then atomically deploy `target/release/whisper` to `~/.local/bin/whisper` and verify on `Video.mov`.

**Tech Stack:** Rust 1.99.1 (`edition = "2021"`), `whisper-rs 0.16.0` / `whisper-rs-sys 0.15.0` (`whisper.cpp 1.8.3`, `ggml 0.9.5`), Metal + CoreML + Accelerate frameworks, `symphonia 0.5.5`, system `ffmpeg` (`/opt/homebrew/bin/ffmpeg`), `clap 4.4`, `serde` / `serde_json`, `anyhow`, `libc 0.2`.

**Spec:** User request requirements (Sections 1–4) + verified local codebase/hardware analysis below.

---

## Codebase & Model Lookup Analysis (Verified Baseline)

### Current Repository (`/Users/leonardobartolelli/Desktop/Projects/whisper WIP`)
- **Git state:** Unborn `main` branch (no commits yet); untracked `Cargo.toml`, `Cargo.lock`, `README.md`, `src/`, `.DS_Store`, and pre-existing `target/`.
- **Inference backend (`Cargo.toml`, `src/main.rs`):**
  - Uses `whisper-rs = { version = "0.11", features = ["metal"] }` (`0.11.1` / `whisper-rs-sys 0.9.0` / `whisper.cpp 1.5.4` — predates `large-v3-turbo`, lacks Flash Attention, lacks embedded Metal shaders, does not enable `coreml`).
  - No `[profile.release]` tuning and no `.cargo/config.toml` (`target-cpu=native`).
  - Package builds `target/release/whisper-cli-rs` instead of `whisper`.
  - Runs `state.full(params, &pcm_data)` monolithically on the full audio vector (~264.5 MB PCM + ~211.6 MB 128-mel spectrogram for a 69-min file).
  - Defaults `--threads` to `available_parallelism()` (= 6 on A18 Pro, mixing 2 P-cores + 4 E-cores).
  - `args.temperature` is parsed in `src/args.rs:61-62` but never applied to `FullParams`; `args.verbose` (`default_value_t = true` on `bool`) cannot be turned off via CLI.
  - `indicatif = "0.17"` is declared in `Cargo.toml` but unused.
- **Audio decoding pipeline (`src/audio.rs`):**
  - Pure-Rust `symphonia 0.5.5` reads packets sequentially and averages channels into a single full-file `Vec<f32>` via a cubic Hermite `StreamResampler`.
  - **Critical bottleneck on `Video.mov` (6.675 GB, 4,133.52s, H.264 12.66 Mbps + 48 kHz stereo AAC-LC 251 kbps):** `symphonia-format-isomp4`'s `next_packet()` reads and heap-allocates all 103,369 H.264 video frames (~6.55 GB) from disk before `src/audio.rs:82` discards them, polluting page cache on 8 GB RAM.
  - `StreamResampler` downsamples 48 kHz → 16 kHz (3:1) without an anti-aliasing low-pass filter, folding 8–24 kHz energy into the speech band, and never flushes final tail samples.
  - Track selection (`codec != CODEC_TYPE_NULL`) does not verify an audio stream (`sample_rate.is_some()`), and `extract_packet_mono` omits `S8`/`U16`/`U24`/`U32` buffers.
- **Existing binary & local cache:**
  - `~/.local/bin/whisper` is a separate 10.5 MB Mach-O arm64 executable defaulting to `--model turbo`, `--model_dir`, `--device`, `-o`, `-f`.
  - `~/.cache/whisper/` already holds `ggml-large-v3-turbo-q5_0.bin` (574 MB), `ggml-small.bin` (488 MB), `ggml-base.bin` (148 MB), legacy `ggml-metal.metal` (180 KB), and an incomplete `large-v3-turbo.pt.part` (4.1 MB).
  - Local Cargo cache already contains `whisper-rs-0.16.0`, `whisper-rs-sys-0.15.0`, `bindgen-0.72.1`, `semver-1.0.28`, `libc-0.2.191`.
  - Toolchain: `rustc 1.99.1` (`target-cpu=native` → `apple-m4`), Apple `clang 21.0.0`, CommandLineTools SDK (includes `CoreML.framework`, `Metal.framework`, `Accelerate.framework`; no Xcode `xcrun metal`, which is not needed because `whisper-rs-sys 0.15.0` builds with `GGML_METAL_EMBED_LIBRARY=ON` via `.incbin`).
  - Hardware verified via `sysctl`: Apple A18 Pro, 6 cores (2 P-cores + 4 E-cores), 8 GB unified memory (`8,589,934,592` B), ARMv9.2-A with `FP16`, `BF16`, `DOTPROD`, `I8MM`, `SME`, `SME2`, 5-core GPU (`AGXAcceleratorG17P`), 16-core ANE (`H11ANE` / `AppleT8140ANEHAL`).

### Exact Current Model Lookup Order (`src/model.rs:12-61` & `src/main.rs:18-25`)
1. **Direct path (`src/model.rs:13-16`):** Checks `PathBuf::from(model_arg).exists()` verbatim (absolute or CWD-relative).
2. **Filename normalization (`src/model.rs:18-23`):** Lowercases `model_arg`; keeps verbatim if ending in `.bin` or `.gguf`, otherwise converts to `ggml-<model_name>.bin`.
3. **Current working directory (`src/model.rs:25-29`):** Checks `./<filename>`.
4. **User cache directory (`src/model.rs:31-37, 59-61`):** Reads **`HOME`** env var and checks `$HOME/.cache/whisper/<filename>`.
5. **Failure (`src/model.rs:39-56`):** No auto-download; prints a `curl` HuggingFace hint if in `KNOWN_MODELS`, otherwise bails.
6. **Environment variables currently read:**
   - `HOME` (for `$HOME/.cache/whisper/<filename>` and `$HOME/.cache/whisper/ggml-metal.metal`).
   - `GGML_METAL_PATH_RESOURCES` (`src/main.rs:18-25`: if unset and `$HOME/.cache/whisper/ggml-metal.metal` exists, sets it to `$HOME/.cache/whisper`).
   - Not currently supported: `WHISPER_MODEL_DIR`, `XDG_CACHE_HOME`, `--model_dir`, or `"turbo"` alias.

---

## Global Constraints

- Hardware target: **Apple A18 Pro** with **8 GB unified memory** (6-core CPU: 2 P + 4 E, 5-core GPU, 16-core Neural Engine), macOS arm64 with CommandLineTools only (no Xcode `metal` CLI).
- Hardware acceleration: Metal for the 5-core GPU (embedded library + Flash Attention), Core ML for the 16-core Neural Engine (`WHISPER_COREML=ON` + `WHISPER_COREML_ALLOW_FALLBACK=1`), and ARM64 NEON/SME2 + Apple Accelerate for CPU fallback.
- 8 GB RAM budget: keep peak process memory well under 8 GB (target `< 2.5 GB` peak footprint, zero OOM kills, no heavy swapping) via Q5_0 quantization (`ggml-large-v3-turbo-q5_0.bin`), streaming audio ingestion, and bounded silence-aware chunking.
- Release build tuning: Rust `target-cpu=native`, `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = "symbols"`, and `GGML_NATIVE=ON` (do NOT enable `GGML_LTO=ON` across Apple Clang and rustc LLVM bitcode).
- Binary name & deployment: release binary named exactly `whisper`, replacing `/Users/leonardobartolelli/.local/bin/whisper` via atomic inode replacement (avoiding macOS AMFI code-signature `SIGKILL`).
- Shipping Gate: end-to-end test on `/Users/leonardobartolelli/Desktop/FIN/13-La Responsabilità dell'Assistente Bagnanti/Video.mov` (6.675 GB, 4,133.52s) producing complete, accurate Italian transcription, safely under 8 GB RAM without heavy swapping, reporting total runtime, real-time factor, and observed CPU/GPU/NPU usage.

## Review Focus

1. **6.67 GB QuickTime `.mov` ingestion without reading H.264 video packets or buffering 69 minutes of PCM:** Passing a multi-GB `.mov` file must extract only the AAC audio stream via `ffmpeg` pipe (with clean process reaping and pure-Rust fallback) and cap PCM memory to a single bounded chunk (`<= 330s` / `~21 MB`). Pinned by tests in Task 3.
2. **Silence-aware chunk boundaries and zero-drift multi-hour timestamps:** Splitting long audio must pick the lowest-energy silence valley inside `[target - window, target + window]` rather than slicing mid-word, and compute chunk timestamp offsets via exact `u64` sample counts (`start_sample * 1000 / 16_000`) with no floating-point drift past 1 hour. Pinned by tests in Task 3 and Task 5.
3. **Model lookup precedence, `turbo` Q5_0 resolution, and Core ML `.mlmodelc` path derivation:** Lookup must preserve backwards-compatible direct-path/CWD/`$HOME/.cache/whisper` fallback while honoring `--model_dir`, `WHISPER_MODEL_DIR`, `XDG_CACHE_HOME`, and aliasing `turbo` → `ggml-large-v3-turbo-q5_0.bin`; Core ML sidecar derivation must strip `-q5_0` before appending `-encoder.mlmodelc`. Pinned by tests in Task 2.
4. **CLI flag parsing and safe output directory behavior:** `--temperature`, `--verbose=false` / `--quiet`, `--device cpu|metal|auto`, `-f`, `--flash_attn=false`, and explicit `-o .` must parse and propagate accurately without silently writing files into the input video's directory when `-o .` is passed. Pinned by tests in Task 4.
5. **macOS Apple Silicon binary replacement and accented Unicode (NFD/NFC) file paths:** Replacing `~/.local/bin/whisper` must use atomic temp-file + `mv` so macOS never `SIGKILL`s a stale vnode signature, and paths with accented characters like `Responsabilità` must decode and emit valid UTF-8 transcripts cleanly. Pinned by tests in Task 3, Task 5, and verification in Task 6.

---

## File Structure

| File | Action | Responsibility |
| :--- | :--- | :--- |
| `.gitignore` | Create | Exclude `/target`, `.DS_Store`, temporary output files |
| `.cargo/config.toml` | Create | `aarch64-apple-darwin` `-C target-cpu=native` + `GGML_NATIVE=ON` |
| `Cargo.toml` | Modify | `[[bin]] name = "whisper"`, `whisper-rs 0.16` (`metal` + `coreml` on macOS), `libc 0.2` on Unix, remove unused `indicatif`, tuned `[profile.release]` |
| `src/model.rs` | Modify | Model path lookup (`--model_dir`, `WHISPER_MODEL_DIR`, CWD, `XDG_CACHE_HOME`, `$HOME/.cache/whisper`), `turbo` Q5_0 alias, `coreml_encoder_path()` + unit tests |
| `src/audio.rs` | Modify | Streaming `AudioSampleReader` (`ffmpeg` audio-only pipe for video containers/fallback + improved anti-aliased `symphonia` decoder), `AudioChunker` with $O(N)$ silence-valley splitting + unit tests |
| `src/args.rs` | Modify | OpenAI-compatible CLI flags (`--model`, `--model_dir`, `--device`, `-o`, `-f`, `--threads`, `--verbose`/`--quiet`, `--temperature`, `--beam_size`, `--initial_prompt`, `--flash_attn`, `--chunk_secs`) + unit tests |
| `src/telemetry.rs` | Create | `RunStats` (wall time, RTF, speedup), `peak_rss_bytes()` via macOS `getrusage`, `resolve_thread_count()`, backend diagnostics formatting + unit tests |
| `src/formats.rs` | Modify | `BufWriter` file output, `extract_prompt_tail()` helper for cross-chunk context carryover, UTF-8 & multi-hour timestamp unit tests |
| `src/main.rs` | Modify | Wire `whisper-rs 0.16` (`use_gpu`, `flash_attn`, `get_segment`), streaming chunked transcription with language lock & prompt carryover, telemetry summary, remove legacy `GGML_METAL_PATH_RESOURCES` hack |
| `README.md` | Modify | Document `whisper` binary name, A18 Pro build/backends, model lookup order, and verified flags |

---

### Task 1: Repository Hygiene, A18 Pro Release Build Config & `whisper-rs 0.16` Upgrade

**Files:**
- Create: `.gitignore`
- Create: `.cargo/config.toml`
- Modify: `Cargo.toml`
- Modify: `src/main.rs` (minimal API migration shim for `whisper-rs 0.16`)

**Interfaces:**
- Consumes: Cached `whisper-rs 0.16.0` / `whisper-rs-sys 0.15.0` / `libc 0.2` in `~/.cargo/registry`.
- Produces: Compiling binary crate target named `whisper` linked against `whisper.cpp 1.8.3` with `Metal` (embedded shaders), `CoreML` (fallback enabled), and `Accelerate` + native A18 Pro CPU flags.

- [ ] **Step 1: Create `.gitignore` and commit initial baseline**

Create `.gitignore` ignoring `/target`, `.DS_Store`, and `*.swp`. Initialize the repository baseline commit so all subsequent tasks have clean incremental diffs:

```bash
git add .gitignore Cargo.toml Cargo.lock README.md src/
git commit -m "chore: record baseline whisper-cli-rs sources"
```

- [ ] **Step 2: Create `.cargo/config.toml` for Apple A18 Pro native codegen**

Configure:
```toml
[target.aarch64-apple-darwin]
rustflags = ["-C", "target-cpu=native"]

[env]
GGML_NATIVE = "ON"
```

- [ ] **Step 3: Update `Cargo.toml` for binary name `whisper`, `whisper-rs 0.16` (`metal` + `coreml`), `libc`, and release profile**

Apply these exact changes to `Cargo.toml`:
- Add `[[bin]]` with `name = "whisper"` and `path = "src/main.rs"`.
- Replace `whisper-rs = { version = "0.11", features = ["metal"] }` with:
  - `[dependencies]`: `whisper-rs = "0.16"` (remove unused `indicatif = "0.17"`).
  - `[target.'cfg(target_os = "macos")'.dependencies]`: `whisper-rs = { version = "0.16", features = ["metal", "coreml"] }`.
  - `[target.'cfg(unix)'.dependencies]`: `libc = "0.2"`.
- Add `[profile.release]`:
  - `opt-level = 3`
  - `lto = "fat"`
  - `codegen-units = 1`
  - `panic = "abort"`
  - `strip = "symbols"`

- [ ] **Step 4: Update `src/main.rs` segment extraction calls to compile with `whisper-rs 0.16`**

In `src/main.rs`:
- Replace `state.full_n_segments()?` with `let num_segments = state.full_n_segments();` (returns `c_int` directly in `0.16`).
- Replace `full_get_segment_text(i)` / `full_get_segment_t0(i)` / `full_get_segment_t1(i)` with:
  `let seg = state.get_segment(i).context("Missing segment")?;`
  `seg.to_str_lossy()?.into_owned()`, `seg.start_timestamp()`, `seg.end_timestamp()`.
- Remove the legacy `GGML_METAL_PATH_RESOURCES` / `ggml-metal.metal` lookup block (`src/main.rs:18-25`) since `whisper-rs-sys 0.15.0` embeds Metal shaders (`GGML_METAL_EMBED_LIBRARY=ON`).

- [ ] **Step 5: Verify compilation and backend linkage**

Run: `cargo test --offline --no-run` (fall back to `cargo test --no-run` only if a minor transitive crate is missing from offline cache).
Expected: PASS — `whisper-rs-sys 0.15.0` builds `whisper.cpp 1.8.3` with `CoreML framework found`, `Metal framework found`, `Accelerate framework found`, `Embedding Metal library`, and zero Rust compile errors.

- [ ] **Step 6: Commit**

```bash
git add .cargo/config.toml Cargo.toml Cargo.lock src/main.rs
git commit -m "build: upgrade to whisper-rs 0.16 with Metal, CoreML, and A18 Pro native tuning"
```

---

### Task 2: Deterministic Model Lookup, `turbo` Q5_0 Alias & Core ML Sidecar Detection (`src/model.rs`)

**Files:**
- Modify: `src/model.rs`

**Interfaces:**
- Consumes: Standard filesystem & env vars (`WHISPER_MODEL_DIR`, `XDG_CACHE_HOME`, `HOME`).
- Produces:
  - `pub fn resolve_model_path(model_arg: &str) -> Result<PathBuf>`
  - `pub fn resolve_model_path_with_dir(model_arg: &str, model_dir: Option<&Path>) -> Result<PathBuf>`
  - `pub fn coreml_encoder_path(model_path: &Path) -> PathBuf`

- [ ] **Step 1: Write failing unit tests in `src/model.rs`**

Add `#[cfg(test)] mod tests` testing pure lookup helper `resolve_model_in_dirs(model_arg: &str, search_dirs: &[PathBuf]) -> Result<PathBuf>` (avoids process-global env races in parallel tests!) plus `coreml_encoder_path`:

```rust
#[test]
fn test_direct_file_path_takes_priority() { ... } // existing file path returned verbatim

#[test]
fn test_search_dir_priority_model_dir_before_cwd_and_cache() { ... } // same filename in dir0 & dir1 returns dir0

#[test]
fn test_turbo_alias_prefers_q5_0_then_falls_back_to_fp16() { ... } // "turbo" picks ggml-large-v3-turbo-q5_0.bin over ggml-large-v3-turbo.bin when both exist; falls back to ggml-large-v3-turbo.bin when only fp16 exists

#[test]
fn test_large_v3_turbo_falls_back_to_q5_0() { ... } // "large-v3-turbo" resolves ggml-large-v3-turbo-q5_0.bin if full bin absent

#[test]
fn test_coreml_encoder_path_strips_quant_suffix() {
    assert_eq!(
        coreml_encoder_path(Path::new("/cache/ggml-large-v3-turbo-q5_0.bin")),
        PathBuf::from("/cache/ggml-large-v3-turbo-encoder.mlmodelc")
    );
    assert_eq!(
        coreml_encoder_path(Path::new("/cache/ggml-base.bin")),
        PathBuf::from("/cache/ggml-base-encoder.mlmodelc")
    );
}

#[test]
fn test_missing_known_model_error_mentions_download_url_and_search_paths() { ... }
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test model::`
Expected: FAIL — `resolve_model_path_with_dir`, `resolve_model_in_dirs`, and `coreml_encoder_path` not defined.

- [ ] **Step 3: Implement model resolution and Core ML path helper in `src/model.rs`**

Implement:
- `candidate_filenames(model_arg: &str) -> Vec<String>`:
  - `"turbo"` → `["ggml-large-v3-turbo-q5_0.bin", "ggml-large-v3-turbo.bin"]`
  - `"large-v3-turbo"` → `["ggml-large-v3-turbo.bin", "ggml-large-v3-turbo-q5_0.bin"]`
  - ends with `.bin` or `.gguf` → `[lower]`
  - otherwise → `[format!("ggml-{}.bin", lower)]`
- `build_search_dirs(model_dir: Option<&Path>) -> Vec<PathBuf>` in exact priority order:
  1. `model_dir` (if `Some`)
  2. `WHISPER_MODEL_DIR` env var (if set & non-empty)
  3. Current working directory (`PathBuf::from(".")`)
  4. `$XDG_CACHE_HOME/whisper` (if `XDG_CACHE_HOME` set & non-empty)
  5. `$HOME/.cache/whisper` (if `HOME` set & non-empty)
- `resolve_model_in_dirs(model_arg: &str, search_dirs: &[PathBuf]) -> Result<PathBuf>`:
  - Direct file check: `if Path::new(model_arg).is_file() { return Ok(PathBuf::from(model_arg)); }`
  - For each directory in `search_dirs`, check each candidate filename in order (so an explicit `--model_dir` takes full precedence before falling back to CWD or cache, and within a directory `turbo` prefers `q5_0`).
  - On miss: include searched directories and HuggingFace `curl` hint for `KNOWN_MODELS` (including `"turbo"`, `"large-v3-turbo-q5_0"`, `"large-v3-turbo-q8_0"`, `"large-v3-q5_0"`).
- `pub fn resolve_model_path_with_dir(model_arg: &str, model_dir: Option<&Path>) -> Result<PathBuf>` and `pub fn resolve_model_path(model_arg: &str) -> Result<PathBuf>`.
- `pub fn coreml_encoder_path(model_path: &Path) -> PathBuf`: mirrors `whisper.cpp:3328-3346` (strip extension, strip trailing `-q?_?` 5-char quant suffix if present, append `-encoder.mlmodelc`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test model::`
Expected: PASS (all 6 model unit tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/model.rs
git commit -m "feat(model): add deterministic search dirs, turbo Q5_0 alias, and CoreML path helper"
```

---

### Task 3: Streaming Audio Pipeline, Anti-Aliased Resampling & Silence-Aware Chunking (`src/audio.rs`)

**Files:**
- Modify: `src/audio.rs`

**Interfaces:**
- Consumes: `symphonia 0.5.5`, optional system `ffmpeg` binary on `PATH`.
- Produces:
  - `pub const TARGET_SAMPLE_RATE: u32 = 16_000;`
  - `pub struct AudioChunk { pub samples: Vec<f32>, pub start_sample: u64 }` with `pub fn start_offset_ms(&self) -> i64` and `pub fn duration_secs(&self) -> f64`
  - `pub struct AudioChunker` with `pub fn open(path: &Path, target_secs: usize, search_window_secs: usize) -> Result<Self>`, `pub fn backend_name(&self) -> &'static str`, and `impl Iterator for AudioChunker<Item = Result<AudioChunk>>`
  - `pub fn is_video_container(path: &Path) -> bool`
  - `pub fn find_best_split_point(samples: &[f32], min_idx: usize, max_idx: usize) -> usize`

- [ ] **Step 1: Write failing unit tests in `src/audio.rs`**

Add `#[cfg(test)] mod tests` covering every Review Focus audio requirement:
1. `test_is_video_container`: `.mov`, `.MOV`, `.mp4`, `.mkv`, `.webm` → `true`; `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg` → `false`.
2. `test_find_best_split_point_selects_silence_valley`: construct 4s @ 16 kHz signal with amplitude `0.5` everywhere except `0.0` at `[2.0s..2.4s]`; assert `find_best_split_point(&buf, 16_000, 48_000)` falls strictly inside `[32_000..38_400]`.
3. `test_chunker_short_audio_yields_single_chunk_without_split`: synthetic 10s stream with `target_secs = 300`, `search_window_secs = 30` yields 1 chunk with `start_sample == 0`, `start_offset_ms() == 0`, length `160_000`.
4. `test_chunker_long_audio_splits_at_silence_with_exact_offsets`: synthetic 15s stream with `target_secs = 5`, `search_window_secs = 1` and silence valleys at `5.2s` and `10.3s` yields bounded chunks whose concatenated lengths equal `240_000` and whose `start_offset_ms()` equals `(start_sample * 1000 / 16_000) as i64` (test `AudioChunk { samples: vec![], start_sample: 66_136_000 }.start_offset_ms() == 4_133_500` for >1 hour zero-drift check!).
5. `test_stream_resampler_anti_aliasing_48k_to_16k`: feed 48 kHz sine at 1 kHz (passband) and 14 kHz (above 8 kHz Nyquist); after `process_chunk` + `flush`, assert 1 kHz RMS stays `> 0.55`, 14 kHz RMS is attenuated `< 0.08`, and output sample count is within `±32` of `input.len() / 3`.
6. `test_open_synthetic_wav_with_unicode_path`: write a minimal 16-bit PCM mono 16 kHz WAV file into a temp dir named `13-La Responsabilità dell'Assistente Bagnanti/test.wav` (accented path), open via `AudioChunker::open`, verify decoded samples match expected length and non-zero signal.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test audio::`
Expected: FAIL — `AudioChunk`, `AudioChunker`, `is_video_container`, `find_best_split_point` not defined.

- [ ] **Step 3: Implement streaming `AudioSampleReader`, anti-aliased `StreamResampler`, and `AudioChunker` in `src/audio.rs`**

Implementation details:
- **`is_video_container(path: &Path) -> bool`:** case-insensitive match on `mov`, `mp4`, `m4v`, `mkv`, `webm`, `avi`, `ts`, `mts`, `m2ts`, `flv`, `wmv`, `mpg`, `mpeg`, `3gp`, `ogv`.
- **Internal `enum SampleSource` (`Ffmpeg(FfmpegReader)` | `Symphonia(SymphoniaReader)`):**
  - `FfmpegReader`: spawns `ffmpeg -nostdin -hide_banner -loglevel error -i <path> -vn -sn -dn -map 0:a:0 -ac 1 -ar 16000 -f f32le -` with `stdout(Stdio::piped())` and `stderr(Stdio::piped())`. Reads via 64 KB `BufReader` in `f32::from_le_bytes` chunks. On EOF, calls `child.wait()` and returns an error including stderr if exit status is non-zero; implements `Drop` to `kill()` + `wait()` if dropped early (zero zombie processes).
  - `SymphoniaReader`: probes with `Hint`, selects the first track with `t.codec_params.codec != CODEC_TYPE_NULL && t.codec_params.sample_rate.is_some()` that `get_codecs().make()` accepts. Handles all `AudioBufferRef` variants (`U8`, `U16`, `U24`, `U32`, `S8`, `S16`, `S24`, `S32`, `F32`, `F64`) by converting to normalized mono `f32`. Uses an anti-aliased `StreamResampler` (31-tap Hann-windowed sinc low-pass FIR with cutoff `0.45 * dst_rate / src_rate` when downsampling, followed by cubic Hermite interpolation + explicit `flush()` at EOF).
  - Routing in `AudioChunker::open`:
    - If `is_video_container(path)`: try `FfmpegReader::open(path)` first (avoids reading 6.55 GB of H.264 video packets on `Video.mov`!); if `ffmpeg` binary is missing (`ErrorKind::NotFound`), fall back to `SymphoniaReader::open(path)`.
    - Otherwise (audio-only container): try `SymphoniaReader::open(path)` first; if unsupported codec/container, fall back to `FfmpegReader::open(path)`.
- **`find_best_split_point(samples: &[f32], min_idx: usize, max_idx: usize) -> usize`:**
  - Clamp `min_idx` / `max_idx` to `samples.len()`. Build `prefix_sq: Vec<f64>` over `samples[min_idx..max_idx]` in $O(N)$. Slide a 200 ms window (`3_200` samples) in 20 ms steps (`320` samples) to locate minimum average squared energy; return the window midpoint `min_idx + best_start + win / 2`.
- **`AudioChunker`:**
  - `target_secs == 0` disables splitting (reads to EOF into one chunk).
  - Otherwise, pulls into `buffer` until EOF or `buffer.len() >= (target_secs + search_window_secs) * 16_000` (default `330s = 5,280,000` samples ≈ **21.1 MB max**).
  - Calls `find_best_split_point(&self.buffer, min_idx, max_idx)` where `min_idx = target_secs.saturating_sub(search_window_secs) * 16_000`, `max_idx = (target_secs + search_window_secs) * 16_000`.
  - Splits off `remainder = self.buffer.split_off(split_idx)`, yields `AudioChunk { samples: chunk, start_sample }`, advances `self.emitted_samples += chunk.len() as u64`, keeps `self.buffer = remainder`.
  - `AudioChunk::start_offset_ms(&self) -> i64`: `((self.start_sample * 1000) / TARGET_SAMPLE_RATE as u64) as i64`.
  - Ensure empty files (0 decoded samples) return an explicit error `"Decoded 0 audio samples from file"`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test audio::`
Expected: PASS (all 6 audio unit tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/audio.rs
git commit -m "feat(audio): add streaming ffmpeg/symphonia reader, anti-aliased resampler, and silence-aware chunking"
```

---

### Task 4: CLI Flag Parity & Inference Configuration (`src/args.rs`)

**Files:**
- Modify: `src/args.rs`

**Interfaces:**
- Consumes: `clap 4.4`.
- Produces:
  - `pub enum Device { Auto, Metal, Cpu }`
  - `pub enum Task { Transcribe, Translate }`
  - `pub enum OutputFormat { Txt, Vtt, Srt, Tsv, Json, All }`
  - `pub struct CliArgs` with `pub fn is_verbose(&self) -> bool` and `pub fn use_gpu(&self) -> bool`

- [ ] **Step 1: Write failing unit tests in `src/args.rs`**

Add `#[cfg(test)] mod tests` using `CliArgs::try_parse_from(...)`:
1. `test_defaults_optimized_for_a18_pro`: `["whisper", "Video.mov"]` → `model == "turbo"`, `device == Device::Auto`, `use_gpu() == true`, `flash_attn == true`, `chunk_secs == 300`, `output_dir == PathBuf::from(".")`, `output_format == OutputFormat::All`, `temperature == 0.0`, `is_verbose() == true`, `threads == None`.
2. `test_device_cpu_disables_gpu`: `["whisper", "a.wav", "--device", "cpu"]` → `device == Device::Cpu`, `use_gpu() == false`.
3. `test_verbose_false_and_quiet_flags`: `["whisper", "a.wav", "--verbose", "false"]` → `is_verbose() == false`; `["whisper", "a.wav", "--quiet"]` → `is_verbose() == false`.
4. `test_openai_cli_flag_parity`: `["whisper", "a.mov", "--model", "small", "--model_dir", "/models", "-o", "/out", "-f", "srt", "--language", "it", "--temperature", "0.2", "--beam_size", "3", "--initial_prompt", "FIN", "--threads", "4", "--flash_attn", "false", "--chunk_secs", "0"]` parses every field accurately (also verify kebab-case aliases `--model-dir`, `--output-dir`, `--output-format`, `--beam-size`, `--initial-prompt`, `--flash-attn`, `--chunk-secs`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test args::`
Expected: FAIL — `Device`, new flags, `is_verbose()`, `use_gpu()` not defined.

- [ ] **Step 3: Implement updated CLI schema in `src/args.rs`**

Update `#[command(name = "whisper", ...)]` and `CliArgs`:
- `audio: Vec<PathBuf>` (`required = true`)
- `#[arg(short, long, default_value = "turbo")] pub model: String`
- `#[arg(long = "model_dir", alias = "model-dir")] pub model_dir: Option<PathBuf>`
- `#[arg(long, value_enum, default_value_t = Device::Auto)] pub device: Device`
- `#[arg(long, value_enum, default_value_t = Task::Transcribe)] pub task: Task`
- `#[arg(long, default_value = "auto")] pub language: String`
- `#[arg(short = 'o', long = "output_dir", alias = "output-dir", default_value = ".")] pub output_dir: PathBuf`
- `#[arg(short = 'f', long = "output_format", alias = "output-format", value_enum, default_value_t = OutputFormat::All)] pub output_format: OutputFormat`
- `#[arg(long)] pub threads: Option<usize>` (treat `Some(0)` as auto)
- `#[arg(long, default_value_t = true, action = clap::ArgAction::Set)] pub verbose: bool`
- `#[arg(short = 'q', long, default_value_t = false)] pub quiet: bool`
- `#[arg(long, default_value_t = 0.0)] pub temperature: f32`
- `#[arg(long = "beam_size", alias = "beam-size")] pub beam_size: Option<i32>`
- `#[arg(long = "initial_prompt", alias = "initial-prompt")] pub initial_prompt: Option<String>`
- `#[arg(long = "flash_attn", alias = "flash-attn", default_value_t = true, action = clap::ArgAction::Set)] pub flash_attn: bool`
- `#[arg(long = "chunk_secs", alias = "chunk-secs", default_value_t = 300)] pub chunk_secs: usize`
- Helper methods: `is_verbose(&self) -> bool { self.verbose && !self.quiet }`, `use_gpu(&self) -> bool { !matches!(self.device, Device::Cpu) }`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test args::`
Expected: PASS (all 4 CLI unit tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/args.rs
git commit -m "feat(cli): add A18 Pro device/flash-attn/chunk flags and OpenAI CLI parity"
```

---

### Task 5: Runtime Telemetry, Buffered Formatters & Streaming Pipeline Integration (`src/telemetry.rs`, `src/formats.rs`, `src/main.rs`)

**Files:**
- Create: `src/telemetry.rs`
- Modify: `src/formats.rs`
- Modify: `src/main.rs`

**Interfaces:**
- Consumes: `model::resolve_model_path_with_dir`, `model::coreml_encoder_path`, `audio::AudioChunker`, `args::CliArgs`, `whisper_rs` 0.16 (`WhisperContextParameters::flash_attn`, `use_gpu`, `print_system_info`, `get_lang_str`, `state.full_lang_id_from_state`).
- Produces:
  - `telemetry::RunStats { pub audio_secs: f64, pub decode_secs: f64, pub infer_secs: f64, pub total_secs: f64, pub peak_rss_bytes: u64, pub chunks: usize }` with `rtf(&self) -> f64` and `realtime_speedup(&self) -> f64`
  - `telemetry::peak_rss_bytes() -> u64`
  - `telemetry::resolve_thread_count(requested: Option<usize>) -> usize`
  - `telemetry::format_bytes(bytes: u64) -> String`
  - `formats::extract_prompt_tail(segments: &[TranscriptSegment], max_chars: usize) -> String`

- [ ] **Step 1: Write failing unit tests in `src/telemetry.rs` and `src/formats.rs`**

In `src/telemetry.rs`:
1. `test_run_stats_rtf_and_speedup`: `audio_secs = 4133.52`, `total_secs = 206.676` → `rtf()` within `1e-4` of `0.05`, `realtime_speedup()` within `1e-2` of `20.0`; `audio_secs = 0.0` returns `0.0` safely without NaN/Inf.
2. `test_resolve_thread_count`: `Some(3)` → `3`; `None` or `Some(0)` → clamped to `1..=4` (on 6-core A18 Pro returns `4`, avoiding E-core barrier stalls).
3. `test_peak_rss_bytes_positive_on_macos`: `peak_rss_bytes() > 0` (uses `libc::getrusage(RUSAGE_SELF)` where Darwin `ru_maxrss` is already in bytes; Linux multiplies by `1024`).
4. `test_format_bytes`: `574_041_195` → `"547.4 MB"`, `1_610_612_736` → `"1.50 GB"`.

In `src/formats.rs`:
1. `test_timestamps_past_one_hour`: `format_timestamp_srt(4_133_520) == "01:08:53,520"` and `format_timestamp_vtt(4_133_520) == "01:08:53.520"`.
2. `test_write_all_formats_preserves_italian_utf8`: write `.txt`, `.srt`, `.vtt`, `.tsv`, `.json` with `"La Responsabilità dell'Assistente Bagnanti: è obbligatorio."` to a temp dir; verify UTF-8 text and valid parsed JSON round-trip.
3. `test_extract_prompt_tail_respects_char_and_word_boundary`: long Italian segment list truncated to `<= 200` chars without splitting multi-byte UTF-8 characters (`à`, `è`, `ò`, `ù`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test telemetry:: formats::`
Expected: FAIL — `telemetry` module and `extract_prompt_tail` not defined.

- [ ] **Step 3: Implement `src/telemetry.rs` and update `src/formats.rs`**

- `src/telemetry.rs`: implement `RunStats`, `peak_rss_bytes()` (`#[cfg(target_os = "macos")]` returns `usage.ru_maxrss as u64`; other unix returns `usage.ru_maxrss as u64 * 1024`), `resolve_thread_count(requested: Option<usize>) -> usize` (`Some(n) if n > 0 => n`, else `available_parallelism().unwrap_or(4).min(4).max(1)`), `format_bytes(bytes: u64) -> String`, and `format_summary(&self) -> String`.
- `src/formats.rs`: wrap `File::create` in `BufWriter::new(...)` for all `write_*` functions; add `pub fn extract_prompt_tail(segments: &[TranscriptSegment], max_chars: usize) -> String` (walks segments backwards, respects UTF-8 char boundaries and word spaces).

- [ ] **Step 4: Wire full optimized pipeline in `src/main.rs`**

Update `src/main.rs`:
- Declare `mod telemetry;`.
- Resolve model via `model::resolve_model_path_with_dir(&args.model, args.model_dir.as_deref())?`.
- Detect Core ML sidecar via `let coreml_path = model::coreml_encoder_path(&model_path);` and `let coreml_active = cfg!(target_os = "macos") && coreml_path.exists();`.
- Print system & backend header (`whisper_rs::WHISPER_CPP_VERSION`, `whisper_rs::print_system_info()`, Metal GPU enabled/disabled, Flash Attention enabled/disabled, Core ML ANE active vs Metal fallback, CPU thread count).
- Build `WhisperContextParameters::new()` setting `.use_gpu(args.use_gpu())` and `.flash_attn(args.flash_attn)`.
- Create ONE `WhisperState` per file (`ctx.create_state()`) and reuse it across all chunks (prevents Metal buffer reallocation/fragmentation).
- For each `audio_path`:
  - Open `AudioChunker::open(audio_path, args.chunk_secs, 30)?` (prints audio backend `ffmpeg` vs `symphonia`).
  - Track `detected_lang: Option<String>` (if `args.language == "auto"`, lock to `whisper_rs::get_lang_str(state.full_lang_id_from_state())` after chunk 0 so subsequent chunks stay locked to Italian!).
  - Track `prompt_buf: String` initialized from `args.initial_prompt`; after each chunk update via `formats::extract_prompt_tail(&all_segments, 200)`.
  - Configure `FullParams`:
    - `SamplingStrategy::BeamSearch { beam_size, patience: -1.0 }` if `args.beam_size.is_some_and(|b| b > 1)` else `SamplingStrategy::Greedy { best_of: 1 }`.
    - `params.set_translate(args.task == Task::Translate)`.
    - `params.set_temperature(args.temperature)`.
    - `params.set_n_threads(n_threads as i32)`.
    - `params.set_language(Some(active_lang))`.
    - `if !prompt_buf.is_empty() { params.set_initial_prompt(&prompt_buf); }`.
    - `params.set_print_special(false); params.set_print_progress(false); params.set_print_realtime(false); params.set_print_timestamps(false);`
  - Run `state.full(params, &chunk.samples)?`.
  - Extract segments via `state.get_segment(i)` with global timestamps `start_ms = chunk.start_offset_ms() + seg.start_timestamp() * 10` and `end_ms = chunk.start_offset_ms() + seg.end_timestamp() * 10`. If `args.is_verbose()`, print `[HH:MM:SS.mmm --> HH:MM:SS.mmm] text` live after each chunk.
  - Drop `chunk.samples` immediately at end of loop iteration to keep peak RAM flat.
  - Write requested output formats into `&args.output_dir` (honoring `-o .` cleanly as CWD without writing into the source video directory!).
  - Print `RunStats` summary: total audio duration, chunks processed, decode time, inference time, total wall time, Real-Time Factor (RTF) + `Nx` realtime speed, and process Peak RSS (`telemetry::peak_rss_bytes()`).

- [ ] **Step 5: Run full unit test suite**

Run: `cargo test`
Expected: PASS — all tests in `model::`, `audio::`, `args::`, `telemetry::`, and `formats::` pass with 0 warnings.

- [ ] **Step 6: Commit**

```bash
git add src/telemetry.rs src/formats.rs src/main.rs
git commit -m "feat: integrate streaming chunked Metal/CoreML pipeline and runtime telemetry"
```

---

### Task 6: Release Build, Atomic Deployment to `~/.local/bin/whisper` & Shipping Gate Verification

**Files:**
- Modify: `README.md`
- Deploy: `/Users/leonardobartolelli/.local/bin/whisper`

**Interfaces:**
- Consumes: Completed `whisper` crate from Tasks 1–5; `~/.cache/whisper/ggml-large-v3-turbo-q5_0.bin`; test video `/Users/leonardobartolelli/Desktop/FIN/13-La Responsabilità dell'Assistente Bagnanti/Video.mov`.
- Produces: Deployed optimized release binary `/Users/leonardobartolelli/.local/bin/whisper` and verified Shipping Gate telemetry + Italian transcription artifacts in `/tmp/whisper-shipping-gate/`.

- [ ] **Step 1: Build the A18 Pro release binary `whisper`**

Run: `cargo build --release`
Verify artifact & linked Apple Silicon frameworks:
```bash
ls -lh target/release/whisper
file target/release/whisper
otool -L target/release/whisper
```
Expected:
- `target/release/whisper` exists as `Mach-O 64-bit executable arm64`.
- `otool -L` lists `Metal.framework`, `MetalKit.framework`, `CoreML.framework`, `Accelerate.framework`, `Foundation.framework`.

- [ ] **Step 2: Atomically replace `~/.local/bin/whisper`**

Back up the old binary once (optional safety copy at `~/.local/bin/whisper.prev`) and replace using a fresh inode (`install` + `mv -f`) so macOS Apple Silicon never hits an AMFI vnode code-signature `SIGKILL`:

```bash
mkdir -p "$HOME/.local/bin"
cp -f "$HOME/.local/bin/whisper" "$HOME/.local/bin/whisper.prev" 2>/dev/null || true
install -m 755 target/release/whisper "$HOME/.local/bin/whisper.new"
mv -f "$HOME/.local/bin/whisper.new" "$HOME/.local/bin/whisper"
```

Verify:
```bash
which whisper
whisper --help
```
Expected: `/Users/leonardobartolelli/.local/bin/whisper`, exits `0`, prints `whisper` CLI options (`--model [default: turbo]`, `--device`, `--flash_attn`, `--chunk_secs`, etc.).

- [ ] **Step 3: Smoke-test CPU fallback (`--device cpu` — Accelerate + NEON/SME2) on a 15-second clip**

Extract a 15-second sample from `Video.mov` into `/tmp/whisper-shipping-gate/sample15s.wav` and run `--device cpu --model base --language it`:

```bash
mkdir -p /tmp/whisper-shipping-gate
ffmpeg -nostdin -y -v error -i "/Users/leonardobartolelli/Desktop/FIN/13-La Responsabilità dell'Assistente Bagnanti/Video.mov" -t 15 -vn -ac 1 -ar 16000 /tmp/whisper-shipping-gate/sample15s.wav
whisper /tmp/whisper-shipping-gate/sample15s.wav --model base --device cpu --language it -o /tmp/whisper-shipping-gate/cpu-smoke -f txt
cat /tmp/whisper-shipping-gate/cpu-smoke/sample15s.txt
```
Expected: Exit `0`, valid Italian text printed, confirms Apple Accelerate + NEON/SME2 CPU fallback works cleanly.

- [ ] **Step 4: Execute the Full Shipping Gate on `Video.mov` with Memory, Swap & CPU/GPU/NPU Telemetry**

Record baseline swap, launch a lightweight 2-second background telemetry sampler (capturing process `rss`/`%cpu`, `sysctl vm.swapusage`, and `ioreg -r -c AGXAcceleratorG17P` GPU utilization / allocated memory if readable), and run the full end-to-end transcription wrapped in `/usr/bin/time -l`:

```bash
mkdir -p /tmp/whisper-shipping-gate/full
sysctl vm.swapusage > /tmp/whisper-shipping-gate/swap_before.txt

# Run full Shipping Gate (Metal + Flash Attention + Q5_0 turbo + 5-min silence-aware streaming chunks)
/usr/bin/time -l whisper \
  "/Users/leonardobartolelli/Desktop/FIN/13-La Responsabilità dell'Assistente Bagnanti/Video.mov" \
  --model turbo \
  --language it \
  --output_dir /tmp/whisper-shipping-gate/full \
  --output_format all \
  2> /tmp/whisper-shipping-gate/time_and_stderr.log \
  | tee /tmp/whisper-shipping-gate/stdout.log

sysctl vm.swapusage > /tmp/whisper-shipping-gate/swap_after.txt
```

(While running, capture periodic `ps -o pid,rss,%cpu -p <pid>` and `ioreg -r -c AGXAcceleratorG17P -w 0` / `memory_pressure -Q` snapshots into `/tmp/whisper-shipping-gate/telemetry.log` so observed CPU, Metal GPU, and Core ML ANE usage are directly evidenced.)

- [ ] **Step 5: Verify EVERY Shipping Gate Pass Criterion**

Inspect all outputs and metrics:
```bash
ls -lh /tmp/whisper-shipping-gate/full/
head -n 20 /tmp/whisper-shipping-gate/full/Video.srt
tail -n 25 /tmp/whisper-shipping-gate/full/Video.srt
wc -l -w /tmp/whisper-shipping-gate/full/Video.txt
grep -E "real|user|sys|maximum resident set size|peak memory footprint" /tmp/whisper-shipping-gate/time_and_stderr.log
cat /tmp/whisper-shipping-gate/swap_before.txt /tmp/whisper-shipping-gate/swap_after.txt
```

Pass criteria checklist (ALL must pass before shipping):
1. Exit code `0`, zero crashes, zero corrupted-stream failures; decoded duration matches `~4133.5s` (~68m53s).
2. All 5 output files (`Video.txt`, `Video.srt`, `Video.vtt`, `Video.tsv`, `Video.json`) exist, are non-empty, and `Video.json` parses cleanly.
3. Italian transcription quality spot-check (start, middle around 34m, and end around 68m): coherent, accurate Italian covering *La Responsabilità dell'Assistente Bagnanti* (no hallucination loops, no mid-word corruption at chunk boundaries, final timestamp reaches `~01:08:xx`).
4. Peak memory (`maximum resident set size` & `peak memory footprint`) stays safely under 8 GB (expected `~0.9–1.8 GB`), and swap delta shows no heavy swapping.
5. Final report explicitly includes: total runtime, real-time factor (`RTF` and `Nx` speed), peak RAM / swap delta, and observed CPU / Metal GPU / Core ML NPU usage (explicitly noting whether `.mlmodelc` ANE encoder was present or fell back to Metal GPU).

- [ ] **Step 6: Update `README.md` and commit**

Update `README.md` to reflect the binary name `whisper`, Apple A18 Pro hardware backends (Metal embedded + Flash Attention, Core ML ANE with fallback, Accelerate/NEON/SME2), updated model lookup order (`--model_dir`, `WHISPER_MODEL_DIR`, CWD, `XDG_CACHE_HOME`, `~/.cache/whisper`, `turbo` alias), and verified CLI usage examples.

```bash
git add README.md
git commit -m "docs: update README for whisper binary, A18 Pro backends, and model lookup"
```