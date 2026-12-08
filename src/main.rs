mod args;
mod audio;
mod formats;
mod model;

use anyhow::{Context, Result};
use args::{CliArgs, OutputFormat, Task};
use clap::Parser;
use formats::TranscriptSegment;
use std::fs;
use std::time::Instant;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters,
};

fn main() -> Result<()> {
    // Configure Metal shader path for Apple Silicon GPU acceleration
    if std::env::var("GGML_METAL_PATH_RESOURCES").is_err() {
        if let Some(home) = std::env::var_os("HOME").map(std::path::PathBuf::from) {
            let cache_metal = home.join(".cache").join("whisper");
            if cache_metal.join("ggml-metal.metal").exists() {
                std::env::set_var("GGML_METAL_PATH_RESOURCES", &cache_metal);
            }
        }
    }

    let args = CliArgs::parse();

    // 1. Resolve model file path
    let model_path = model::resolve_model_path(&args.model)
        .context("Failed to locate or resolve Whisper model")?;
    println!("Loading Whisper model from: {:?}", model_path);

    let start_load = Instant::now();
    let ctx = WhisperContext::new_with_params(
        model_path.to_str().context("Invalid model path string")?,
        WhisperContextParameters::default(),
    )
    .context("Failed to initialize Whisper context from model weights")?;
    println!("Model initialized in {:.2?}", start_load.elapsed());

    // Determine thread count
    let n_threads = args.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    });

    // 2. Process each audio file
    for audio_path in &args.audio {
        println!("\n==========================================");
        println!("Processing: {:?}", audio_path);
        println!("Task: {:?} | Language: {}", args.task, args.language);
        println!("==========================================");

        // Load & resample audio to 16 kHz mono f32
        let start_audio = Instant::now();
        let pcm_data = audio::load_audio_as_16k_mono(audio_path)
            .with_context(|| format!("Failed to read and decode audio file: {:?}", audio_path))?;
        println!(
            "Audio loaded: {:.2}s duration (decoded in {:.2?})",
            pcm_data.len() as f64 / 16000.0,
            start_audio.elapsed()
        );

        // Configure inference parameters
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_translate(args.task == Task::Translate);

        if args.language != "auto" {
            params.set_language(Some(&args.language));
        } else {
            params.set_language(Some("auto"));
        }

        params.set_n_threads(n_threads as i32);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(args.verbose);
        params.set_print_timestamps(args.verbose);

        // 3. Run inference
        let mut state = ctx.create_state().context("Failed to create inference state")?;
        let start_infer = Instant::now();
        state
            .full(params, &pcm_data)
            .context("Inference execution failed")?;

        println!("\nInference completed in {:.2?}", start_infer.elapsed());

        // 4. Extract generated segments
        let num_segments = state.full_n_segments().context("Failed to get segments")?;
        let mut segments: Vec<TranscriptSegment> = Vec::with_capacity(num_segments as usize);

        for i in 0..num_segments {
            let text = state
                .full_get_segment_text(i)
                .context("Failed to read segment text")?;
            let t0 = state
                .full_get_segment_t0(i)
                .context("Failed to read segment start timestamp")?;
            let t1 = state
                .full_get_segment_t1(i)
                .context("Failed to read segment end timestamp")?;

            // whisper.cpp timestamps are in centiseconds (10ms units)
            let start_ms = t0 * 10;
            let end_ms = t1 * 10;

            segments.push(TranscriptSegment {
                id: i as usize,
                start_ms,
                end_ms,
                text,
            });
        }

        // 5. Write outputs
        let stem = audio_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("transcript");

        let target_dir = if args.output_dir == std::path::Path::new(".") {
            audio_path.parent().unwrap_or(&args.output_dir)
        } else {
            &args.output_dir
        };

        // Ensure output directory exists
        fs::create_dir_all(target_dir).with_context(|| {
            format!("Failed to create output directory: {:?}", target_dir)
        })?;

        let should_write = |fmt: OutputFormat| {
            args.output_format == OutputFormat::All || args.output_format == fmt
        };

        if should_write(OutputFormat::Txt) {
            let p = target_dir.join(format!("{}.txt", stem));
            formats::write_txt(&p, &segments)?;
            println!("Saved: {:?}", p);
        }
        if should_write(OutputFormat::Srt) {
            let p = target_dir.join(format!("{}.srt", stem));
            formats::write_srt(&p, &segments)?;
            println!("Saved: {:?}", p);
        }
        if should_write(OutputFormat::Vtt) {
            let p = target_dir.join(format!("{}.vtt", stem));
            formats::write_vtt(&p, &segments)?;
            println!("Saved: {:?}", p);
        }
        if should_write(OutputFormat::Tsv) {
            let p = target_dir.join(format!("{}.tsv", stem));
            formats::write_tsv(&p, &segments)?;
            println!("Saved: {:?}", p);
        }
        if should_write(OutputFormat::Json) {
            let p = target_dir.join(format!("{}.json", stem));
            formats::write_json(&p, &segments)?;
            println!("Saved: {:?}", p);
        }
    }

    println!("\nAll tasks completed successfully.");
    Ok(())
}
