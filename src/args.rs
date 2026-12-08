use clap::{Parser, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Task {
    Transcribe,
    Translate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    Txt,
    Vtt,
    Srt,
    Tsv,
    Json,
    All,
}

#[derive(Parser, Debug)]
#[command(
    name = "whisper-rs-cli",
    version = "0.1.0",
    about = "High-efficiency Whisper CLI in Rust (powered by whisper-rs / whisper.cpp)",
    long_about = "Replicates the OpenAI Whisper CLI in Rust with minimal memory footprint (100-300MB RAM), using GGUF/GGML weights."
)]
pub struct CliArgs {
    /// Path(s) to audio file(s) to transcribe or translate
    #[arg(required = true)]
    pub audio: Vec<PathBuf>,

    /// Model name (e.g. 'tiny', 'base', 'small', 'medium', 'large-v3') or path to ggml/gguf model file
    #[arg(short, long, default_value = "base")]
    pub model: String,

    /// Task to execute: transcribe or translate (audio to English text)
    #[arg(long, value_enum, default_value_t = Task::Transcribe)]
    pub task: Task,

    /// Language spoken in the audio. E.g. 'en', 'es', 'fr', 'auto' (default: auto-detect)
    #[arg(long, default_value = "auto")]
    pub language: String,

    /// Directory where the output transcription files will be written
    #[arg(short, long, default_value = ".")]
    pub output_dir: PathBuf,

    /// Format of the output file: txt, vtt, srt, tsv, json, or all
    #[arg(long, value_enum, default_value_t = OutputFormat::All)]
    pub output_format: OutputFormat,

    /// Number of CPU threads to use for inference
    #[arg(long)]
    pub threads: Option<usize>,

    /// Print timestamps and transcription in real-time to stdout
    #[arg(short, long, default_value_t = true)]
    pub verbose: bool,

    /// Sampling temperature (default: 0.0 for greedy decoding)
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,
}
