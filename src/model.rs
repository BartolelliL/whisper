use anyhow::{bail, Result};
use std::path::PathBuf;

const KNOWN_MODELS: &[&str] = &[
    "tiny", "tiny.en", "base", "base.en", "small", "small.en",
    "medium", "medium.en", "large-v1", "large-v2", "large-v3", 
    "large-v3-turbo", "large-v3-turbo-q5_0", "large-v3-q5_0"
];

/// Resolves a model argument into a valid local file path.
/// If a standard model name is provided, checks local directory and ~/.cache/whisper/
pub fn resolve_model_path(model_arg: &str) -> Result<PathBuf> {
    let direct_path = PathBuf::from(model_arg);
    if direct_path.exists() {
        return Ok(direct_path);
    }

    let model_name = model_arg.to_lowercase();
    let filename = if model_name.ends_with(".bin") || model_name.ends_with(".gguf") {
        model_name.clone()
    } else {
        format!("ggml-{}.bin", model_name)
    };

    // Check 1: Current working directory
    let local_file = PathBuf::from(&filename);
    if local_file.exists() {
        return Ok(local_file);
    }

    // Check 2: User cache directory (~/.cache/whisper/...)
    if let Some(home) = dirs_home() {
        let cache_file = home.join(".cache").join("whisper").join(&filename);
        if cache_file.exists() {
            return Ok(cache_file);
        }
    }

    let is_known = KNOWN_MODELS.iter().any(|&m| m == model_name);
    let download_url = format!(
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{}",
        filename
    );

    if is_known {
        bail!(
            "Model file '{}' not found locally.\n\
            Download it using:\n  curl -L -O {}\n\
            or place it in ~/.cache/whisper/{}",
            filename,
            download_url,
            filename
        );
    } else {
        bail!("Model path or name '{}' does not exist.", model_arg);
    }
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}
