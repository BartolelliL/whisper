use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub id: usize,
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

impl TranscriptSegment {
    pub fn start_sec(&self) -> f64 {
        self.start_ms as f64 / 1000.0
    }

    pub fn end_sec(&self) -> f64 {
        self.end_ms as f64 / 1000.0
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct JsonOutput {
    text: String,
    segments: Vec<JsonSegment>,
}

#[derive(Debug, Serialize, Deserialize)]
struct JsonSegment {
    id: usize,
    start: f64,
    end: f64,
    text: String,
}

pub fn format_timestamp_srt(ms: i64) -> String {
    let hours = ms / 3_600_000;
    let mins = (ms % 3_600_000) / 60_000;
    let secs = (ms % 60_000) / 1000;
    let millis = ms % 1000;
    format!("{:02}:{:02}:{:02},{:03}", hours, mins, secs, millis)
}

pub fn format_timestamp_vtt(ms: i64) -> String {
    let hours = ms / 3_600_000;
    let mins = (ms % 3_600_000) / 60_000;
    let secs = (ms % 60_000) / 1000;
    let millis = ms % 1000;
    format!("{:02}:{:02}:{:02}.{:03}", hours, mins, secs, millis)
}

pub fn write_txt(path: &Path, segments: &[TranscriptSegment]) -> Result<()> {
    let mut file = File::create(path)?;
    for seg in segments {
        writeln!(file, "{}", seg.text.trim())?;
    }
    Ok(())
}

pub fn write_srt(path: &Path, segments: &[TranscriptSegment]) -> Result<()> {
    let mut file = File::create(path)?;
    for (i, seg) in segments.iter().enumerate() {
        writeln!(file, "{}", i + 1)?;
        writeln!(
            file,
            "{} --> {}",
            format_timestamp_srt(seg.start_ms),
            format_timestamp_srt(seg.end_ms)
        )?;
        writeln!(file, "{}\n", seg.text.trim())?;
    }
    Ok(())
}

pub fn write_vtt(path: &Path, segments: &[TranscriptSegment]) -> Result<()> {
    let mut file = File::create(path)?;
    writeln!(file, "WEBVTT\n")?;
    for seg in segments {
        writeln!(
            file,
            "{} --> {}",
            format_timestamp_vtt(seg.start_ms),
            format_timestamp_vtt(seg.end_ms)
        )?;
        writeln!(file, "{}\n", seg.text.trim())?;
    }
    Ok(())
}

pub fn write_tsv(path: &Path, segments: &[TranscriptSegment]) -> Result<()> {
    let mut file = File::create(path)?;
    writeln!(file, "start\tend\ttext")?;
    for seg in segments {
        writeln!(file, "{}\t{}\t{}", seg.start_ms, seg.end_ms, seg.text.trim())?;
    }
    Ok(())
}

pub fn write_json(path: &Path, segments: &[TranscriptSegment]) -> Result<()> {
    let full_text = segments
        .iter()
        .map(|s| s.text.trim())
        .collect::<Vec<_>>()
        .join(" ");

    let json_segments = segments
        .iter()
        .map(|s| JsonSegment {
            id: s.id,
            start: s.start_sec(),
            end: s.end_sec(),
            text: s.text.trim().to_string(),
        })
        .collect();

    let output = JsonOutput {
        text: full_text,
        segments: json_segments,
    };

    let file = File::create(path)?;
    serde_json::to_writer_pretty(file, &output)?;
    Ok(())
}
