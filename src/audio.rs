use anyhow::{Context, Result};
use std::fs::File;
use std::path::Path;
use symphonia::core::audio::{AudioBufferRef, Signal};
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Reads an audio file (MP3, WAV, FLAC, AAC, MOV, etc.), decodes it on-the-fly,
/// converts to mono, and streams it into a 16 kHz f32 buffer.
///
/// Peak memory is strictly proportional to the 16 kHz output, avoiding intermediate
/// multi-hundred-megabyte raw sample buffers.
pub fn load_audio_as_16k_mono<P: AsRef<Path>>(path: P) -> Result<Vec<f32>> {
    let file = File::open(path.as_ref())
        .with_context(|| format!("Failed to open audio file: {:?}", path.as_ref()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.as_ref().extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }

    let format_opts = FormatOptions::default();
    let metadata_opts = MetadataOptions::default();

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &format_opts, &metadata_opts)
        .context("Unsupported or unreadable audio format")?;

    let mut format = probed.format;

    // Find the first supported audio track
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("No valid audio track found in file")?;

    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .unwrap_or(TARGET_SAMPLE_RATE);

    let dec_opts = DecoderOptions::default();
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &dec_opts)
        .context("Failed to initialize audio codec decoder")?;

    // Pre-allocate approximate 16 kHz capacity if track duration is known
    let mut output_16k: Vec<f32> = if let Some(n_frames) = track.codec_params.n_frames {
        let est_16k = ((n_frames as f64) * (TARGET_SAMPLE_RATE as f64) / (sample_rate as f64)) as usize;
        Vec::with_capacity(est_16k)
    } else {
        Vec::new()
    };

    let mut resampler = StreamResampler::new(sample_rate, TARGET_SAMPLE_RATE);
    let mut scratch_packet: Vec<f32> = Vec::with_capacity(4096);

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(ref err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => return Err(err).context("Error while reading audio packet"),
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                scratch_packet.clear();
                extract_packet_mono(&decoded, &mut scratch_packet);

                if sample_rate == TARGET_SAMPLE_RATE {
                    output_16k.extend_from_slice(&scratch_packet);
                } else {
                    resampler.process_chunk(&scratch_packet, &mut output_16k);
                }
            }
            Err(SymphoniaError::IoError(ref err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::DecodeError(msg)) => {
                eprintln!("Warning: skipping corrupted packet: {}", msg);
            }
            Err(err) => return Err(err).context("Fatal error decoding audio packet"),
        }
    }

    if output_16k.is_empty() {
        anyhow::bail!("Decoded 0 audio samples from file");
    }

    output_16k.shrink_to_fit();
    Ok(output_16k)
}

/// Averages multi-channel audio buffer into a temporary packet scratch buffer
fn extract_packet_mono(decoded: &AudioBufferRef, output: &mut Vec<f32>) {
    match decoded {
        AudioBufferRef::F32(buf) => {
            let num_channels = buf.spec().channels.count();
            let num_frames = buf.frames();
            for frame_idx in 0..num_frames {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += buf.chan(ch)[frame_idx];
                }
                output.push(sum / (num_channels as f32));
            }
        }
        AudioBufferRef::U8(buf) => {
            let num_channels = buf.spec().channels.count();
            for frame_idx in 0..buf.frames() {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    let val = (buf.chan(ch)[frame_idx] as f32 - 128.0) / 128.0;
                    sum += val;
                }
                output.push(sum / (num_channels as f32));
            }
        }
        AudioBufferRef::S16(buf) => {
            let num_channels = buf.spec().channels.count();
            for frame_idx in 0..buf.frames() {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    let val = buf.chan(ch)[frame_idx] as f32 / 32768.0;
                    sum += val;
                }
                output.push(sum / (num_channels as f32));
            }
        }
        AudioBufferRef::S24(buf) => {
            let num_channels = buf.spec().channels.count();
            for frame_idx in 0..buf.frames() {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    let val = buf.chan(ch)[frame_idx].0 as f32 / 8388608.0;
                    sum += val;
                }
                output.push(sum / (num_channels as f32));
            }
        }
        AudioBufferRef::S32(buf) => {
            let num_channels = buf.spec().channels.count();
            for frame_idx in 0..buf.frames() {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    let val = buf.chan(ch)[frame_idx] as f32 / 2147483648.0;
                    sum += val;
                }
                output.push(sum / (num_channels as f32));
            }
        }
        AudioBufferRef::F64(buf) => {
            let num_channels = buf.spec().channels.count();
            for frame_idx in 0..buf.frames() {
                let mut sum = 0.0f32;
                for ch in 0..num_channels {
                    sum += buf.chan(ch)[frame_idx] as f32;
                }
                output.push(sum / (num_channels as f32));
            }
        }
        _ => eprintln!("Warning: encountered unsupported sample format buffer"),
    }
}

/// Streaming cubic Hermite interpolation resampler.
/// Consumes small chunks of source samples and outputs target samples continuously
/// without buffering the whole file in RAM.
struct StreamResampler {
    ratio: f64,
    src_pos: f64,
    history: Vec<f32>,
}

impl StreamResampler {
    fn new(src_rate: u32, dst_rate: u32) -> Self {
        Self {
            ratio: src_rate as f64 / dst_rate as f64,
            src_pos: 0.0,
            history: Vec::with_capacity(8192),
        }
    }

    fn process_chunk(&mut self, chunk: &[f32], output: &mut Vec<f32>) {
        if chunk.is_empty() {
            return;
        }

        self.history.extend_from_slice(chunk);
        let hist_len = self.history.len();

        let get_sample = |hist: &[f32], idx: isize| -> f32 {
            if idx < 0 {
                hist[0]
            } else if (idx as usize) >= hist.len() {
                hist[hist.len() - 1]
            } else {
                hist[idx as usize]
            }
        };

        // We can interpolate as long as src_pos + 2 < hist_len
        while self.src_pos + 2.0 < (hist_len as f64) {
            let idx = self.src_pos.floor() as isize;
            let t = (self.src_pos - idx as f64) as f32;

            let p0 = get_sample(&self.history, idx - 1);
            let p1 = get_sample(&self.history, idx);
            let p2 = get_sample(&self.history, idx + 1);
            let p3 = get_sample(&self.history, idx + 2);

            let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
            let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
            let c = -0.5 * p0 + 0.5 * p2;
            let d = p1;

            let sample = a * t * t * t + b * t * t + c * t + d;
            output.push(sample.clamp(-1.0, 1.0));

            self.src_pos += self.ratio;
        }

        // Drain consumed samples while keeping a 2-sample tail for the next chunk
        let consumed = (self.src_pos.floor() as usize).saturating_sub(1);
        if consumed > 0 && consumed < self.history.len() {
            self.history.drain(0..consumed);
            self.src_pos -= consumed as f64;
        }
    }
}
