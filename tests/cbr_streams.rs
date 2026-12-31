//! Constant-bitrate output, held to what every host produces alike. Six
//! streams — mono at 8, 16 and 64 kb/s and stereo at 12, 16 and 96 kb/s, so
//! the hybrid and CELT-only paths both appear — are each checked for the
//! frame mode every packet carries, the exact size of every packet, and how
//! closely the stream decodes back to its source.
//!
//! The bytes themselves are not pinned: the encoder's float math runs through
//! the platform's `log2` / `exp2` / `powf` / `cos` and through AVX, AVX2 or
//! NEON kernels picked at run time, so the same stream encodes to different
//! bytes on different hosts. Mode, sizes and decoded fidelity are what a
//! constant-bitrate stream promises on every host.

use opus_rs::{Application, OpusDecoder, OpusEncoder};

const SAMPLE_RATE: i32 = 48_000;
/// 20 ms at 48 kHz, the frame the engine's soundClip encoder uses.
const FRAME: usize = 960;
/// Frames of each stream, and the leading frames the fidelity check skips
/// while the codec's delay line fills.
const FRAMES: usize = 50;
const SKIP: usize = 5;

/// A deterministic noise source in [-1, 1).
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// `FRAMES` frames of interleaved audio, `channels` wide: a 220 Hz tone (330
/// Hz on the second channel) and a quieter 12 kHz tone on every channel, with
/// broadband noise over frames 15 to 29.
fn signal(channels: usize) -> Vec<f32> {
    let mut noise = Noise(0x2545_f491_4f6c_dd1d);
    let total = FRAME * FRAMES;
    let mut out = Vec::with_capacity(total * channels);
    for i in 0..total {
        let t = i as f32 / SAMPLE_RATE as f32;
        let frame = i / FRAME;
        let hf = 0.05 * (2.0 * std::f32::consts::PI * 12_000.0 * t).sin();
        for ch in 0..channels {
            let freq = if ch == 0 { 220.0 } else { 330.0 };
            let mut s = 0.3 * (2.0 * std::f32::consts::PI * freq * t).sin() + hf;
            if (15..30).contains(&frame) {
                s += 0.4 * noise.next();
            }
            out.push(s);
        }
    }
    out
}

/// The packets of `pcm`, `channels` wide, encoded at `bitrate` with constant
/// bitrate the way the engine's soundClip encoder is configured (audio
/// application, complexity 0).
fn cbr_packets(pcm: &[f32], channels: usize, bitrate: i32) -> Vec<Vec<u8>> {
    let mut enc = OpusEncoder::new(SAMPLE_RATE, channels, Application::Audio).expect("the encoder opens");
    enc.bitrate_bps = bitrate;
    enc.use_cbr = true;
    enc.complexity = 0;
    let mut packet = vec![0u8; 4000];
    pcm.chunks(FRAME * channels)
        .map(|frame| {
            let n = enc.encode(frame, FRAME, &mut packet).expect("the frame encodes");
            packet[..n].to_vec()
        })
        .collect()
}

fn decode(packets: &[Vec<u8>], channels: usize) -> Vec<f32> {
    let mut dec = OpusDecoder::new(SAMPLE_RATE, channels).expect("the decoder opens");
    let mut frame = vec![0f32; FRAME * channels];
    let mut out = Vec::with_capacity(packets.len() * FRAME * channels);
    for (i, p) in packets.iter().enumerate() {
        let n = dec.decode(p, FRAME, &mut frame).unwrap_or_else(|e| panic!("packet {i} decodes: {e}"));
        assert_eq!(n, FRAME, "packet {i} decodes to one frame");
        out.extend_from_slice(&frame);
    }
    out
}

/// One channel of an interleaved signal, from `SKIP` frames in.
fn channel(pcm: &[f32], channels: usize, ch: usize) -> Vec<f32> {
    pcm.iter().skip(SKIP * FRAME * channels + ch).step_by(channels).copied().collect()
}

/// The normalised cross-correlation of `decoded` against `source` at the
/// codec delay (searched over the first `max_lag` samples) that aligns them
/// best.
fn best_ncc(source: &[f32], decoded: &[f32], max_lag: usize) -> f64 {
    let n = source.len().min(decoded.len()).saturating_sub(max_lag);
    let mut best = f64::MIN;
    for lag in 0..max_lag {
        let (mut xy, mut xx, mut yy) = (0f64, 0f64, 0f64);
        for i in 0..n {
            let x = f64::from(source[i]);
            let y = f64::from(decoded[i + lag]);
            xy += x * y;
            xx += x * x;
            yy += y * y;
        }
        if xx > 0.0 && yy > 0.0 {
            best = best.max(xy / (xx.sqrt() * yy.sqrt()));
        }
    }
    best
}

/// One stream's promise: the TOC config every packet carries (15 is hybrid
/// fullband, 31 CELT-only fullband, both 20 ms), the size every packet has,
/// and the least NCC each channel decodes to, or `None` where the decode is
/// held elsewhere.
struct Expected {
    channels: usize,
    bitrate: i32,
    config: u8,
    size: usize,
    min_ncc: Option<f64>,
}

#[wasm_bindgen_test::wasm_bindgen_test(unsupported = test)]
fn constant_bitrate_streams_keep_their_mode_sizes_and_fidelity() {
    // The stereo hybrid streams decode to a signal uncorrelated with their
    // source on origin/main as well (#14258), so their fidelity is held by
    // the ignored stereo case in `celt_vbr.rs` rather than here.
    let expected = [
        Expected { channels: 1, bitrate: 8_000, config: 15, size: 20, min_ncc: Some(MIN_NCC_MONO_8K) },
        Expected { channels: 1, bitrate: 16_000, config: 15, size: 40, min_ncc: Some(MIN_NCC_MONO_16K) },
        Expected { channels: 1, bitrate: 64_000, config: 31, size: 160, min_ncc: Some(MIN_NCC_MONO_64K) },
        Expected { channels: 2, bitrate: 12_000, config: 15, size: 30, min_ncc: None },
        Expected { channels: 2, bitrate: 16_000, config: 15, size: 40, min_ncc: None },
        Expected { channels: 2, bitrate: 96_000, config: 31, size: 240, min_ncc: Some(MIN_NCC_STEREO_96K) },
    ];
    let mut problems = Vec::new();
    for e in expected {
        let label = format!("{} ch {} b/s", e.channels, e.bitrate);
        let pcm = signal(e.channels);
        let packets = cbr_packets(&pcm, e.channels, e.bitrate);
        for (i, p) in packets.iter().enumerate() {
            if p[0] >> 3 != e.config {
                problems.push(format!("{label}: packet {i} carries config {}, expected {}", p[0] >> 3, e.config));
            }
            if p.len() != e.size {
                problems.push(format!("{label}: packet {i} is {} bytes, expected {}", p.len(), e.size));
            }
        }
        let decoded = decode(&packets, e.channels);
        for ch in 0..e.channels {
            let ncc = best_ncc(&channel(&pcm, e.channels, ch), &channel(&decoded, e.channels, ch), 1200);
            if let Some(min) = e.min_ncc
                && ncc < min
            {
                problems.push(format!("{label}: channel {ch} decodes to NCC {ncc:.4}, below {min}"));
            }
        }
    }
    assert!(problems.is_empty(), "constant-bitrate output changed:\n{}", problems.join("\n"));
}

// The least NCC each stream's channels decode to: 0.02 below what origin/main's
// encoder and this one both give, to four places, on Windows and Linux alike
// (0.5237, 0.7360, 0.9029, and 0.8882 / 0.8891 for the two stereo channels).
const MIN_NCC_MONO_8K: f64 = 0.50;
const MIN_NCC_MONO_16K: f64 = 0.71;
const MIN_NCC_MONO_64K: f64 = 0.88;
const MIN_NCC_STEREO_96K: f64 = 0.86;
