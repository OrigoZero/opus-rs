//! Variable bitrate on the CELT path and in hybrid mode: with
//! `use_cbr = false` a CELT frame sizes itself to what its content asks for
//! around the bitrate's target, so packet sizes vary from frame to frame, and
//! a hybrid frame's CELT layer keeps its share of the packet beside SILK's;
//! with `use_cbr = true` every CELT-only packet is the same size. Every
//! stream decodes back to the signal it was made from.

use opus_rs::{Application, FrameLayers, OpusDecoder, OpusEncoder};

const SAMPLE_RATE: i32 = 48_000;
/// 20 ms at 48 kHz, the frame the engine's soundClip encoder uses.
const FRAME: usize = 960;
/// The tone above SILK's 8 kHz band: inside CELT's band 17 (8 to 9.6 kHz),
/// the first band a hybrid frame's CELT layer codes. At 16 kb/s mono libopus
/// 1.5 keeps a 9 kHz tone's waveform (NCC 0.93) and loses a 10.5 or 12 kHz
/// one (0.02 to 0.06), and so does this encoder.
const HIGH_HZ: f32 = 9_000.0;
/// The band around `HIGH_HZ` a comparison of the CELT layer reads.
const HIGH_BAND: (f64, f64) = (8_200.0, 9_800.0);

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

/// `frames` frames of interleaved audio, `channels` wide: a steady tone on
/// each channel (220 Hz and 330 Hz), with broadband noise over it on every
/// frame `noisy(frame)` names, and `high` of a `HIGH_HZ` tone on every
/// channel throughout.
fn signal(channels: usize, frames: usize, high: f32, noisy: impl Fn(usize) -> bool) -> Vec<f32> {
    let mut noise = Noise(0x2545_f491_4f6c_dd1d);
    let total = FRAME * frames;
    let mut out = Vec::with_capacity(total * channels);
    for i in 0..total {
        let t = i as f32 / SAMPLE_RATE as f32;
        let frame = i / FRAME;
        let hf = high * (2.0 * std::f32::consts::PI * HIGH_HZ * t).sin();
        for ch in 0..channels {
            let freq = if ch == 0 { 220.0 } else { 330.0 };
            let mut s = 0.3 * (2.0 * std::f32::consts::PI * freq * t).sin() + hf;
            if noisy(frame) {
                s += 0.4 * noise.next();
            }
            out.push(s);
        }
    }
    out
}

/// Encode `pcm` in 20 ms frames the way the engine's soundClip encoder does
/// (audio application, complexity 0), returning every packet with how its
/// payload divided between the SILK and CELT layers.
fn encode(pcm: &[f32], channels: usize, bitrate: i32, use_cbr: bool) -> Vec<(Vec<u8>, FrameLayers)> {
    let mut enc = OpusEncoder::new(SAMPLE_RATE, channels, Application::Audio)
        .expect("the encoder opens");
    enc.bitrate_bps = bitrate;
    enc.use_cbr = use_cbr;
    enc.complexity = 0;
    let mut packet = vec![0u8; 4000];
    pcm.chunks(FRAME * channels)
        .map(|frame| {
            let n = enc.encode(frame, FRAME, &mut packet).expect("the frame encodes");
            (packet[..n].to_vec(), enc.last_frame_layers())
        })
        .collect()
}

/// Decode every packet, each to one finite frame, returning the interleaved
/// signal.
fn decode(packets: &[(Vec<u8>, FrameLayers)], channels: usize) -> Vec<f32> {
    let mut dec = OpusDecoder::new(SAMPLE_RATE, channels).expect("the decoder opens");
    let mut frame = vec![0f32; FRAME * channels];
    let mut out = Vec::with_capacity(packets.len() * FRAME * channels);
    for (i, (p, _)) in packets.iter().enumerate() {
        let n = dec
            .decode(p, FRAME, &mut frame)
            .unwrap_or_else(|e| panic!("packet {i} decodes: {e}"));
        assert_eq!(n, FRAME, "packet {i} decodes to one frame");
        assert!(frame.iter().all(|s| s.is_finite()), "packet {i} decodes to finite samples");
        out.extend_from_slice(&frame);
    }
    out
}

/// One channel of an interleaved signal, from `skip` frames in.
fn channel(pcm: &[f32], channels: usize, ch: usize, skip: usize) -> Vec<f32> {
    pcm.iter().skip(skip * FRAME * channels + ch).step_by(channels).copied().collect()
}

/// The normalised cross-correlation of `decoded` against `source`, at the
/// codec delay (searched over the first `max_lag` samples) that aligns them
/// best. 1 is the same waveform; a decoder out of step with its encoder reads
/// near 0.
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

/// The energy a signal carries between `lo_hz` and `hi_hz`, summed over its
/// 20 ms frames with a DFT of each — the band only one layer of a hybrid
/// frame codes.
fn band_energy(x: &[f32], lo_hz: usize, hi_hz: usize) -> f64 {
    let bin_hz = SAMPLE_RATE as usize / FRAME;
    let mut total = 0f64;
    for frame in x.chunks_exact(FRAME) {
        for k in (lo_hz / bin_hz)..(hi_hz / bin_hz) {
            let (mut re, mut im) = (0f64, 0f64);
            for (n, &s) in frame.iter().enumerate() {
                let w = 2.0 * std::f64::consts::PI * (k * n) as f64 / FRAME as f64;
                re += f64::from(s) * w.cos();
                im -= f64::from(s) * w.sin();
            }
            total += re * re + im * im;
        }
    }
    total
}

/// `x` filtered to the band between `lo_hz` and `hi_hz`: a 255-tap
/// Blackman-windowed sinc band-pass, so two signals filtered alike keep their
/// relative timing and can be compared sample by sample.
fn band_pass(x: &[f32], lo_hz: f64, hi_hz: f64) -> Vec<f32> {
    const TAPS: usize = 255;
    let half = (TAPS / 2) as f64;
    let fs = f64::from(SAMPLE_RATE);
    let taps: Vec<f64> = (0..TAPS)
        .map(|n| {
            let m = n as f64 - half;
            let lowpass = |fc: f64| {
                if m == 0.0 {
                    2.0 * fc / fs
                } else {
                    (2.0 * std::f64::consts::PI * fc / fs * m).sin() / (std::f64::consts::PI * m)
                }
            };
            let phase = 2.0 * std::f64::consts::PI * n as f64 / (TAPS - 1) as f64;
            let window = 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos();
            (lowpass(hi_hz) - lowpass(lo_hz)) * window
        })
        .collect();
    (0..x.len())
        .map(|i| {
            let mut acc = 0f64;
            for (k, &t) in taps.iter().enumerate() {
                if let Some(&s) = i.checked_sub(k).and_then(|j| x.get(j)) {
                    acc += t * f64::from(s);
                }
            }
            acc as f32
        })
        .collect()
}

/// Every packet's TOC config lies in `configs`: 12..=15 is hybrid, 16..=31 is
/// CELT-only.
fn all_configs_in(packets: &[(Vec<u8>, FrameLayers)], configs: std::ops::RangeInclusive<u8>) -> bool {
    packets.iter().all(|(p, _)| configs.contains(&(p[0] >> 3)))
}

fn sizes(packets: &[(Vec<u8>, FrameLayers)]) -> Vec<usize> {
    packets.iter().map(|(p, _)| p.len()).collect()
}

#[test]
fn constant_bitrate_packets_on_the_celt_path_are_all_one_size() {
    let pcm = signal(2, 50, 0.0, |f| (15..30).contains(&f));
    let packets = encode(&pcm, 2, 96_000, true);
    assert!(all_configs_in(&packets, 16..=31), "the stream is on the CELT path");
    let sizes = sizes(&packets);
    // 96 kb/s over 20 ms is 240 bytes.
    assert!(sizes.iter().all(|&s| s == 240), "every CBR packet is 240 bytes; sizes: {sizes:?}");
    decode(&packets, 2);
}

/// CELT-only VBR: sizes vary with the content, the stream stays near its
/// rate, and it decodes back to the signal it was made from.
#[test]
fn variable_bitrate_packets_on_the_celt_path_vary_and_decode_to_the_source() {
    let pcm = signal(2, 50, 0.0, |f| (15..30).contains(&f));
    let packets = encode(&pcm, 2, 96_000, false);
    assert!(all_configs_in(&packets, 16..=31), "the stream is on the CELT path");
    let sizes = sizes(&packets);
    let mut distinct = sizes.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(distinct.len() > 3, "VBR packet sizes vary from frame to frame; sizes: {sizes:?}");
    let mean = sizes.iter().sum::<usize>() as f32 / sizes.len() as f32;
    assert!(
        (180.0..=300.0).contains(&mean),
        "the mean VBR packet stays near the 240-byte target, got {mean}; sizes: {sizes:?}"
    );
    assert!(sizes.iter().all(|&s| s <= 481), "sizes: {sizes:?}");

    // It decodes as closely to the source as the constant-bitrate stream of
    // the same signal does (the noisy frames hold both below 1).
    let decoded = decode(&packets, 2);
    let cbr_decoded = decode(&encode(&pcm, 2, 96_000, true), 2);
    for ch in 0..2 {
        let src = channel(&pcm, 2, ch, 2);
        let ncc = best_ncc(&src, &channel(&decoded, 2, ch, 2), 1200);
        let cbr_ncc = best_ncc(&src, &channel(&cbr_decoded, 2, ch, 2), 1200);
        assert!(
            ncc > 0.8 && ncc >= cbr_ncc - 0.03,
            "channel {ch} decodes to its source, NCC {ncc} (CBR {cbr_ncc})"
        );
    }
}

/// The frames under noise take more rate than the steady frames around them
/// whichever comes first, so a size that only drifts one way over the stream
/// cannot read as content.
#[test]
fn variable_bitrate_gives_noisy_frames_more_rate_in_either_order() {
    for (label, noisy) in [
        ("tone then noise", (25usize, 50usize)),
        ("noise then tone", (0, 25)),
    ] {
        let pcm = signal(2, 50, 0.0, |f| (noisy.0..noisy.1).contains(&f));
        let sizes = sizes(&encode(&pcm, 2, 96_000, false));
        let (mut noisy_sum, mut noisy_n, mut tone_sum, mut tone_n) = (0usize, 0usize, 0usize, 0usize);
        // The first frames of each segment ride the transition.
        for (f, &s) in sizes.iter().enumerate() {
            if f < 3 || (f >= 25 && f < 28) {
                continue;
            }
            if (noisy.0..noisy.1).contains(&f) {
                noisy_sum += s;
                noisy_n += 1;
            } else {
                tone_sum += s;
                tone_n += 1;
            }
        }
        let noisy_mean = noisy_sum as f32 / noisy_n as f32;
        let tone_mean = tone_sum as f32 / tone_n as f32;
        assert!(
            noisy_mean > tone_mean,
            "{label}: the noisy frames ({noisy_mean}) take more than the tones ({tone_mean}); sizes: {sizes:?}"
        );
    }
}

/// Hybrid VBR: below the CELT-only threshold a 48 kHz stream codes the band
/// up to 8 kHz with SILK and the band above it with CELT. Every frame's CELT
/// layer keeps a share of the packet beside SILK's, mono and stereo alike,
/// and every packet decodes.
#[test]
fn hybrid_variable_bitrate_keeps_the_celt_layer_every_frame() {
    for channels in [1usize, 2] {
        for bitrate in [12_000, 16_000] {
            let pcm = signal(channels, 60, 0.05, |f| (20..40).contains(&f));
            let packets = encode(&pcm, channels, bitrate, false);
            assert!(all_configs_in(&packets, 12..=15), "{channels} ch {bitrate}: the stream is hybrid");
            for (f, (_, layers)) in packets.iter().enumerate() {
                assert!(
                    layers.celt_bytes >= 4,
                    "{channels} ch {bitrate} frame {f}: the CELT layer keeps a share of the packet, got {layers:?}"
                );
            }
            decode(&packets, channels);
        }
    }
}

/// A mono hybrid VBR stream decodes to the signal it was made from: the
/// whole signal correlates with the source, and the `HIGH_HZ` tone only the
/// CELT layer carries comes back at its energy and correlates with the
/// source's tone sample by sample, at least as closely as the
/// constant-bitrate stream's does. A CELT layer the decoder reads out of step
/// with the encoder decodes that band to a waveform unrelated to the source's.
#[test]
fn hybrid_variable_bitrate_decodes_to_the_source() {
    let pcm = signal(1, 60, 0.05, |_| false);
    let packets = encode(&pcm, 1, 16_000, false);
    assert!(all_configs_in(&packets, 12..=15), "the stream is hybrid");
    let decoded = decode(&packets, 1);
    let src = channel(&pcm, 1, 0, 5);
    let dec = channel(&decoded, 1, 0, 5);
    let ncc = best_ncc(&src, &dec, 1200);
    assert!(ncc > 0.8, "the stream decodes to its source, NCC {ncc}");

    let (lo, hi) = HIGH_BAND;
    let ratio = band_energy(&dec, lo as usize, hi as usize) / band_energy(&src, lo as usize, hi as usize);
    assert!((0.25..=4.0).contains(&ratio), "the band CELT carries comes back, energy ratio {ratio}");
    let src_high = band_pass(&src, lo, hi);
    let high_ncc = best_ncc(&src_high, &band_pass(&dec, lo, hi), 1200);
    let cbr = channel(&decode(&encode(&pcm, 1, 16_000, true), 1), 1, 0, 5);
    let cbr_high_ncc = best_ncc(&src_high, &band_pass(&cbr, lo, hi), 1200);
    assert!(
        high_ncc > 0.8 && high_ncc >= cbr_high_ncc - 0.05,
        "the band CELT carries decodes to the source's waveform, NCC {high_ncc} (CBR {cbr_high_ncc})"
    );
}

/// The stereo form of the fidelity check above. A stereo hybrid stream,
/// constant or variable bitrate, decodes here to a signal that does not
/// correlate with its source (#14258); this case holds the
/// bound the fix restores.
#[test]
#[ignore = "stereo hybrid round trip decodes to a signal uncorrelated with its source; see #14258"]
fn hybrid_variable_bitrate_decodes_stereo_to_the_source() {
    let pcm = signal(2, 60, 0.05, |_| false);
    let packets = encode(&pcm, 2, 16_000, false);
    let decoded = decode(&packets, 2);
    for ch in 0..2 {
        let ncc = best_ncc(&channel(&pcm, 2, ch, 5), &channel(&decoded, 2, ch, 5), 1200);
        assert!(ncc > 0.8, "channel {ch} decodes to its source, NCC {ncc}");
    }
}

#[test]
fn a_cbr_and_a_vbr_stream_of_the_same_signal_differ() {
    let pcm = signal(2, 50, 0.0, |f| (15..30).contains(&f));
    let cbr: Vec<Vec<u8>> = encode(&pcm, 2, 96_000, true).into_iter().map(|(p, _)| p).collect();
    let vbr: Vec<Vec<u8>> = encode(&pcm, 2, 96_000, false).into_iter().map(|(p, _)| p).collect();
    assert_ne!(cbr, vbr);
}
