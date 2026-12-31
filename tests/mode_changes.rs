//! A stream that changes coding mode decodes to the signal libopus decodes.
//!
//! `tests/data/<name>.packets` holds packets libopus 1.6.1 wrote at 48 kHz mono
//! while its mode was switched between SILK, hybrid and CELT, each behind its
//! length as a little-endian `u16`; `<name>.s16` is what its own decoder makes
//! of them.

use opus_rs::OpusDecoder;

fn packets(bytes: &[u8]) -> Vec<&[u8]> {
    let mut rest = bytes;
    let mut out = Vec::new();
    while let [a, b, tail @ ..] = rest {
        let (packet, after) = tail.split_at(usize::from(u16::from_le_bytes([*a, *b])));
        out.push(packet);
        rest = after;
    }
    out
}

/// The largest difference between the two decodes over each packet of `frame`
/// samples, beside the packet's configuration.
fn largest_differences(stream: &[u8], reference: &[u8], frame: usize) -> Vec<(u8, f32)> {
    let reference: Vec<f32> = reference
        .chunks_exact(2)
        .map(|s| f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0)
        .collect();
    let mut dec = OpusDecoder::new(48000, 1).unwrap();
    let mut out = vec![0.0f32; frame];
    packets(stream)
        .iter()
        .zip(reference.chunks_exact(frame))
        .map(|(packet, expected)| {
            out.fill(f32::NAN);
            assert_eq!(dec.decode(packet, frame, &mut out), Ok(frame));
            let apart = out.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, |m, d| if d <= m { m } else { d });
            (packet[0] >> 3, apart)
        })
        .collect()
}

#[test]
fn a_change_of_mode_decodes_as_libopus_decodes_it() {
    let apart = largest_differences(
        include_bytes!("data/mode_changes.packets"),
        include_bytes!("data/mode_changes.s16"),
        960,
    );
    assert_eq!(apart.len(), 32);
    assert!(apart.iter().all(|(_, d)| *d < 0.002), "{apart:?}");
}

#[test]
fn a_60_ms_packet_decodes_as_libopus_decodes_it() {
    let apart = largest_differences(
        include_bytes!("data/long_silk_frames.packets"),
        include_bytes!("data/long_silk_frames.s16"),
        2880,
    );
    assert_eq!(apart.len(), 7);
    assert!(apart.iter().all(|(_, d)| *d < 0.002), "{apart:?}");
}
