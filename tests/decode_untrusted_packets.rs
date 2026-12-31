//! `OpusDecoder::decode` reads bytes chosen by whoever supplies the packet, so
//! every packet it is handed is treated as adversarial: it either decodes or
//! comes back as an `Err`, and it never takes the process with it.

use std::panic::{catch_unwind, AssertUnwindSafe};

use opus_rs::OpusDecoder;

/// Deterministic byte source, so the corpus below is the same corpus on every
/// machine and every run.
struct Xorshift64(u64);

impl Xorshift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| (self.next_u64() >> 24) as u8).collect()
    }
}

/// How a corpus of packets came out the far side of the decoder.
#[derive(Default, Debug)]
struct Split {
    decoded: usize,
    errored: usize,
    panicked: usize,
}

const SAMPLE_RATE: i32 = 48_000;
const FRAME: usize = 960; // 20 ms at 48 kHz, the size every caller in this workspace asks for

/// Every rate `OpusDecoder::new` opens at. A frame's duration is spelled in the
/// packet, so the samples it lands on follow from the decoder's rate — a 20 ms
/// frame is 960 samples at 48 kHz and 320 at 16 kHz — and each rate lays a
/// packet out differently enough to be its own corpus.
const RATES: [i32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];

/// Run one packet through a fresh decoder and say which of the three things
/// happened. A panic is caught here so the whole corpus can be measured in one
/// process instead of one packet per process.
fn feed_at(rate: i32, channels: usize, packet: &[u8], split: &mut Split) {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let mut dec = OpusDecoder::new(rate, channels).expect("decoder init");
        let mut out = vec![0f32; FRAME * channels];
        dec.decode(packet, FRAME, &mut out).is_ok()
    }));
    match outcome {
        Ok(true) => split.decoded += 1,
        Ok(false) => split.errored += 1,
        Err(_) => split.panicked += 1,
    }
}

fn feed(channels: usize, packet: &[u8], split: &mut Split) {
    feed_at(SAMPLE_RATE, channels, packet, split)
}

/// The corpus from the report: 20000 random packets, a fresh decoder each, at
/// `rate` in mono and in stereo.
fn random_corpus_at(rate: i32) -> Split {
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));

    let mut rng = Xorshift64(0x9458_0BADC0DE_u64);
    let mut split = Split::default();
    for i in 0..20_000usize {
        let len = 1 + rng.below(400);
        let packet = rng.bytes(len);
        let channels = if i % 2 == 0 { 1 } else { 2 };
        feed_at(rate, channels, &packet, &mut split);
    }

    std::panic::set_hook(quiet);
    split
}

fn random_corpus() -> Split {
    random_corpus_at(SAMPLE_RATE)
}

/// The packet named in the report, kept by value so the guard cannot drift with
/// a seed.
fn named_packet() -> Vec<u8> {
    const B64: &str = "PjO2qd8Ih1lvdipuYM7xCVYW5/P4vexvqpAcUZvtdk4AOLuTn4uVmZCz+jhBWND7uXzStR8os1J7Y4PxvGRPMPsKDcf/ibhYAma4h7Snhkd+RI51CeJVqP/B3EgS9EXePNG1rEapen+MuW7BAGGc022VI5r/kllZAdMxv+ZE3kKMtrmsvZNi9PfUI09uMJuIUJeZjkjgRkxHwIi+gPyk";
    base64_decode(B64)
}

fn base64_decode(s: &str) -> Vec<u8> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    let mut out = Vec::new();
    for c in s.bytes() {
        if c == b'=' {
            break;
        }
        let v = ALPHABET
            .iter()
            .position(|&a| a == c)
            .expect("base64 alphabet") as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

#[test]
fn a_corpus_of_untrusted_packets_decodes_or_errors() {
    let split = random_corpus();
    println!(
        "corpus: decoded {} errored {} panicked {}",
        split.decoded, split.errored, split.panicked
    );
    assert_eq!(
        split.panicked, 0,
        "{} of 20000 untrusted packets took the process down instead of returning an Err \
         (decoded {}, errored {})",
        split.panicked, split.decoded, split.errored
    );
    assert_eq!(
        split.decoded + split.errored + split.panicked,
        20_000,
        "every packet in the corpus is accounted for"
    );
}

#[test]
fn the_corpus_decodes_or_errors_at_every_rate_the_decoder_opens_at() {
    let mut worst = Vec::new();
    for rate in RATES {
        let split = random_corpus_at(rate);
        println!(
            "corpus at {rate} Hz: decoded {} errored {} panicked {}",
            split.decoded, split.errored, split.panicked
        );
        if split.panicked > 0 {
            worst.push(format!(
                "{rate} Hz: {} of 20000 took the process down (decoded {}, errored {})",
                split.panicked, split.decoded, split.errored
            ));
        }
    }
    assert!(worst.is_empty(), "\n{}", worst.join("\n"));
}

/// Every value the TOC byte can take, so the mode, bandwidth, frame duration
/// and frame-count code a packet declares are each swept in full rather than
/// sampled by whatever a random corpus happened to land on.
#[test]
fn every_toc_configuration_decodes_or_errors() {
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut split = Split::default();
    for rate in RATES {
        for channels in [1usize, 2] {
            let mut rng = Xorshift64(0x0C7E_7EC0_1234_5678_u64);
            for toc in 0u16..=255 {
                for _ in 0..40 {
                    let len = 1 + rng.below(300);
                    let mut packet = rng.bytes(len);
                    packet[0] = toc as u8;
                    feed_at(rate, channels, &packet, &mut split);
                }
            }
        }
    }
    std::panic::set_hook(quiet);
    println!(
        "toc sweep: decoded {} errored {} panicked {}",
        split.decoded, split.errored, split.panicked
    );
    assert_eq!(
        split.panicked, 0,
        "{} packets took the process down instead of returning an Err \
         (decoded {}, errored {})",
        split.panicked, split.decoded, split.errored
    );
}

/// One decoder over a long run, so the state a packet leaves behind — the
/// previous mode, the internal rate the resampler was set up for — is what the
/// next packet is decoded against.
#[test]
fn one_decoder_survives_a_long_run_of_untrusted_packets() {
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut down = Vec::new();
    for rate in RATES {
        for channels in [1usize, 2] {
            let mut rng = Xorshift64(0x1EAD_BEEF_0F0F_u64);
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                let mut dec = OpusDecoder::new(rate, channels).expect("decoder init");
                let mut out = vec![0f32; FRAME * channels];
                for _ in 0..20_000usize {
                    let len = 1 + rng.below(300);
                    let packet = rng.bytes(len);
                    let _ = dec.decode(&packet, FRAME, &mut out);
                }
            }));
            if outcome.is_err() {
                down.push(format!("{rate} Hz, {channels} channel(s)"));
            }
        }
    }
    std::panic::set_hook(quiet);
    assert!(
        down.is_empty(),
        "a run of untrusted packets took one decoder down at {}",
        down.join("; ")
    );
}

#[test]
fn the_named_packet_decodes_or_errors() {
    let packet = named_packet();
    assert_eq!(packet.len(), 159, "the packet from the report is 159 bytes");
    for channels in [1usize, 2] {
        let mut split = Split::default();
        let quiet = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        feed(channels, &packet, &mut split);
        std::panic::set_hook(quiet);
        assert_eq!(
            split.panicked, 0,
            "the packet from the report took the process down at {channels} channel(s)"
        );
    }
}
