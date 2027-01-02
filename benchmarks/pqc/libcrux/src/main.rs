//! Times key generation, encapsulation and decapsulation of libcrux-ml-kem, for
//! benchmarks/pqc/run.sh. It prints the lines of benchmarks/pqc/ml_kem.vx, from the same inputs.
//! `portable` as the argument times the portable code. Without it, libcrux picks the code for
//! the CPU, as its README says: Neon on AArch64, and AVX2 on x86-64 when the CPU has it.
//!
//! Encapsulation and decapsulation check their keys first, as the other harnesses do. libcrux
//! leaves these checks to the caller.

use std::hint::black_box;
use std::time::Instant;

const INPUTS: &str = "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef263cb1eea988004b93103cfb0aeefd2a686e01fa4a58e8a3639ca8a1e3f9ae57e235b8cc873c23dc62b8d260169afa2f75ab916a58d974918835d25e6a435085b2";
const MIN_NS: u128 = 500_000_000;
const WARM_UP: usize = 200;
const BATCH: usize = 50;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn time(name: &str, set: &str, operation: &str, mut f: impl FnMut(usize) -> u8) -> u8 {
    let mut sink = 0u8;
    for i in 0..WARM_UP {
        sink ^= f(i);
    }
    let start = Instant::now();
    let mut runs = 0u64;
    let mut ns = 0u128;
    while ns < MIN_NS {
        for i in 0..BATCH {
            sink ^= black_box(f(i));
        }
        runs += BATCH as u64;
        ns = start.elapsed().as_nanos();
    }
    println!("{name} {set} {operation} {runs} {ns}");
    sink
}

macro_rules! time_set {
    ($name:expr, $set:expr, $k:path, $seed:expr, $m:expr) => {{
        use $k as k;
        let pair = k::generate_key_pair($seed);
        let (c, key) = k::encapsulate(pair.public_key(), $m);
        println!(
            "{} {} check {} {}",
            $name,
            $set,
            hex(&key),
            hex(&c.as_ref()[..16])
        );
        let mut sink = 0u8;
        sink ^= time($name, $set, "keygen", |i| {
            let new_pair = k::generate_key_pair(black_box($seed));
            new_pair.public_key().as_ref()[i % 32]
        });
        sink ^= time($name, $set, "encaps", |i| {
            assert!(k::validate_public_key(black_box(pair.public_key())));
            let (_c, key) = k::encapsulate(pair.public_key(), black_box($m));
            key[i % 32]
        });
        sink ^= time($name, $set, "decaps", |i| {
            assert!(k::validate_private_key(black_box(pair.private_key()), &c));
            let key = k::decapsulate(pair.private_key(), &c);
            key[i % 32]
        });
        sink
    }};
}

fn main() {
    let portable = std::env::args().nth(1).as_deref() == Some("portable");
    let bytes: Vec<u8> = (0..96)
        .map(|i| u8::from_str_radix(&INPUTS[2 * i..2 * i + 2], 16).unwrap())
        .collect();
    let seed: [u8; 64] = bytes[0..64].try_into().unwrap();
    let m: [u8; 32] = bytes[64..96].try_into().unwrap();
    let mut sink = 0u8;
    if portable {
        let name = "libcrux-portable";
        sink ^= time_set!(
            name,
            "ML-KEM-512",
            libcrux_ml_kem::mlkem512::portable,
            seed,
            m
        );
        sink ^= time_set!(
            name,
            "ML-KEM-768",
            libcrux_ml_kem::mlkem768::portable,
            seed,
            m
        );
        sink ^= time_set!(
            name,
            "ML-KEM-1024",
            libcrux_ml_kem::mlkem1024::portable,
            seed,
            m
        );
    } else {
        let name = "libcrux";
        sink ^= time_set!(name, "ML-KEM-512", libcrux_ml_kem::mlkem512, seed, m);
        sink ^= time_set!(name, "ML-KEM-768", libcrux_ml_kem::mlkem768, seed, m);
        sink ^= time_set!(name, "ML-KEM-1024", libcrux_ml_kem::mlkem1024, seed, m);
    }
    println!(
        "{} sink {sink}",
        if portable {
            "libcrux-portable"
        } else {
            "libcrux"
        }
    );
}
