//! Deterministic randomness: the noise is a function of the seed only, so the
//! same seed gives the same sequence on each machine. This crate contains
//! A xoshiro256++ generator.

#[cfg(not(feature = "std"))]
use num_traits::Float;

/// A small, fast, deterministic generator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    state: [u64; 4],
    /// Box-Muller gives two normal deviates together; the second is stored here
    /// until read.
    spare: Option<u64>,
}

impl Rng {
    /// A generator seeded from one word.
    pub fn new(seed: u64) -> Self {
        // SplitMix64 expands one word into four. A small integer put directly
        // into the xoshiro state makes the first outputs correlated.
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };

        Self {
            state: [next(), next(), next(), next()],
            spare: None,
        }
    }

    /// Go to a different stream, with no overlap. This is the published
    /// xoshiro256 jump, equivalent to `2^128` calls.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180E_C6D3_3CFD_0ABA,
            0xD5A6_1266_F0C9_392C,
            0xA958_2618_E03F_C9AA,
            0x39AB_DC45_29B1_661C,
        ];

        let mut next = [0u64; 4];
        for word in JUMP {
            for bit in 0..64 {
                if word & (1u64 << bit) != 0 {
                    for (n, s) in next.iter_mut().zip(self.state.iter()) {
                        *n ^= *s;
                    }
                }
                self.next_u64();
            }
        }
        self.state = next;
        // The spare deviate is from the previous stream.
        self.spare = None;
    }

    fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// A uniform value in `[0, 1)`, from the top 53 bits. The xoshiro
    /// documentation identifies its lowest bits as the weakest.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A standard normal deviate. Box-Muller gives two together and the
    /// generator keeps the second, so the sequence does not change with the
    /// count of deviates in a step.
    pub fn normal(&mut self) -> f64 {
        if let Some(bits) = self.spare.take() {
            return f64::from_bits(bits);
        }

        // `uniform` can return zero, and `ln(0)` is negative infinity. This
        // lower limit adds a bias of one part in 2⁵³.
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();

        let magnitude = (-2.0 * u1.ln()).sqrt();
        let angle = core::f64::consts::TAU * u2;

        self.spare = Some((magnitude * angle.sin()).to_bits());
        magnitude * angle.cos()
    }

    /// Three independent standard-normal deviates.
    pub fn normal3(&mut self) -> [f64; 3] {
        [self.normal(), self.normal(), self.normal()]
    }
}

#[cfg(test)]
mod tests {
    use super::Rng;
    use alloc::vec::Vec;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn a_seed_determines_the_run(seed in any::<u64>()) {
            let mut one = Rng::new(seed);
            let mut two = Rng::new(seed);
            for _ in 0..1_000 {
                prop_assert_eq!(one.next_u64(), two.next_u64());
            }
        }

        #[test]
        fn uniform_stays_in_range(seed in any::<u64>()) {
            let mut rng = Rng::new(seed);
            for _ in 0..1_000 {
                let v = rng.uniform();
                prop_assert!((0.0..1.0).contains(&v), "{}", v);
            }
        }

        #[test]
        fn the_spare_deviate_is_not_wasted(seed in any::<u64>()) {
            let mut singly = Rng::new(seed);
            let first: Vec<f64> = (0..10).map(|_| singly.normal()).collect();

            let mut in_threes = Rng::new(seed);
            let second: Vec<f64> = (0..3).flat_map(|_| in_threes.normal3()).take(9).collect();

            prop_assert_eq!(&first[..9], &second[..]);
        }
    }

    #[test]
    fn different_seeds_differ() {
        let mut one = Rng::new(1);
        let mut two = Rng::new(2);
        let differ = (0..100)
            .filter(|_| one.next_u64() != two.next_u64())
            .count();
        assert_eq!(differ, 100);
    }

    #[test]
    fn the_normals_are_standard() {
        let mut rng = Rng::new(12345);
        let n = 200_000;

        let samples: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let mean = samples.iter().sum::<f64>() / n as f64;
        let variance = samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;

        // Three standard errors of the mean is 3/√n ≈ 0.0067.
        assert!(mean.abs() < 0.01, "mean is {mean}");
        assert!((variance - 1.0).abs() < 0.02, "variance is {variance}");

        // The tails: near a third above one sigma, 5% above two.
        let beyond = |k: f64| samples.iter().filter(|v| v.abs() > k).count() as f64 / n as f64;
        assert!((beyond(1.0) - 0.3173).abs() < 0.01, "{}", beyond(1.0));
        assert!((beyond(2.0) - 0.0455).abs() < 0.005, "{}", beyond(2.0));
    }
}
