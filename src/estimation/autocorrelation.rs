//! Sample autocorrelation and the white-noise confidence band.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use alloc::vec::Vec;

use crate::estimation::normal;

/// Fewest samples for a meaningful sample autocorrelation. Box–Jenkins ask
/// fifty; thirty is a floor.
pub const FEWEST_SAMPLES: usize = 30;

/// A lag may span at most a quarter of the window; beyond that `r_k` (from
/// N−k pairs) and the N-based bound no longer match.
const LONGEST_LAG_FRACTION: usize = 4;

/// A whiteness test: window, lags, confidence.
#[derive(Debug, Clone, PartialEq)]
pub struct Test {
    window: usize,
    lags: usize,
    confidence: f64,
}

/// An invalid test configuration.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Invalid {
    /// Too few samples.
    Window {
        /// The window given.
        window: usize,
    },
    /// No lags.
    NoLags,
    /// Lag too long for the window.
    Lags {
        /// The lags given.
        lags: usize,
        /// The window they must fit in.
        window: usize,
    },
    /// Confidence outside the testable range.
    Confidence {
        /// The confidence given.
        confidence: f64,
    },
}

/// Why a sequence cannot be tested.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Untestable {
    /// Fewer innovations than the window needs.
    TooFew {
        /// Innovations supplied.
        have: usize,
        /// Innovations the window needs.
        need: usize,
    },
    /// Every sample equal; the sum of squares is zero.
    Constant {
        /// Equal samples seen.
        samples: usize,
    },
    /// A sample that is not finite.
    NotFinite,
}

/// The test result for one sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Whiteness {
    /// `correlation[k - 1]` is `r_k`.
    correlation: Vec<f64>,
    bound: f64,
    samples: usize,
}

impl core::fmt::Display for Invalid {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Window { window } => write!(
                f,
                "`window`: {window} innovations is too few to test for correlation; the \
                 sample autocorrelation of a white sequence has a bias of one standard \
                 deviation in √N, so below {FEWEST_SAMPLES} the answer is about the \
                 estimator rather than about the filter"
            ),
            Self::NoLags => write!(
                f,
                "`lags`: zero lags tests nothing; correlation is a statement about a \
                 sample and the one before it, so there has to be at least one"
            ),
            Self::Lags { lags, window } => write!(
                f,
                "`lags`: {lags} is more than a quarter of a window of {window}; the \
                 autocorrelation at lag k is formed from N-k pairs and is judged against \
                 a bound built from N, and past a quarter those two no longer describe \
                 the same test"
            ),
            Self::Confidence { confidence } => write!(
                f,
                "`confidence`: {confidence} is not a confidence; it has to sit above a \
                 half, where the band is wider than nothing, and below one, where the \
                 band would be infinite and no filter could ever fail"
            ),
        }
    }
}

impl core::fmt::Display for Untestable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooFew { have, need } => {
                write!(f, "the test needs {need} innovations and has only {have}")
            }
            Self::Constant { samples } => write!(
                f,
                "the same innovation repeats {samples} times, so there is no variation \
                 for a correlation to measure"
            ),
            Self::NotFinite => write!(f, "one of the innovations is not a finite number"),
        }
    }
}

impl Test {
    /// Refuses a configuration that cannot make a test that has a meaning.
    pub fn new(window: usize, lags: usize, confidence: f64) -> Result<Self, Invalid> {
        if window < FEWEST_SAMPLES {
            return Err(Invalid::Window { window });
        }
        if lags == 0 {
            return Err(Invalid::NoLags);
        }
        if lags > window / LONGEST_LAG_FRACTION {
            return Err(Invalid::Lags { lags, window });
        }
        // `!(..)` and not the positive form. Thus this code refuses a NaN: a
        // NaN otherwise gives a NaN bound, which no `|r_k|` exceeds.
        if !(confidence > 0.5 && confidence < 1.0) {
            return Err(Invalid::Confidence { confidence });
        }
        Ok(Self {
            window,
            lags,
            confidence,
        })
    }

    /// The number of innovations each test uses.
    pub fn window(&self) -> usize {
        self.window
    }

    /// The number of lags tested.
    pub fn lags(&self) -> usize {
        self.lags
    }

    /// The two-sided band that `|r_k|` must stay in, for `samples` samples.
    ///
    /// Bartlett's formula collapses to `Var(r_k) ≈ 1/N` for a white sequence,
    /// and `r_k` is asymptotically normal. Thus a two-sided test at level `α`
    /// rejects when `|r_k| > z_{1-α/2}/√N`. The level splits across the lags by
    /// Bonferroni, each tested at `α/L`, so the family-wise rate is `α` at
    /// most. Without it, five 95% tests together are a 77% test.
    ///
    /// Ljung-Box's portmanteau `Q = N(N+2) Σ r_k²/(N-k)` is more powerful
    /// against a small correlation across many lags. It returns one number and
    /// cannot say which lag failed, and the lag is the diagnosis.
    pub fn bound(&self, samples: usize) -> f64 {
        let alpha = (1.0 - self.confidence) / self.lags as f64;
        normal::quantile(1.0 - alpha / 2.0) / (samples as f64).sqrt()
    }

    /// Runs the test on one sequence, in the sequence of arrival.
    pub fn run(&self, samples: &[f64]) -> Result<Whiteness, Untestable> {
        let n = samples.len();
        if n < self.window {
            return Err(Untestable::TooFew {
                have: n,
                need: self.window,
            });
        }
        if samples.iter().any(|x| !x.is_finite()) {
            return Err(Untestable::NotFinite);
        }

        let mean = samples.iter().sum::<f64>() / n as f64;
        let spread: f64 = samples.iter().map(|x| (x - mean) * (x - mean)).sum();
        if spread <= 0.0 {
            return Err(Untestable::Constant { samples: n });
        }

        // The lag-k cross product across the *full* sum of squares, and not
        // across the N-k terms that made it. A division by N-k is unbiased.
        // But it has larger variance, can give a |r_k| above one, and is not
        // the form that Bartlett's `1/√N` comes from.
        let correlation = (1..=self.lags)
            .map(|k| {
                let cross: f64 = (0..n - k)
                    .map(|i| (samples[i] - mean) * (samples[i + k] - mean))
                    .sum();
                cross / spread
            })
            .collect();

        Ok(Whiteness {
            correlation,
            bound: self.bound(n),
            samples: n,
        })
    }
}

impl Whiteness {
    /// `r_k` for each lag from one, in lag sequence.
    pub fn correlation(&self) -> &[f64] {
        &self.correlation
    }

    /// `r_k` at one lag, or `None` if the test did not use that lag.
    pub fn at(&self, lag: usize) -> Option<f64> {
        lag.checked_sub(1)
            .and_then(|i| self.correlation.get(i))
            .copied()
    }

    /// The band that this code judged each `r_k` against.
    pub fn bound(&self) -> f64 {
        self.bound
    }

    /// How many innovations it comes from.
    pub fn samples(&self) -> usize {
        self.samples
    }

    /// Each lag with a correlation that is not in the band, in lag sequence.
    pub fn beyond(&self) -> Vec<(usize, f64)> {
        self.correlation
            .iter()
            .enumerate()
            .map(|(i, r)| (i + 1, *r))
            .filter(|(_, r)| r.abs() > self.bound)
            .collect()
    }

    /// The lag with the largest correlation, if it failed or not. Thus a
    /// sequence that passes also reports its margin.
    pub fn largest(&self) -> (usize, f64) {
        self.correlation
            .iter()
            .enumerate()
            .map(|(i, r)| (i + 1, *r))
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            // `Test::new` refuses zero lags. Thus there is always one.
            .unwrap_or((0, 0.0))
    }

    /// If each lag stayed in the band.
    pub fn white(&self) -> bool {
        self.beyond().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn ar1(rho: f64, count: usize, seed: u64) -> Vec<f64> {
        let mut rng = Rng::new(seed);
        let drive = (1.0 - rho * rho).sqrt();
        let mut y = 0.0;
        for _ in 0..200 {
            y = rho * y + drive * rng.normal();
        }
        (0..count)
            .map(|_| {
                y = rho * y + drive * rng.normal();
                y
            })
            .collect()
    }

    fn white(count: usize, seed: u64) -> Vec<f64> {
        let mut rng = Rng::new(seed);
        (0..count).map(|_| rng.normal()).collect()
    }

    #[test]
    fn the_bound_is_the_normal_quantile_over_the_root_of_the_sample_count() {
        let one = Test::new(100, 1, 0.95).unwrap();
        assert!((one.bound(100) - 1.959_963_984_540_05 / 10.0).abs() < 1e-9);

        assert!((one.bound(400) - 1.959_963_984_540_05 / 20.0).abs() < 1e-9);
    }

    #[test]
    fn testing_five_lags_at_once_narrows_the_level_and_widens_the_band() {
        let five = Test::new(100, 5, 0.95).unwrap();
        assert!((five.bound(100) - 2.575_829_303_548_90 / 10.0).abs() < 1e-9);
        assert!(five.bound(100) > Test::new(100, 1, 0.95).unwrap().bound(100));
    }

    #[test]
    fn the_sample_autocorrelation_matches_the_hand_calculation() {
        let ramp: Vec<f64> = (0..40).map(|i| (i % 4) as f64).collect();
        let found = Test::new(40, 8, 0.95).unwrap().run(&ramp).unwrap();

        for (lag, expected) in [(1, -0.155), (2, -0.57), (4, 0.9)] {
            let r = found.at(lag).unwrap();
            assert!(
                (r - expected).abs() < 1e-12,
                "r_{lag} is {r}, and the hand calculation says {expected}"
            );
        }
        assert_eq!(found.at(9), None, "only eight lags were asked for");
    }

    #[test]
    fn a_white_sequence_is_white() {
        let test = Test::new(200, 5, 0.95).unwrap();
        let found = test.run(&white(200, 0x5EED)).unwrap();
        assert!(
            found.white(),
            "a white sequence failed at {:?}, bound {}",
            found.beyond(),
            found.bound()
        );
    }

    #[test]
    fn white_sequences_are_flagged_at_about_the_rate_the_confidence_promises() {
        let test = Test::new(100, 5, 0.95).unwrap();
        let flagged = (0..400)
            .filter(|seed| !test.run(&white(100, *seed)).unwrap().white())
            .count();
        assert!(
            (2..=38).contains(&flagged),
            "{flagged} of 400 white sequences were flagged, and a 95% test should \
             flag about 20"
        );
    }

    #[test]
    fn an_ar1_sequence_reports_the_correlation_it_was_built_with() {
        let test = Test::new(100, 5, 0.95).unwrap();
        let found = test.run(&ar1(0.8, 100, 4)).unwrap();
        let r1 = found.at(1).unwrap();
        assert!((0.5..=1.0).contains(&r1), "r_1 is {r1}, and ρ was 0.8");
        assert_eq!(
            found.largest().0,
            1,
            "the strongest lag should be the first"
        );
        assert!(!found.white());
        assert_eq!(found.beyond().first().map(|(lag, _)| *lag), Some(1));
    }

    #[test]
    fn a_sequence_shorter_than_the_window_is_untestable() {
        let test = Test::new(100, 5, 0.95).unwrap();
        assert_eq!(
            test.run(&white(99, 1)),
            Err(Untestable::TooFew {
                have: 99,
                need: 100
            })
        );
    }

    #[test]
    fn a_constant_sequence_is_untestable_rather_than_perfectly_white() {
        let test = Test::new(30, 5, 0.95).unwrap();
        assert_eq!(
            test.run(&[3.0; 30]),
            Err(Untestable::Constant { samples: 30 })
        );
    }

    #[test]
    fn a_sequence_containing_a_non_number_is_untestable() {
        let test = Test::new(30, 5, 0.95).unwrap();
        let mut samples = white(30, 2);
        samples[7] = f64::NAN;
        assert_eq!(test.run(&samples), Err(Untestable::NotFinite));

        samples[7] = f64::INFINITY;
        assert_eq!(test.run(&samples), Err(Untestable::NotFinite));
    }

    #[test]
    fn a_configuration_that_cannot_be_tested_is_refused() {
        assert_eq!(Test::new(10, 1, 0.95), Err(Invalid::Window { window: 10 }));
        assert_eq!(Test::new(100, 0, 0.95), Err(Invalid::NoLags));
        assert_eq!(
            Test::new(100, 26, 0.95),
            Err(Invalid::Lags {
                lags: 26,
                window: 100
            })
        );
        for bad in [1.0, 0.5, 0.0, -0.1, f64::NAN] {
            assert!(
                matches!(Test::new(100, 5, bad), Err(Invalid::Confidence { .. })),
                "a confidence of {bad} should be refused"
            );
        }
        assert!(Test::new(100, 25, 0.95).is_ok());
    }
}
