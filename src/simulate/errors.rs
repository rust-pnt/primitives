//! What a sensor adds to the truth, as three mechanisms a filter treats
//! differently:
//!
//! - a turn-on bias, constant for the run and different at each switch-on,
//! - white noise, independent at each sample,
//! - bias instability, a slow random walk on top of the turn-on bias.
//!
//! All of it from a seed, so a run repeats accurately.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use crate::rng::Rng;

/// How incorrectly a sensor behaves. The defaults are about a tactical-grade
/// inertial unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorModel {
    /// One-sigma turn-on bias, m/s².
    pub accel_bias: f64,
    /// One-sigma turn-on bias, rad/s.
    pub gyro_bias: f64,

    /// Velocity random walk: accelerometer white noise, m/s²/√Hz.
    pub accel_noise: f64,
    /// Angular random walk: gyroscope white noise, rad/s/√Hz.
    pub gyro_noise: f64,

    /// Accelerometer bias random-walk rate, m/s²/√s.
    pub accel_bias_walk: f64,
    /// Gyroscope bias random-walk rate, rad/s/√s.
    pub gyro_bias_walk: f64,

    /// One-sigma noise on the reported position, metres.
    pub position_noise: f64,
    /// One-sigma noise on the reported altitude, metres.
    pub altitude_noise: f64,
    /// One-sigma noise on the reported velocity, m/s.
    pub velocity_noise: f64,

    /// One-sigma noise on a reported pseudorange, metres: code noise and
    /// multipath. The clock and the geometry come from
    /// [`crate::simulate::constellation`].
    pub pseudorange_noise: f64,

    /// One-sigma noise on the reported pressure, pascals, the unit
    /// `measurement_barometer.yaml` states its `variance` in. Not a fixed ratio
    /// to metres: a pascal is 8 cm near sea level and 28 cm at the tropopause.
    pub pressure_noise: f64,
    /// One-sigma noise on the reported heading, radians. No bias term: a
    /// compass's constant error is the declination, which belongs to the
    /// scenario.
    pub heading_noise: f64,

    /// Same seed, same run.
    pub seed: u64,
}

impl Default for ErrorModel {
    fn default() -> Self {
        Self {
            // 1 mg and 0.5 °/hr of turn-on bias.
            accel_bias: 9.8e-3,
            gyro_bias: 2.4e-6,
            // 60 µg/√Hz and 0.15 °/√hr.
            accel_noise: 5.9e-4,
            gyro_noise: 4.4e-5,
            accel_bias_walk: 1.0e-5,
            gyro_bias_walk: 1.0e-8,
            // About a good RTK fix.
            position_noise: 0.02,
            altitude_noise: 0.04,
            velocity_noise: 0.03,
            // Half a metre: a carrier-smoothed code measurement, far larger
            // than the carrier-phase RTK fix with it.
            pseudorange_noise: 0.5,
            // A good MEMS barometer: two pascals is about 17 cm near sea level.
            pressure_noise: 2.0,
            // Half a degree: a dual-antenna GNSS compass.
            heading_noise: 0.5f64.to_radians(),
            seed: 0x5EED,
        }
    }
}

impl ErrorModel {
    /// A navigation-grade inertial: 25 µg of turn-on bias and 0.01 °/hr, the
    /// regime where a gravity model starts to matter. Ten arcseconds of
    /// deflection of the vertical is 48 µg.
    pub const NAVIGATION_GRADE: Self = Self {
        // 25 µg.
        accel_bias: 2.452e-4,
        // 0.01 °/hr.
        gyro_bias: 4.85e-8,
        // 8 µg/√Hz and 0.002 °/√hr.
        accel_noise: 7.8e-5,
        gyro_noise: 5.9e-7,
        accel_bias_walk: 1.0e-7,
        gyro_bias_walk: 1.0e-10,
        position_noise: 0.02,
        altitude_noise: 0.04,
        velocity_noise: 0.03,
        pseudorange_noise: 0.5,
        pressure_noise: 2.0,
        heading_noise: 0.5f64.to_radians(),
        seed: 0x5EED,
    };

    /// A perfect sensor, to isolate a fault to the filter.
    pub const PERFECT: Self = Self {
        accel_bias: 0.0,
        gyro_bias: 0.0,
        accel_noise: 0.0,
        gyro_noise: 0.0,
        accel_bias_walk: 0.0,
        gyro_bias_walk: 0.0,
        position_noise: 0.0,
        altitude_noise: 0.0,
        velocity_noise: 0.0,
        pseudorange_noise: 0.0,
        pressure_noise: 0.0,
        heading_noise: 0.0,
        seed: 0,
    };
}

/// One device's errors, across one run.
#[derive(Debug, Clone)]
pub struct SensorErrors {
    model: ErrorModel,
    rng: Rng,
    /// Drawn one time at switch-on.
    accel_turn_on: [f64; 3],
    gyro_turn_on: [f64; 3],
    /// The random walk on top of it, so far.
    accel_drift: [f64; 3],
    gyro_drift: [f64; 3],
}

impl SensorErrors {
    /// A sensor seeded from the model.
    pub fn new(model: ErrorModel) -> Self {
        let mut rng = Rng::new(model.seed);

        // Drawn first, and one time: a turn-on bias that changes during the
        // run is a bias instability with the incorrect name.
        let accel_turn_on = scale(rng.normal3(), model.accel_bias);
        let gyro_turn_on = scale(rng.normal3(), model.gyro_bias);

        Self {
            model,
            rng,
            accel_turn_on,
            gyro_turn_on,
            accel_drift: [0.0; 3],
            gyro_drift: [0.0; 3],
        }
    }

    /// The bias the sensors have now: the answer a filter must reach.
    pub fn accelerometer_bias(&self) -> [f64; 3] {
        add(self.accel_turn_on, self.accel_drift)
    }

    /// The total gyroscope bias, body, rad/s.
    pub fn gyroscope_bias(&self) -> [f64; 3] {
        add(self.gyro_turn_on, self.gyro_drift)
    }

    /// Corrupt one inertial sample, taken across `dt` seconds. The white noise
    /// scales as `1/√dt`, because the figures are densities.
    pub fn corrupt_inertial(
        &mut self,
        specific_force: [f64; 3],
        angular_rate: [f64; 3],
        dt: f64,
    ) -> ([f64; 3], [f64; 3]) {
        if dt > 0.0 {
            // A random walk, so `√dt`: across two times the interval it moves
            // √2 as far.
            let step = dt.sqrt();
            self.accel_drift = add(
                self.accel_drift,
                scale(self.rng.normal3(), self.model.accel_bias_walk * step),
            );
            self.gyro_drift = add(
                self.gyro_drift,
                scale(self.rng.normal3(), self.model.gyro_bias_walk * step),
            );
        }

        let rate = if dt > 0.0 { 1.0 / dt.sqrt() } else { 0.0 };
        let accel_noise = scale(self.rng.normal3(), self.model.accel_noise * rate);
        let gyro_noise = scale(self.rng.normal3(), self.model.gyro_noise * rate);

        (
            add(add(specific_force, self.accelerometer_bias()), accel_noise),
            add(add(angular_rate, self.gyroscope_bias()), gyro_noise),
        )
    }

    /// Corrupt a position, as north-east-down metres to add. No bias and no
    /// walk: things that are not constant dominate a receiver's error.
    pub fn position_error(&mut self) -> [f64; 3] {
        let n = self.rng.normal3();
        [
            n[0] * self.model.position_noise,
            n[1] * self.model.position_noise,
            n[2] * self.model.altitude_noise,
        ]
    }

    /// Corrupt a velocity, as north-east-down m/s to add.
    pub fn velocity_error(&mut self) -> [f64; 3] {
        scale(self.rng.normal3(), self.model.velocity_noise)
    }

    /// Corrupt a pseudorange, as metres to add. Independent for each satellite
    /// and each epoch; no shared channel error is drawn.
    pub fn pseudorange_error(&mut self) -> f64 {
        self.rng.normal() * self.model.pseudorange_noise
    }

    /// Corrupt a pressure, as pascals to add. White noise only: a barometer's
    /// dominant constant error is its datum, which the scenario states.
    pub fn pressure_error(&mut self) -> f64 {
        self.rng.normal() * self.model.pressure_noise
    }

    /// Corrupt a heading, as radians to add.
    pub fn heading_error(&mut self) -> f64 {
        self.rng.normal() * self.model.heading_noise
    }

    /// The error model in use.
    pub fn model(&self) -> &ErrorModel {
        &self.model
    }
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f64; 3], k: f64) -> [f64; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn a_perfect_sensor_adds_nothing() {
        let mut errors = SensorErrors::new(ErrorModel::PERFECT);
        let (f, w) = errors.corrupt_inertial([0.1, 0.2, -9.8], [0.01, 0.02, 0.03], 0.005);

        assert_eq!(f, [0.1, 0.2, -9.8]);
        assert_eq!(w, [0.01, 0.02, 0.03]);
        assert_eq!(errors.accelerometer_bias(), [0.0; 3]);
        assert_eq!(errors.position_error(), [0.0; 3]);
        assert_eq!(errors.pressure_error(), 0.0);
        assert_eq!(errors.pseudorange_error(), 0.0);
        assert_eq!(errors.heading_error(), 0.0);
    }

    #[test]
    fn the_turn_on_bias_is_constant() {
        let mut errors = SensorErrors::new(ErrorModel {
            // Walk disabled, so only the turn-on bias is in play.
            accel_bias_walk: 0.0,
            gyro_bias_walk: 0.0,
            ..ErrorModel::default()
        });
        let first = errors.accelerometer_bias();
        assert!(first.iter().any(|b| b.abs() > 1e-6), "{first:?}");

        for _ in 0..10_000 {
            errors.corrupt_inertial([0.0; 3], [0.0; 3], 0.005);
        }
        assert_eq!(errors.accelerometer_bias(), first);
    }

    /// And it is different at each switch-on.
    #[test]
    fn a_different_seed_is_a_different_device() {
        let one = SensorErrors::new(ErrorModel {
            seed: 1,
            ..ErrorModel::default()
        });
        let two = SensorErrors::new(ErrorModel {
            seed: 2,
            ..ErrorModel::default()
        });
        assert_ne!(one.accelerometer_bias(), two.accelerometer_bias());
    }

    #[test]
    fn a_run_reproduces_exactly() {
        let sample = || {
            let mut errors = SensorErrors::new(ErrorModel::default());
            let mut out = Vec::new();
            for _ in 0..500 {
                out.push(errors.corrupt_inertial([0.0; 3], [0.0; 3], 0.005));
            }
            out
        };
        assert_eq!(sample(), sample());
    }

    /// The white noise has the density it claims, at any sample rate.
    #[test]
    fn the_noise_density_is_independent_of_the_sample_rate() {
        // The integral across a second of a density-`σ` process has standard
        // deviation `σ`, at any step.
        let spread = |dt: f64| {
            let samples: Vec<f64> = (0..200)
                .map(|seed| {
                    let mut errors = SensorErrors::new(ErrorModel {
                        accel_bias: 0.0,
                        accel_bias_walk: 0.0,
                        seed,
                        ..ErrorModel::default()
                    });
                    let steps = (1.0 / dt) as usize;
                    (0..steps)
                        .map(|_| errors.corrupt_inertial([0.0; 3], [0.0; 3], dt).0[0] * dt)
                        .sum::<f64>()
                })
                .collect();
            let mean = samples.iter().sum::<f64>() / samples.len() as f64;
            (samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
        };

        let fast = spread(0.001);
        let slow = spread(0.01);
        let expected = ErrorModel::default().accel_noise;

        assert!(
            (fast / expected - 1.0).abs() < 0.2,
            "at 1 kHz the integrated noise should be about {expected:e}, is {fast:e}"
        );
        assert!(
            (slow / expected - 1.0).abs() < 0.2,
            "at 100 Hz it should be the same, is {slow:e}"
        );
    }

    #[test]
    fn the_bias_wanders() {
        let mut errors = SensorErrors::new(ErrorModel {
            accel_bias: 0.0,
            accel_bias_walk: 1.0e-3,
            ..ErrorModel::default()
        });
        let start = errors.accelerometer_bias();

        for _ in 0..20_000 {
            errors.corrupt_inertial([0.0; 3], [0.0; 3], 0.005);
        }
        let end = errors.accelerometer_bias();

        // A hundred seconds of a 1e-3/√s walk moves about 1e-2.
        let moved = (0..3)
            .map(|i| (end[i] - start[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            moved > 1.0e-3,
            "the bias should have wandered, moved {moved:e}"
        );
        assert!(moved < 1.0e-1, "but not that far: {moved:e}");
    }

    #[test]
    fn the_position_error_matches_the_stated_accuracy() {
        let mut errors = SensorErrors::new(ErrorModel::default());
        let n = 20_000;

        let samples: Vec<[f64; 3]> = (0..n).map(|_| errors.position_error()).collect();
        let spread = |axis: usize| {
            let mean = samples.iter().map(|s| s[axis]).sum::<f64>() / n as f64;
            (samples
                .iter()
                .map(|s| (s[axis] - mean).powi(2))
                .sum::<f64>()
                / n as f64)
                .sqrt()
        };

        let model = ErrorModel::default();
        assert!((spread(0) / model.position_noise - 1.0).abs() < 0.05);
        assert!((spread(2) / model.altitude_noise - 1.0).abs() < 0.05);
    }

    /// In the stated units: hectopascals are a hundred times too wide and
    /// degrees fifty-seven.
    #[test]
    fn the_pressure_and_heading_errors_match_the_stated_accuracy() {
        let model = ErrorModel::default();
        let mut errors = SensorErrors::new(model);
        let n = 20_000;

        let spread = |samples: &[f64]| {
            let mean = samples.iter().sum::<f64>() / samples.len() as f64;
            (samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
        };

        let pressure: Vec<f64> = (0..n).map(|_| errors.pressure_error()).collect();
        let heading: Vec<f64> = (0..n).map(|_| errors.heading_error()).collect();

        let measured = spread(&pressure);
        assert!(
            (measured / model.pressure_noise - 1.0).abs() < 0.05,
            "the pressure noise should be {} Pa, is {measured}",
            model.pressure_noise
        );
        let measured = spread(&heading);
        assert!(
            (measured / model.heading_noise - 1.0).abs() < 0.05,
            "the heading noise should be {} rad, is {measured}",
            model.heading_noise
        );
    }

    /// Each channel's is its own: one draw shared across satellites is a
    /// receiver clock error with the incorrect name.
    #[test]
    fn the_pseudorange_error_is_the_stated_size_and_is_per_channel() {
        let model = ErrorModel::default();
        let mut errors = SensorErrors::new(model);
        let n = 20_000;

        let samples: Vec<f64> = (0..n).map(|_| errors.pseudorange_error()).collect();
        let mean = samples.iter().sum::<f64>() / n as f64;
        let measured = (samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();

        assert!(
            (measured / model.pseudorange_noise - 1.0).abs() < 0.05,
            "the pseudorange noise should be {} m, is {measured}",
            model.pseudorange_noise
        );
        // Ten draws one after another, as one epoch's ten channels are.
        assert!(
            samples[..10].windows(2).all(|w| w[0] != w[1]),
            "one epoch's channels must not share a draw: {:?}",
            &samples[..10]
        );
    }
}
