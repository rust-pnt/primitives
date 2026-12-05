//! Satellite clock offset against GPS system time.
//!
//! Three terms from IS-GPS-200 §20.3.3.3.3:
//! - polynomial `af0 + af1·Δt + af2·Δt²`, the control-segment clock fit;
//! - relativistic `F·e·√A·sin E`, the eccentricity term (its constant part is
//!   removed by the pre-launch oscillator rate offset);
//! - group delay `T_GD`, the L1/L2 hardware delay, applied only to a
//!   single-frequency measurement.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use crate::gnss::{KeplerElements, RELATIVISTIC_F, SatelliteClock, corrected_time_difference};

/// The satellite clock offset and its rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockOffset {
    /// Seconds, positive when the satellite clock is ahead of GPS time
    /// (IS-GPS-200 sign).
    pub bias_seconds: f64,
    /// Seconds per second.
    pub drift: f64,
}

/// The clock correction for one satellite at one time.
///
/// `eccentric_anomaly` comes from [`State::eccentric_anomaly`] (the relativistic
/// term needs it). `group_delay` is `Some(t_gd)` for a single-frequency
/// measurement, `None` for an ionosphere-free combination.
///
/// [`State::eccentric_anomaly`]: crate::gnss::State::eccentric_anomaly
#[must_use]
pub fn correction(
    clock: &SatelliteClock,
    orbit: &KeplerElements,
    seconds_of_week: f64,
    eccentric_anomaly: f64,
    group_delay: Option<f64>,
) -> ClockOffset {
    let dt = corrected_time_difference(seconds_of_week - clock.t_oc);

    let polynomial = clock.af_0 + clock.af_1 * dt + clock.af_2 * dt * dt;
    let polynomial_rate = clock.af_1 + 2.0 * clock.af_2 * dt;

    // Relativistic term; its rate (~1e-12 s/s) is dropped from the drift.
    let relativistic = RELATIVISTIC_F * orbit.e * orbit.sqrt_a * eccentric_anomaly.sin();

    ClockOffset {
        bias_seconds: polynomial + relativistic - group_delay.unwrap_or(0.0),
        drift: polynomial_rate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet_orbit() -> KeplerElements {
        KeplerElements {
            sqrt_a: 5153.0,
            ..KeplerElements::default()
        }
    }

    #[test]
    fn at_the_reference_time_the_offset_is_the_constant_term() {
        let clock = SatelliteClock {
            t_oc: 259_200.0,
            af_0: 8.645_467_460_16e-6,
            af_1: 3.649_347_490_86e-11,
            af_2: 0.0,
        };
        let offset = correction(&clock, &quiet_orbit(), 259_200.0, 0.0, None);
        assert!((offset.bias_seconds - 8.645_467_460_16e-6).abs() < 1.0e-18);
        assert!((offset.drift - 3.649_347_490_86e-11).abs() < 1.0e-24);
    }

    #[test]
    fn a_circular_orbit_has_no_relativistic_correction() {
        let offset = correction(&SatelliteClock::default(), &quiet_orbit(), 0.0, 1.0, None);
        assert_eq!(offset.bias_seconds, 0.0);
    }

    #[test]
    fn the_relativistic_term_reaches_the_tens_of_nanoseconds_it_should() {
        let orbit = KeplerElements {
            e: 0.02,
            ..quiet_orbit()
        };
        let offset = correction(
            &SatelliteClock::default(),
            &orbit,
            0.0,
            core::f64::consts::FRAC_PI_2,
            None,
        );
        let nanoseconds = offset.bias_seconds * 1.0e9;
        assert!(
            (-50.0..-40.0).contains(&nanoseconds),
            "IS-GPS-200 puts this near -45 ns at this eccentricity, and it is {nanoseconds}"
        );
    }

    #[test]
    fn the_group_delay_applies_only_where_one_frequency_was_used() {
        let t_gd = 5.0e-9;
        let single = correction(
            &SatelliteClock::default(),
            &quiet_orbit(),
            0.0,
            0.0,
            Some(t_gd),
        );
        let combined = correction(&SatelliteClock::default(), &quiet_orbit(), 0.0, 0.0, None);
        assert!((single.bias_seconds + t_gd).abs() < 1.0e-18);
        assert_eq!(combined.bias_seconds, 0.0);
    }
}
