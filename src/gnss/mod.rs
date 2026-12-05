//! GNSS satellite positions and clocks.
//!
//! [`from_elements`](crate::gnss::from_elements) turns broadcast Keplerian
//! parameters into a position and velocity;
//! [`correction`](crate::gnss::correction) turns them into the satellite clock
//! offset.
//!
//! The scope is the satellite's own state. The observation that joins it to a
//! receiver, the pseudorange and its rate, the elevation and azimuth, the
//! troposphere and ionosphere delays, and the geometry of a set of satellites,
//! are the caller's: they belong to a measurement model, which composes these
//! positions with a receiver state this crate does not hold.
//!
//! [`GM`](crate::gnss::GM) and [`EARTH_RATE`](crate::gnss::EARTH_RATE) use IS-GPS-200 Table 20-IV values, kept separate
//! from [`crate::constants`]: broadcast orbits are fit against these exact
//! numbers.

mod clock;
mod orbit;

pub use clock::{ClockOffset, correction};
pub use orbit::{State, from_elements};

/// Earth's gravitational constant, m³/s² (IS-GPS-200 Table 20-IV). Differs from
/// the WGS-84 value in the eighth digit; broadcast orbits are fit against this.
pub const GM: f64 = 3.986_005e14;

/// Earth's rotation rate, rad/s (IS-GPS-200 Table 20-IV).
pub const EARTH_RATE: f64 = 7.292_115_146_7e-5;

/// Seconds in a GPS week.
pub const WEEK_SECONDS: f64 = 604_800.0;

/// The relativistic constant `F = -2 sqrt(GM) / c²`, s/√m. IS-GPS-200 gives
/// -4.442807633e-10.
pub const RELATIVISTIC_F: f64 = -4.442_807_633e-10;

/// The sixteen parameters of a broadcast Keplerian fit. The control segment
/// fits them over a few hours; the harmonic terms absorb the residual, about a
/// metre against a precise orbit. Field names follow IS-GPS-200 Table 20-IV.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KeplerElements {
    /// Mean anomaly at the reference time, radians.
    pub m_0: f64,
    /// Mean motion difference from the computed value, rad/s.
    pub delta_n: f64,
    /// Eccentricity, dimensionless.
    pub e: f64,
    /// Square root of the semi-major axis, √m.
    pub sqrt_a: f64,
    /// Longitude of the ascending node at the start of the week, radians.
    pub omega_0: f64,
    /// Inclination at the reference time, radians.
    pub i_0: f64,
    /// Rate of inclination, rad/s.
    pub i_dot: f64,
    /// Argument of perigee, radians.
    pub omega: f64,
    /// Rate of right ascension, rad/s.
    pub omega_dot: f64,
    /// Cosine harmonic correction to the argument of latitude, radians.
    pub c_uc: f64,
    /// Sine harmonic correction to the argument of latitude, radians.
    pub c_us: f64,
    /// Cosine harmonic correction to the orbit radius, metres.
    pub c_rc: f64,
    /// Sine harmonic correction to the orbit radius, metres.
    pub c_rs: f64,
    /// Cosine harmonic correction to the inclination, radians.
    pub c_ic: f64,
    /// Sine harmonic correction to the inclination, radians.
    pub c_is: f64,
    /// Ephemeris reference time, seconds of week.
    pub t_oe: f64,
}

/// The polynomial the control segment fitted to a satellite's clock.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SatelliteClock {
    /// Clock reference time, seconds of week. Independent of
    /// [`KeplerElements::t_oe`], though usually equal.
    pub t_oc: f64,
    /// Constant term, seconds.
    pub af_0: f64,
    /// Linear term, seconds per second.
    pub af_1: f64,
    /// Quadratic term, seconds per second squared.
    pub af_2: f64,
}

/// Bring a difference of times within half a week of zero, folding a
/// week-boundary wrap. IS-GPS-200 specifies it for both the clock and the orbit.
#[must_use]
pub fn corrected_time_difference(seconds: f64) -> f64 {
    let half = WEEK_SECONDS / 2.0;
    if seconds > half {
        seconds - WEEK_SECONDS
    } else if seconds < -half {
        seconds + WEEK_SECONDS
    } else {
        seconds
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_relativistic_constant_follows_from_the_gravitational_one() {
        let c = crate::constants::SPEED_OF_LIGHT;
        let derived = -2.0 * GM.sqrt() / (c * c);
        assert!(
            (derived - RELATIVISTIC_F).abs() < 1.0e-19,
            "IS-GPS-200 prints {RELATIVISTIC_F} and the expression gives {derived}"
        );
    }

    #[test]
    fn the_interface_earth_rate_still_agrees_with_the_geodesy_one() {
        assert_eq!(EARTH_RATE, crate::constants::EARTH_RATE);
    }

    #[test]
    fn a_difference_across_the_end_of_a_week_comes_back_small() {
        assert_eq!(corrected_time_difference(10.0), 10.0);
        assert_eq!(corrected_time_difference(WEEK_SECONDS - 10.0), -10.0);
        assert_eq!(corrected_time_difference(-(WEEK_SECONDS - 10.0)), 10.0);
    }
}
