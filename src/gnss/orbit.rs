//! Satellite position and velocity from broadcast Keplerian parameters.
//!
//! The IS-GPS-200 Table 20-IV user algorithm. Velocity comes from
//! differentiating that algorithm analytically, exact to the arithmetic.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use sguaba::Coordinate;
use sguaba::systems::XyzComponents;
use sguaba::vector::VelocityVector;

use crate::frame::Ecef;
use crate::gnss::{EARTH_RATE, GM, KeplerElements, corrected_time_difference};
use crate::quantity::{Length, LengthExt, Velocity, VelocityExt};

/// Satellite state in ECEF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State {
    /// Position in ECEF.
    pub position: Coordinate<Ecef>,
    /// Velocity in ECEF.
    pub velocity: VelocityVector<Ecef>,
    /// Eccentric anomaly at this time, radians. The clock's relativistic term
    /// (`F·e·√A·sin E`) needs it; returning it avoids solving Kepler twice. See
    /// [`correction`](crate::gnss::correction).
    pub eccentric_anomaly: f64,
}

/// Newton passes on Kepler's equation. Newton doubles the correct digits each
/// pass; four reach a float for GPS eccentricities, eight is margin.
const KEPLER_PASSES: usize = 8;

/// The eccentric anomaly and its rate per unit mean motion, by Newton's method.
fn kepler(mean_anomaly: f64, eccentricity: f64) -> (f64, f64) {
    let mut e_anomaly = mean_anomaly;
    for _ in 0..KEPLER_PASSES {
        let denominator = 1.0 - eccentricity * e_anomaly.cos();
        e_anomaly -= (e_anomaly - eccentricity * e_anomaly.sin() - mean_anomaly) / denominator;
    }
    let rate_per_mean_rate = 1.0 / (1.0 - eccentricity * e_anomaly.cos());
    (e_anomaly, rate_per_mean_rate)
}

/// Satellite state at `seconds_of_week` (GPS time of week; the week-boundary
/// wrap is handled).
#[must_use]
#[allow(clippy::similar_names)]
pub fn from_elements(orbit: &KeplerElements, seconds_of_week: f64) -> State {
    let dt = corrected_time_difference(seconds_of_week - orbit.t_oe);

    let a = orbit.sqrt_a * orbit.sqrt_a;
    let n_0 = (GM / (a * a * a)).sqrt();
    let n = n_0 + orbit.delta_n;

    let m = orbit.m_0 + n * dt;
    let e = orbit.e;
    let (e_anomaly, e_rate_per_n) = kepler(m, e);
    let e_dot = n * e_rate_per_n;

    let (sin_e, cos_e) = e_anomaly.sin_cos();
    let root = (1.0 - e * e).sqrt();
    let nu = (root * sin_e).atan2(cos_e - e);
    let nu_dot = e_dot * root / (1.0 - e * cos_e);

    let phi = nu + orbit.omega;
    let phi_dot = nu_dot;

    let (sin_2phi, cos_2phi) = (2.0 * phi).sin_cos();
    let du = orbit.c_us * sin_2phi + orbit.c_uc * cos_2phi;
    let dr = orbit.c_rs * sin_2phi + orbit.c_rc * cos_2phi;
    let di = orbit.c_is * sin_2phi + orbit.c_ic * cos_2phi;
    let du_dot = 2.0 * phi_dot * (orbit.c_us * cos_2phi - orbit.c_uc * sin_2phi);
    let dr_dot = 2.0 * phi_dot * (orbit.c_rs * cos_2phi - orbit.c_rc * sin_2phi);
    let di_dot = 2.0 * phi_dot * (orbit.c_is * cos_2phi - orbit.c_ic * sin_2phi);

    let u = phi + du;
    let r = a * (1.0 - e * cos_e) + dr;
    let i = orbit.i_0 + di + orbit.i_dot * dt;
    let u_dot = phi_dot + du_dot;
    let r_dot = a * e * sin_e * e_dot + dr_dot;
    let i_dot = orbit.i_dot + di_dot;

    let (sin_u, cos_u) = u.sin_cos();
    let x_orbital = r * cos_u;
    let y_orbital = r * sin_u;
    let x_orbital_dot = r_dot * cos_u - y_orbital * u_dot;
    let y_orbital_dot = r_dot * sin_u + x_orbital * u_dot;

    // Subtracting the Earth rate at t_oe, not t, makes the node Earth-fixed.
    let omega = orbit.omega_0 + (orbit.omega_dot - EARTH_RATE) * dt - EARTH_RATE * orbit.t_oe;
    let omega_dot = orbit.omega_dot - EARTH_RATE;

    let (sin_omega, cos_omega) = omega.sin_cos();
    let (sin_i, cos_i) = i.sin_cos();

    let position = Coordinate::<Ecef>::build(XyzComponents {
        x: Length::from_metres(x_orbital * cos_omega - y_orbital * cos_i * sin_omega),
        y: Length::from_metres(x_orbital * sin_omega + y_orbital * cos_i * cos_omega),
        z: Length::from_metres(y_orbital * sin_i),
    });

    let velocity = VelocityVector::<Ecef>::build(XyzComponents {
        x: Velocity::from_metres_per_second(
            x_orbital_dot * cos_omega - y_orbital_dot * cos_i * sin_omega
                + y_orbital * sin_i * sin_omega * i_dot
                - omega_dot * (x_orbital * sin_omega + y_orbital * cos_i * cos_omega),
        ),
        y: Velocity::from_metres_per_second(
            x_orbital_dot * sin_omega + y_orbital_dot * cos_i * cos_omega
                - omega_dot * (y_orbital * cos_i * sin_omega - x_orbital * cos_omega)
                - y_orbital * sin_i * cos_omega * i_dot,
        ),
        z: Velocity::from_metres_per_second(y_orbital_dot * sin_i + y_orbital * cos_i * i_dot),
    });

    State {
        position,
        velocity,
        eccentric_anomaly: e_anomaly,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        // Past any GPS eccentricity, so a solver that only just converges at
        // 0.02 is caught here.
        #[test]
        fn the_solved_anomaly_satisfies_the_equation_it_came_from(
            mean in -core::f64::consts::PI..core::f64::consts::PI,
            eccentricity in 0.0f64..0.5,
        ) {
            let (e_anomaly, _) = kepler(mean, eccentricity);
            let residual = e_anomaly - eccentricity * e_anomaly.sin() - mean;
            prop_assert!(
                residual.abs() < 1.0e-12,
                "e={eccentricity} M={mean}: E does not satisfy Kepler by {residual}"
            );
        }
    }

    #[test]
    fn a_circular_orbit_solves_to_the_mean_anomaly() {
        let (e_anomaly, rate) = kepler(1.234, 0.0);
        assert!((e_anomaly - 1.234).abs() < 1.0e-15);
        assert!(
            (rate - 1.0).abs() < 1.0e-15,
            "and it moves at the mean rate"
        );
    }
}
