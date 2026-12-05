//! How the fifteen errors move, and how much uncertainty an interval adds.
//!
//! A position fix constrains three of the fifteen directly. The other twelve
//! come through the couplings in [`transition`]. A vehicle at constant heading
//! and speed cannot separate heading error from lateral accelerometer bias.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use nalgebra::{Matrix3, Vector3};
use sguaba::vector::AccelerationVector;

use crate::constants::EARTH_RATE;
use crate::estimation::{Matrix, StateGroup};
use crate::frame::{Ned, quaternion_of};
use crate::geodesy::wgs84::{
    Curvature, ECCENTRICITY_SQUARED, SEMI_MAJOR_AXIS, normal_gravity_gradient,
};
use crate::inertial::Nominal;
use crate::inertial::states::Block::{AccelBias, Attitude, GyroBias, Position, Velocity};
use crate::inertial::states::{Pinson15, StateBlocks};
use crate::quantity::{AngleExt, LengthExt};

const STATES: usize = Pinson15::WIDTH;

/// How much uncertainty the filter gives its own model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Noise {
    /// Velocity random walk from accelerometer noise, m/s²/√Hz.
    pub accel_noise: f64,
    /// Angular random walk from gyroscope noise, rad/s/√Hz.
    pub gyro_noise: f64,
    /// Accelerometer bias random-walk rate, m/s²/√s.
    pub accel_bias_walk: f64,
    /// Gyroscope bias random-walk rate, rad/s/√s.
    pub gyro_bias_walk: f64,
}

impl Default for Noise {
    /// About a tactical-grade device, and pessimistic.
    fn default() -> Self {
        Self {
            accel_noise: 1.0e-3,
            gyro_noise: 1.0e-4,
            accel_bias_walk: 1.0e-5,
            gyro_bias_walk: 1.0e-7,
        }
    }
}

/// The state transition matrix over one interval, first order: `I + A·dt`.
///
/// `A` is the Jacobian of [`Nominal::propagate`](crate::inertial::Nominal::propagate)
/// about `nominal`, the full Pinson error dynamics.
///
/// `specific_force` is **in NED and bias-corrected**: `C_bn(f_meas - b_accel)`,
/// the quantity the mechanisation integrated.
pub fn transition(nominal: &Nominal, specific_force: AccelerationVector<Ned>, dt: f64) -> Matrix {
    let mut a = Matrix::zeros(STATES, STATES);

    let c_bn = quaternion_of(&nominal.attitude).to_rotation_matrix();
    let v = {
        let c = nominal.velocity.to_cartesian();
        Vector3::new(c[0].value, c[1].value, c[2].value)
    };
    let f = {
        let c = specific_force.to_cartesian();
        Vector3::new(c[0].value, c[1].value, c[2].value)
    };
    let latitude = nominal.position.latitude();
    let phi = latitude.as_radians();
    let height = nominal.position.altitude().as_metres();
    let curvature = Curvature::at(latitude);
    let (m_plus_h, n_plus_h) = (
        curvature.meridian + height,
        curvature.prime_vertical + height,
    );

    let w_ie = nominal.earth_rate_raw();
    let w_en = nominal.transport_rate_raw();
    let v_skew = v.cross_matrix();

    // Gradients of the Earth rate, the transport rate, and gravity. The
    // velocity gradient of the transport rate is exact. The position gradients
    // are in latitude; longitude is invariant.
    let d_wen_dv = transport_rate_by_velocity(phi, m_plus_h, n_plus_h);
    let d_wie_dphi = Vector3::new(-EARTH_RATE * phi.sin(), 0.0, -EARTH_RATE * phi.cos());
    let d_wen_dphi = transport_rate_by_latitude(phi, v, m_plus_h, n_plus_h);
    let d_wen_dh = Vector3::new(
        -v.y / (n_plus_h * n_plus_h),
        v.x / (m_plus_h * m_plus_h),
        v.y * phi.tan() / (n_plus_h * n_plus_h),
    );
    let (d_gamma_dphi, d_gamma_dh) = normal_gravity_gradient(latitude, nominal.position.altitude());
    let disturbance = nominal.gravity_disturbance;
    let d_g_dphi = Vector3::new(
        -disturbance.xi * d_gamma_dphi,
        -disturbance.eta * d_gamma_dphi,
        d_gamma_dphi,
    );
    let d_g_dh = Vector3::new(
        -disturbance.xi * d_gamma_dh,
        -disturbance.eta * d_gamma_dh,
        d_gamma_dh,
    );

    // Position error rate equals the velocity error. The position-to-position
    // block is the navigation-frame rotation and the curvature terms.
    a.set_block(Position, Velocity, Matrix3::identity());
    a.set_block(
        Position,
        Position,
        position_feedback(phi, v, m_plus_h, n_plus_h),
    );

    // Tilt couples the specific force into velocity error. The accelerometer
    // bias couples through the body-to-navigation rotation, negated because the
    // mechanisation subtracts the estimated bias.
    a.set_block(Velocity, Attitude, -f.cross_matrix());
    a.set_block(Velocity, AccelBias, -c_bn);
    // Coriolis and transport terms on the velocity error, with the velocity's
    // effect on the transport rate.
    a.set_block(
        Velocity,
        Velocity,
        -(w_ie * 2.0 + w_en).cross_matrix() + v_skew * d_wen_dv,
    );
    // Schuler feedback: a position error changes gravity and the rotation rates.
    a.set_block(
        Velocity,
        Position,
        position_gradient(d_g_dphi, d_g_dh, m_plus_h)
            + v_skew * position_gradient(d_wie_dphi * 2.0 + d_wen_dphi, d_wen_dh, m_plus_h),
    );

    // The navigation-frame rate rotates the tilt error. The gyroscope bias
    // couples through the body-to-navigation rotation.
    a.set_block(Attitude, Attitude, -(w_ie + w_en).cross_matrix());
    a.set_block(Attitude, GyroBias, -c_bn);
    // Gyrocompassing: a velocity or position error changes the computed
    // navigation rate that the tilt follows.
    a.set_block(Attitude, Velocity, -d_wen_dv);
    a.set_block(
        Attitude,
        Position,
        -position_gradient(d_wie_dphi + d_wen_dphi, d_wen_dh, m_plus_h),
    );

    Matrix::identity(STATES, STATES) + a * dt
}

/// `∂ω_en/∂v`, the transport rate's dependence on north-east-down velocity.
fn transport_rate_by_velocity(phi: f64, m_plus_h: f64, n_plus_h: f64) -> Matrix3<f64> {
    Matrix3::new(
        0.0,
        1.0 / n_plus_h,
        0.0,
        -1.0 / m_plus_h,
        0.0,
        0.0,
        0.0,
        -phi.tan() / n_plus_h,
        0.0,
    )
}

/// `∂ω_en/∂latitude`, through the radii of curvature and the `tan φ` term.
fn transport_rate_by_latitude(
    phi: f64,
    v: Vector3<f64>,
    m_plus_h: f64,
    n_plus_h: f64,
) -> Vector3<f64> {
    let w = 1.0 - ECCENTRICITY_SQUARED * phi.sin() * phi.sin();
    let d_sin2 = 2.0 * phi.sin() * phi.cos();
    let a = SEMI_MAJOR_AXIS;
    // dN/dφ and dM/dφ for N = a/√w, M = a(1−e²)/w^{3/2}.
    let d_n = a * ECCENTRICITY_SQUARED * d_sin2 / (2.0 * w * w.sqrt());
    let d_m =
        1.5 * a * (1.0 - ECCENTRICITY_SQUARED) * ECCENTRICITY_SQUARED * d_sin2 / (w * w * w.sqrt());
    Vector3::new(
        -v.y / (n_plus_h * n_plus_h) * d_n,
        v.x / (m_plus_h * m_plus_h) * d_m,
        -v.y / phi.cos().powi(2) / n_plus_h + v.y * phi.tan() / (n_plus_h * n_plus_h) * d_n,
    )
}

/// `∂ṗ/∂p`, the position-error feedback from the navigation-frame rotation and
/// the curvature change along the track. The meridian gradient cancels; only
/// the prime-vertical gradient `dN/dφ` remains.
fn position_feedback(phi: f64, v: Vector3<f64>, m_plus_h: f64, n_plus_h: f64) -> Matrix3<f64> {
    let (sin, cos, tan) = (phi.sin(), phi.cos(), phi.tan());
    let latitude_rate = v.x / m_plus_h;
    let longitude_rate = v.y / (n_plus_h * cos);
    let w = 1.0 - ECCENTRICITY_SQUARED * sin * sin;
    let d_n = SEMI_MAJOR_AXIS * ECCENTRICITY_SQUARED * 2.0 * sin * cos / (2.0 * w * w.sqrt());
    Matrix3::new(
        -v.z / m_plus_h,
        0.0,
        v.x / m_plus_h,
        -longitude_rate * (cos * d_n - n_plus_h * sin) / m_plus_h,
        (d_n * latitude_rate - v.z) / n_plus_h - latitude_rate * tan,
        longitude_rate * cos,
        0.0,
        0.0,
        0.0,
    )
}

/// A north-east-down position gradient from the latitude and height partials.
/// Longitude is invariant, so the east column is zero; north is `1/(M+h)` of
/// the latitude partial and down is the negated height partial.
fn position_gradient(d_dphi: Vector3<f64>, d_dh: Vector3<f64>, m_plus_h: f64) -> Matrix3<f64> {
    Matrix3::from_columns(&[d_dphi / m_plus_h, Vector3::zeros(), -d_dh])
}

/// How much uncertainty one interval adds. The noise is isotropic, so no
/// body-to-navigation rotation is needed: `C (σ² I) Cᵀ` is `σ² I`. Anisotropic
/// noise would need the rotation and a `C_bn` argument.
pub fn process_noise(noise: Noise, dt: f64) -> Matrix {
    let mut q = Matrix::zeros(STATES, STATES);

    let accel = noise.accel_noise * noise.accel_noise * dt;
    let gyro = noise.gyro_noise * noise.gyro_noise * dt;
    // The bias states are in the body frame, where the filter estimates them,
    // so these blocks need no rotation even when the walk is anisotropic.
    let accel_walk = noise.accel_bias_walk * noise.accel_bias_walk * dt;
    let gyro_walk = noise.gyro_bias_walk * noise.gyro_bias_walk * dt;

    q.set_block(Velocity, Velocity, Matrix3::identity() * accel);
    q.set_block(Attitude, Attitude, Matrix3::identity() * gyro);
    q.set_block(AccelBias, AccelBias, Matrix3::identity() * accel_walk);
    q.set_block(GyroBias, GyroBias, Matrix3::identity() * gyro_walk);

    q
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::Vector;
    use crate::frame::{
        attitude_from_euler_ned, body_acceleration, body_rate, ned_acceleration, ned_velocity,
    };
    use crate::geodesy::wgs84::wgs84;
    use crate::inertial::Correction;
    use crate::inertial::states::{ImuBiasStates, PinsonStates};

    const POSITION_OFFSET: usize = <Pinson15 as PinsonStates>::NED_POSITION_ERROR;
    const VELOCITY_OFFSET: usize = <Pinson15 as PinsonStates>::NED_VELOCITY_ERROR;
    const ATTITUDE_OFFSET: usize = <Pinson15 as PinsonStates>::NED_TILT_ERROR;
    const ACCEL_BIAS_OFFSET: usize = <Pinson15 as ImuBiasStates>::ACCEL_BIAS;
    const GYRO_BIAS_OFFSET: usize = <Pinson15 as ImuBiasStates>::GYRO_BIAS;

    /// Moving fast at a high latitude and not level, so every coupling term is
    /// non-zero and large enough to resolve.
    fn reference() -> Nominal {
        let mut state = Nominal::at(wgs84(70.0, 10.0, 1000.0));
        state.velocity = ned_velocity([250.0, -80.0, 3.0]);
        state.attitude = attitude_from_euler_ned(0.1, -0.05, 0.8);
        state.accel_bias = body_acceleration([0.01, -0.02, 0.005]);
        state.gyro_bias = body_rate([1e-4, -2e-4, 5e-5]);
        state
    }

    /// The transition about `nominal`, with the specific force de-biased and
    /// rotated into north-east-down first, as the mechanisation does.
    fn phi(nominal: &Nominal, specific_force: [f64; 3], dt: f64) -> Matrix {
        let c_bn = quaternion_of(&nominal.attitude).to_rotation_matrix();
        let bias = nominal.accel_bias.to_cartesian();
        let debiased = Vector3::new(
            specific_force[0] - bias[0].value,
            specific_force[1] - bias[1].value,
            specific_force[2] - bias[2].value,
        );
        let f_ned = c_bn * debiased;
        transition(
            nominal,
            ned_acceleration([f_ned[0], f_ned[1], f_ned[2]]),
            dt,
        )
    }

    fn unit(index: usize, size: f64) -> Correction {
        let mut error = Correction::default();
        let slot = match index {
            i if i < VELOCITY_OFFSET => &mut error.position,
            i if i < ATTITUDE_OFFSET => &mut error.velocity,
            i if i < ACCEL_BIAS_OFFSET => &mut error.attitude,
            i if i < GYRO_BIAS_OFFSET => &mut error.accel_bias,
            _ => &mut error.gyro_bias,
        };
        slot[index % 3] = size;
        error
    }

    fn as_vector(error: &Correction) -> Vector {
        let mut v = Vector::zeros(STATES);
        for axis in 0..3 {
            v[POSITION_OFFSET + axis] = error.position[axis];
            v[VELOCITY_OFFSET + axis] = error.velocity[axis];
            v[ATTITUDE_OFFSET + axis] = error.attitude[axis];
            v[ACCEL_BIAS_OFFSET + axis] = error.accel_bias[axis];
            v[GYRO_BIAS_OFFSET + axis] = error.gyro_bias[axis];
        }
        v
    }

    #[test]
    fn a_velocity_error_feeds_a_position_error() {
        let phi = phi(&reference(), [0.0, 0.0, -9.8], 0.5);
        assert!((phi.block(Position, Velocity) - Matrix3::identity() * 0.5).amax() < 1e-15);
    }

    #[test]
    fn a_tilt_tips_the_specific_force_into_velocity() {
        let dt = 0.1;
        let level = Nominal::at(wgs84(0.0, 0.0, 0.0));
        let g = 9.806_65;
        let phi = phi(&level, [0.0, 0.0, -g], dt);
        // The specific force a level, still platform reports is +g up, −g down.
        let expect = -Vector3::new(0.0, 0.0, -g).cross_matrix() * dt;
        assert!((phi.block(Velocity, Attitude) - expect).amax() < 1e-9);
    }

    /// The transition is the Jacobian of `propagate`: compounding it over an
    /// interval predicts the divergence of a perturbed state from the reference.
    /// Four minutes at a high latitude exercises the Coriolis, transport, and
    /// Schuler terms; a wrong sign on any of them fails here.
    #[test]
    fn the_transition_predicts_the_propagated_error() {
        let specific_force = [0.3, -0.7, -9.5];
        let angular_rate = [0.004, -0.002, 0.006];
        let dt = 0.02;
        let steps = 12_000; // 240 s

        let sizes = [
            (POSITION_OFFSET, 100.0),
            (VELOCITY_OFFSET, 3.0),
            (ATTITUDE_OFFSET, 2e-3),
            (ACCEL_BIAS_OFFSET, 2e-3),
            (GYRO_BIAS_OFFSET, 2e-5),
        ];

        for (base, size) in sizes {
            for axis in 0..3 {
                let index = base + axis;
                let mut nominal = reference();
                let mut perturbed = reference();
                perturbed.correct(&unit(index, size));
                let mut predicted = as_vector(&unit(index, size));

                for _ in 0..steps {
                    predicted = phi(&nominal, specific_force, dt) * predicted;
                    nominal.propagate(
                        body_acceleration(specific_force),
                        body_rate(angular_rate),
                        dt,
                    );
                    perturbed.propagate(
                        body_acceleration(specific_force),
                        body_rate(angular_rate),
                        dt,
                    );
                }

                let actual = as_vector(&perturbed.difference_from(&nominal));
                for row in 0..STATES {
                    let scale = size.max(actual[row].abs()).max(predicted[row].abs());
                    let error = (actual[row] - predicted[row]).abs();
                    assert!(
                        error < scale * 0.03,
                        "perturbing {index} by {size}: state {row} is {} but predicted {} \
                         (off {error:e})",
                        actual[row],
                        predicted[row]
                    );
                }
            }
        }
    }

    #[test]
    fn process_noise_is_diagonal_and_scales_with_the_interval() {
        let noise = Noise::default();
        let one = process_noise(noise, 1.0);
        let two = process_noise(noise, 2.0);
        let velocity = one.block(Velocity, Velocity)[(0, 0)];
        assert!((velocity - noise.accel_noise * noise.accel_noise).abs() < 1e-18);
        assert!((two.block(Velocity, Velocity)[(0, 0)] - 2.0 * velocity).abs() < 1e-18);
        assert!((one.clone() - one.transpose()).amax() < 1e-30);
        for i in 0..STATES {
            for j in 0..STATES {
                if i != j {
                    assert!(one[(i, j)] == 0.0);
                }
            }
        }
    }
}
