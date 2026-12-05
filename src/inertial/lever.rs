//! The lever arm, and the small vector arithmetic of each Jacobian.
//!
//! A receiver reports the position and velocity of its *antenna*. The filter's
//! state is the inertial sensor's, metres away and in rotation with the
//! vehicle. One module, so the innovation's `C·r` and its derivative cannot
//! come from different expressions.
//!
//! The attitude and lever arm are frame-typed; the Jacobian blocks are nalgebra
//! matrices, the measurement model's own algebra.

use nalgebra::{Matrix3, Vector3};
use sguaba::AngularVelocity;
use sguaba::Vector;
use sguaba::math::Rotation;

use crate::frame::{Body, Ned, quaternion_of};

fn rotation(attitude: Rotation<Body, Ned>) -> Matrix3<f64> {
    quaternion_of(&attitude).to_rotation_matrix()
}

fn arm(lever_arm: Vector<Body>) -> Vector3<f64> {
    let c = lever_arm.to_cartesian();
    Vector3::new(c[0].value, c[1].value, c[2].value)
}

fn rate(angular_rate: AngularVelocity<Body>) -> Vector3<f64> {
    Vector3::from(angular_rate.to_radians_per_second())
}

/// The position of the antenna from the inertial sensor, navigation frame:
/// `C·r`. Subtract this from a measured position to compare it with the state.
pub fn offset_ned(attitude: Rotation<Body, Ned>, lever_arm: Vector<Body>) -> Vector3<f64> {
    rotation(attitude) * arm(lever_arm)
}

/// The antenna's velocity from the vehicle's rotation only, with the inertial
/// sensor as the origin: `C·(ω × r)`.
///
/// `angular_rate` is the body's rotation **in the navigation frame**, and not
/// the raw gyroscope measurement.
pub fn velocity_ned(
    attitude: Rotation<Body, Ned>,
    lever_arm: Vector<Body>,
    angular_rate: AngularVelocity<Body>,
) -> Vector3<f64> {
    rotation(attitude) * rate(angular_rate).cross(&arm(lever_arm))
}

/// The tilt block of a position measurement's Jacobian: `−[(C·r)×]`. The error
/// is true minus nominal, which gives the sign.
pub fn position_tilt_block(attitude: Rotation<Body, Ned>, lever_arm: Vector<Body>) -> Matrix3<f64> {
    -offset_ned(attitude, lever_arm).cross_matrix()
}

/// The tilt block of a velocity measurement's Jacobian: `−[(C·(ω × r))×]`. On a
/// fifteen-metre masthead, a vessel that rolls eight degrees on a seven-second
/// period moves the antenna at more than a metre a second.
pub fn velocity_tilt_block(
    attitude: Rotation<Body, Ned>,
    lever_arm: Vector<Body>,
    angular_rate: AngularVelocity<Body>,
) -> Matrix3<f64> {
    -velocity_ned(attitude, lever_arm, angular_rate).cross_matrix()
}

/// The gyro-bias block of a velocity measurement's Jacobian: `C·[r×]`. What
/// makes the gyroscope bias observable from GNSS velocity, and zero with no
/// arm.
pub fn velocity_gyro_bias_block(
    attitude: Rotation<Body, Ned>,
    lever_arm: Vector<Body>,
) -> Matrix3<f64> {
    rotation(attitude) * arm(lever_arm).cross_matrix()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{attitude_from_euler_ned, body_lever, body_rate};
    use core::f64::consts::FRAC_PI_2;

    fn close(got: Vector3<f64>, want: [f64; 3]) {
        for axis in 0..3 {
            assert!(
                (got[axis] - want[axis]).abs() < 1e-9,
                "axis {axis}: {} vs {}",
                got[axis],
                want[axis]
            );
        }
    }

    #[test]
    fn a_level_north_platform_leaves_the_arm_in_place() {
        let offset = offset_ned(
            attitude_from_euler_ned(0.0, 0.0, 0.0),
            body_lever([3.0, 0.0, 0.0]),
        );
        close(offset, [3.0, 0.0, 0.0]);
    }

    #[test]
    fn a_quarter_turn_east_puts_a_forward_arm_east() {
        let offset = offset_ned(
            attitude_from_euler_ned(0.0, 0.0, FRAC_PI_2),
            body_lever([3.0, 0.0, 0.0]),
        );
        close(offset, [0.0, 3.0, 0.0]);
    }

    #[test]
    fn no_arm_is_no_offset() {
        let offset = offset_ned(
            attitude_from_euler_ned(0.2, -0.1, 1.0),
            body_lever([0.0; 3]),
        );
        close(offset, [0.0; 3]);
    }

    #[test]
    fn the_masthead_swings_east_with_the_turn() {
        // Yaw 1 rad/s, forward arm 2 m: the antenna moves east at 2 m/s.
        let swing = velocity_ned(
            attitude_from_euler_ned(0.0, 0.0, 0.0),
            body_lever([2.0, 0.0, 0.0]),
            body_rate([0.0, 0.0, 1.0]),
        );
        close(swing, [0.0, 2.0, 0.0]);
    }

    #[test]
    fn no_rotation_is_no_swing() {
        let swing = velocity_ned(
            attitude_from_euler_ned(0.1, 0.2, 0.3),
            body_lever([5.0, 1.0, -2.0]),
            body_rate([0.0; 3]),
        );
        close(swing, [0.0; 3]);
    }

    #[test]
    fn the_position_tilt_block_is_the_skew_of_the_offset() {
        let attitude = attitude_from_euler_ned(0.1, -0.2, 0.7);
        let arm = body_lever([4.0, 1.0, -0.5]);
        let block = position_tilt_block(attitude, arm);
        assert!(
            (block + block.transpose()).amax() < 1e-12,
            "not skew: {block}"
        );
        let expect = -offset_ned(attitude, arm).cross_matrix();
        assert!((block - expect).amax() < 1e-12);
    }

    #[test]
    fn a_gyro_bias_block_is_zero_without_an_arm() {
        let block =
            velocity_gyro_bias_block(attitude_from_euler_ned(0.0, 0.0, 1.2), body_lever([0.0; 3]));
        assert!(block.amax() < 1e-12, "{block}");
    }
}
