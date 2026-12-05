//! The nominal strapdown state and its inertial propagation.
//!
//! Models Earth rotation and the transport rate. It has no coning or sculling
//! correction, so it needs full-rate, device-compensated samples.
//!
//! The state carries its frame in the type. The mechanisation inside works on
//! plain north-east-down and body vectors, because it needs angular rates and
//! cross products that a displacement-vector algebra does not express.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use nalgebra::Vector3;
use sguaba::AngularVelocity;
use sguaba::math::Rotation;
use sguaba::systems::{FrdComponents, NedComponents};
use sguaba::vector::{AccelerationVector, VelocityVector};

use uom::si::acceleration::meter_per_second_squared;
use uom::si::f64::Acceleration;

use crate::frame::{Body, Ned, Wgs84, quaternion_of, rotation_of};
use crate::geodesy::wgs84::{Curvature, move_ned, normal_gravity};
use crate::quantity::{AngleExt, LengthExt, Quaternion, Velocity, VelocityExt};

/// Earth's rotation rate, rad/s (WGS-84).
pub use crate::constants::EARTH_RATE;

/// The strapdown state, before any filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nominal {
    /// Geodetic position.
    pub position: Wgs84,
    /// Velocity in north-east-down.
    pub velocity: VelocityVector<Ned>,
    /// The body in the north-east-down frame.
    pub attitude: Rotation<Body, Ned>,
    /// Accelerometer bias, body frame.
    pub accel_bias: AccelerationVector<Body>,
    /// Gyroscope bias, body frame.
    pub gyro_bias: AngularVelocity<Body>,
    /// Zero unless something has looked it up. See [`GravityDisturbance`].
    pub gravity_disturbance: GravityDisturbance,
}

/// Gravity's departure from normal gravity at a place. The deflection of the
/// vertical tilts the gravity vector; unmodelled, it leaks into accelerometer
/// bias.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GravityDisturbance {
    /// North-south deflection of the vertical, radians, positive north.
    pub xi: f64,
    /// East-west deflection of the vertical, radians, positive east.
    pub eta: f64,
    /// `g_true − gamma` on the down axis, m/s², positive where gravity is
    /// stronger. Zero unless a dataset provides it.
    pub down: f64,
}

fn ned_velocity(v: Vector3<f64>) -> VelocityVector<Ned> {
    VelocityVector::<Ned>::build(NedComponents {
        north: Velocity::from_metres_per_second(v.x),
        east: Velocity::from_metres_per_second(v.y),
        down: Velocity::from_metres_per_second(v.z),
    })
}

fn ned_velocity_raw(v: &VelocityVector<Ned>) -> Vector3<f64> {
    let c = v.to_cartesian();
    Vector3::new(c[0].value, c[1].value, c[2].value)
}

fn body_acceleration(a: Vector3<f64>) -> AccelerationVector<Body> {
    AccelerationVector::<Body>::build(FrdComponents {
        front: Acceleration::new::<meter_per_second_squared>(a.x),
        right: Acceleration::new::<meter_per_second_squared>(a.y),
        down: Acceleration::new::<meter_per_second_squared>(a.z),
    })
}

fn body_acceleration_raw(a: &AccelerationVector<Body>) -> Vector3<f64> {
    let c = a.to_cartesian();
    Vector3::new(c[0].value, c[1].value, c[2].value)
}

/// A body-frame angular rate as a plain vector, rad/s.
fn angular_rate_raw<F>(w: &AngularVelocity<F>) -> Vector3<f64> {
    Vector3::from(w.to_radians_per_second())
}

/// A body-frame angular rate from a plain vector, rad/s.
fn angular_rate<F>(w: Vector3<f64>) -> AngularVelocity<F> {
    AngularVelocity::from_radians_per_second([w.x, w.y, w.z])
}

impl Nominal {
    /// At rest, level, north heading.
    pub fn at(position: Wgs84) -> Self {
        Self {
            position,
            velocity: ned_velocity(Vector3::zeros()),
            attitude: rotation_of(Quaternion::IDENTITY),
            accel_bias: body_acceleration(Vector3::zeros()),
            gyro_bias: AngularVelocity::from_radians_per_second([0.0; 3]),
            gravity_disturbance: GravityDisturbance::default(),
        }
    }

    pub(crate) fn earth_rate_raw(&self) -> Vector3<f64> {
        let lat = self.position.latitude().as_radians();
        Vector3::new(EARTH_RATE * lat.cos(), 0.0, -EARTH_RATE * lat.sin())
    }

    pub(crate) fn transport_rate_raw(&self) -> Vector3<f64> {
        let curvature = Curvature::at(self.position.latitude());
        let h = self.position.altitude().as_metres();
        let lat = self.position.latitude().as_radians();
        let v = ned_velocity_raw(&self.velocity);

        Vector3::new(
            v.y / (curvature.prime_vertical + h),
            -v.x / (curvature.meridian + h),
            -v.y * lat.tan() / (curvature.prime_vertical + h),
        )
    }

    fn gravity_raw(&self) -> Vector3<f64> {
        let gamma = normal_gravity(self.position.latitude(), self.position.altitude());
        let d = self.gravity_disturbance;
        Vector3::new(-gamma * d.xi, -gamma * d.eta, gamma + d.down)
    }

    /// Earth's rotation in the local-level frame.
    pub fn earth_rate_ned(&self) -> AngularVelocity<Ned> {
        angular_rate(self.earth_rate_raw())
    }

    /// Rate at which the local-level frame turns as the vehicle moves.
    pub fn transport_rate_ned(&self) -> AngularVelocity<Ned> {
        angular_rate(self.transport_rate_raw())
    }

    /// Gravity as a north-east-down vector: normal gravity plus the disturbance.
    pub fn gravity_ned(&self) -> AccelerationVector<Ned> {
        let g = self.gravity_raw();
        AccelerationVector::<Ned>::build(NedComponents {
            north: Acceleration::new::<meter_per_second_squared>(g.x),
            east: Acceleration::new::<meter_per_second_squared>(g.y),
            down: Acceleration::new::<meter_per_second_squared>(g.z),
        })
    }

    /// The body's rotation relative to north-east-down: the gyro reading minus
    /// Earth and transport rates.
    pub fn body_rate_relative_to_ned(&self, rate: AngularVelocity<Body>) -> AngularVelocity<Body> {
        let w_b = angular_rate_raw(&rate) - angular_rate_raw(&self.gyro_bias);
        let w_ned = self.earth_rate_raw() + self.transport_rate_raw();
        let c_bn = quaternion_of(&self.attitude).to_rotation_matrix();
        angular_rate(w_b - c_bn.transpose() * w_ned)
    }

    /// Propagate by `dt` seconds. `specific_force` and `angular_rate` are
    /// body-frame measurements; their biases are removed here.
    pub fn propagate(
        &mut self,
        specific_force: AccelerationVector<Body>,
        rate: AngularVelocity<Body>,
        dt: f64,
    ) {
        if !(dt.is_finite() && dt > 0.0) {
            return;
        }

        let f_b = body_acceleration_raw(&specific_force) - body_acceleration_raw(&self.accel_bias);
        let w_b = angular_rate_raw(&rate) - angular_rate_raw(&self.gyro_bias);

        let w_ned = self.earth_rate_raw() + self.transport_rate_raw();
        let attitude = quaternion_of(&self.attitude);
        let c_bn = attitude.to_rotation_matrix();
        let w_body_rel_ned = w_b - c_bn.transpose() * w_ned;

        // Velocity on the start-of-step attitude.
        let a_ned = c_bn * f_b + self.gravity_raw();
        // Coriolis: 2·Earth + transport.
        let rotation = self.earth_rate_raw() * 2.0 + self.transport_rate_raw();
        let velocity = ned_velocity_raw(&self.velocity);
        let coriolis = rotation.cross(&velocity);

        let after = velocity + (a_ned - coriolis) * dt;

        // Trapezoidal in velocity.
        let mean = (velocity + after) / 2.0;

        self.position = move_ned(&self.position, mean.x * dt, mean.y * dt, mean.z * dt);
        self.velocity = ned_velocity(after);
        self.attitude = rotation_of(rotate(attitude, w_body_rel_ned * dt));
    }

    /// Apply an error-state correction (true − nominal) and reset it.
    pub fn correct(&mut self, error: &Correction) {
        self.position = move_ned(
            &self.position,
            error.position[0],
            error.position[1],
            error.position[2],
        );
        self.velocity =
            ned_velocity(ned_velocity_raw(&self.velocity) + Vector3::from(error.velocity));
        self.accel_bias = body_acceleration(
            body_acceleration_raw(&self.accel_bias) + Vector3::from(error.accel_bias),
        );
        self.gyro_bias =
            angular_rate(angular_rate_raw(&self.gyro_bias) + Vector3::from(error.gyro_bias));

        // Navigation-frame rotation: left-multiply.
        self.attitude = rotation_of(rotate_left(
            quaternion_of(&self.attitude),
            Vector3::from(error.attitude),
        ));
    }

    /// The error of `self` against `reference`; the inverse of [`correct`](Self::correct).
    pub fn difference_from(&self, reference: &Self) -> Correction {
        let curvature = Curvature::at(reference.position.latitude());
        let h = reference.position.altitude().as_metres();
        let d_lat =
            self.position.latitude().as_radians() - reference.position.latitude().as_radians();
        // Shortest signed longitude difference, so a pair straddling the
        // antimeridian differs by a small angle.
        let d_lon = {
            let raw = self.position.longitude().as_radians()
                - reference.position.longitude().as_radians();
            raw.sin().atan2(raw.cos())
        };

        // Left, to match `correct`.
        let delta = compose(
            quaternion_of(&self.attitude),
            conjugate(quaternion_of(&reference.attitude)),
        );
        let attitude = to_rotation_vector(delta);
        let velocity = ned_velocity_raw(&self.velocity) - ned_velocity_raw(&reference.velocity);
        let accel_bias =
            body_acceleration_raw(&self.accel_bias) - body_acceleration_raw(&reference.accel_bias);
        let gyro_bias = angular_rate_raw(&self.gyro_bias) - angular_rate_raw(&reference.gyro_bias);

        Correction {
            position: [
                d_lat * (curvature.meridian + h),
                d_lon
                    * (curvature.prime_vertical + h)
                    * reference.position.latitude().as_radians().cos(),
                -(self.position.altitude().as_metres() - h),
            ],
            velocity: velocity.into(),
            attitude: attitude.into(),
            accel_bias: accel_bias.into(),
            gyro_bias: gyro_bias.into(),
        }
    }
}

fn conjugate(q: Quaternion) -> Quaternion {
    Quaternion::new(q.w, -q.x, -q.y, -q.z)
}

/// A quaternion as the rotation vector that produced it.
fn to_rotation_vector(q: Quaternion) -> Vector3<f64> {
    // Shortest path: an error state means the small rotation, not the one 2π
    // away from it.
    let q = if q.w < 0.0 {
        Quaternion::new(-q.w, -q.x, -q.y, -q.z)
    } else {
        q
    };
    let vector = (q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    if vector < 1e-15 {
        return Vector3::zeros();
    }
    let angle = 2.0 * vector.atan2(q.w);
    let k = angle / vector;
    Vector3::new(q.x * k, q.y * k, q.z * k)
}

/// One error-state correction, in the sequence the filter's state vector uses.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Correction {
    /// North, east, down, metres.
    pub position: [f64; 3],
    /// North, east, down, m/s.
    pub velocity: [f64; 3],
    /// Small-angle rotation of the navigation frame, radians.
    pub attitude: [f64; 3],
    /// Accelerometer bias error, body, m/s².
    pub accel_bias: [f64; 3],
    /// Gyroscope bias error, body, rad/s.
    pub gyro_bias: [f64; 3],
}

/// Rotate `q` by a small rotation vector expressed in the **body** frame.
fn rotate(q: Quaternion, rotation: Vector3<f64>) -> Quaternion {
    compose(q, from_rotation_vector(rotation))
}

/// Rotate `q` by a small rotation vector expressed in the **navigation** frame.
fn rotate_left(q: Quaternion, rotation: Vector3<f64>) -> Quaternion {
    compose(from_rotation_vector(rotation), q)
}

/// A rotation vector as a quaternion, in the accurate form: a filter that a
/// caller reset can hand over a large correction.
fn from_rotation_vector(v: Vector3<f64>) -> Quaternion {
    let angle = v.norm();
    if angle < 1e-15 {
        return Quaternion::IDENTITY;
    }
    let half = angle / 2.0;
    let k = half.sin() / angle;
    Quaternion::new(half.cos(), v.x * k, v.y * k, v.z * k)
}

/// Hamilton product, scalar-first, renormalised each time: a quaternion that is
/// not unit produces a matrix that scales and rotates.
fn compose(a: Quaternion, b: Quaternion) -> Quaternion {
    Quaternion::new(
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    )
    .normalised()
    .unwrap_or(Quaternion::IDENTITY)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geodesy::wgs84::wgs84;

    fn level_at(lat: f64) -> Nominal {
        Nominal::at(wgs84(lat, 0.0, 0.0))
    }

    fn accel(a: [f64; 3]) -> AccelerationVector<Body> {
        body_acceleration(Vector3::from(a))
    }

    fn rate(w: [f64; 3]) -> AngularVelocity<Body> {
        AngularVelocity::from_radians_per_second(w)
    }

    /// A positive `xi` leans north, so gravity's north component is negative.
    #[test]
    fn a_deflection_tilts_gravity_against_the_lean_of_the_plumb_line() {
        let mut state = level_at(0.0);
        let gamma = normal_gravity(state.position.latitude(), state.position.altitude());

        // Ten arcseconds north, ordinary away from mountains.
        let xi = 10.0 / 206_264.806_247_096_36;
        state.gravity_disturbance = GravityDisturbance {
            xi,
            eta: 0.0,
            down: 0.0,
        };

        let g = state.gravity_raw();
        assert!(
            g[0] < 0.0,
            "a plumb line leaning north means gravity pulls south, got {}",
            g[0]
        );
        assert!(
            (g[0] + gamma * xi).abs() < 1e-12,
            "the north component is −gamma·xi, got {}",
            g[0]
        );
        assert_eq!(g[1], 0.0, "no east deflection was given");

        let magnitude = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        assert!(
            (magnitude - gamma).abs() < gamma * 1e-8,
            "tilting gravity must not change its size"
        );
    }

    /// `g_true − gamma`, so a positive one is a stronger field.
    #[test]
    fn a_positive_disturbance_makes_gravity_stronger() {
        let mut state = level_at(0.0);
        let gamma = normal_gravity(state.position.latitude(), state.position.altitude());

        state.gravity_disturbance = GravityDisturbance {
            xi: 0.0,
            eta: 0.0,
            down: 50e-5,
        };

        let g = state.gravity_raw();
        assert!(g[2] > gamma, "stronger, not weaker: {} vs {gamma}", g[2]);
        assert!((g[2] - gamma - 50e-5).abs() < 1e-12);
    }

    /// An accelerometer at rest reads −g on down and the mechanisation adds it back.
    #[test]
    fn a_stationary_platform_does_not_move() {
        let mut state = level_at(0.0);
        let g = normal_gravity(state.position.latitude(), state.position.altitude());
        let start = state.position;

        for _ in 0..2_000 {
            let earth = state.earth_rate_raw();
            let c_bn = quaternion_of(&state.attitude).to_rotation_matrix();
            let in_body = c_bn.transpose() * earth;
            state.propagate(accel([0.0, 0.0, -g]), angular_rate(in_body), 0.005);
        }

        let speed = ned_velocity_raw(&state.velocity).norm();
        assert!(speed < 1e-6, "should not be moving, is doing {speed} m/s");
        assert!(
            (state.position.altitude().as_metres() - start.altitude().as_metres()).abs() < 1e-6
        );
    }

    #[test]
    fn earth_rotation_is_accounted_for() {
        let state = level_at(0.0);
        let rate = state.earth_rate_raw();

        assert!((rate[0] - EARTH_RATE).abs() < 1e-12, "{rate:?}");
        assert!(rate[2].abs() < 1e-12, "{rate:?}");

        let polar = level_at(90.0).earth_rate_raw();
        assert!((polar[2] + EARTH_RATE).abs() < 1e-12, "{polar:?}");
        assert!(polar[0].abs() < 1e-12, "{polar:?}");

        let per_minute = (EARTH_RATE * 60.0).to_degrees();
        assert!((per_minute - 0.25).abs() < 0.01, "{per_minute}");
    }

    #[test]
    fn the_transport_rate_follows_the_curve() {
        let mut state = level_at(0.0);
        state.velocity = ned_velocity(Vector3::new(10.0, 0.0, 0.0));

        let rate = state.transport_rate_raw();
        assert!(rate[1] < 0.0, "northward motion tips about east: {rate:?}");
        assert!((rate[1].abs() - 10.0 / 6.36e6).abs() < 1e-8, "{rate:?}");
    }

    #[test]
    fn specific_force_becomes_velocity() {
        let mut state = level_at(0.0);
        let g = normal_gravity(state.position.latitude(), state.position.altitude());

        for _ in 0..1_000 {
            state.propagate(accel([1.0, 0.0, -g]), rate([0.0; 3]), 0.001);
        }

        assert!(
            (ned_velocity_raw(&state.velocity)[0] - 1.0).abs() < 1e-3,
            "should be doing 1 m/s north, is {:?}",
            ned_velocity_raw(&state.velocity)
        );
    }

    #[test]
    fn biases_are_removed_from_the_measurement() {
        let mut state = level_at(0.0);
        let g = normal_gravity(state.position.latitude(), state.position.altitude());
        state.accel_bias = body_acceleration(Vector3::new(1.0, 0.0, 0.0));

        for _ in 0..1_000 {
            state.propagate(accel([1.0, 0.0, -g]), rate([0.0; 3]), 0.001);
        }

        assert!(
            ned_velocity_raw(&state.velocity)[0].abs() < 1e-6,
            "a known bias should cancel: {:?}",
            ned_velocity_raw(&state.velocity)
        );
    }

    /// A correction moves the state by what it says, and attitude composes.
    #[test]
    fn a_correction_is_applied() {
        let mut state = level_at(-41.0);
        let start = state.position;

        state.correct(&Correction {
            position: [10.0, 0.0, 0.0],
            velocity: [1.0, 2.0, 3.0],
            attitude: [0.0, 0.0, 0.1],
            accel_bias: [0.01, 0.0, 0.0],
            gyro_bias: [0.0, 0.0, 1e-4],
        });

        assert!(state.position.latitude().as_radians() > start.latitude().as_radians());
        assert_eq!(
            ned_velocity_raw(&state.velocity),
            Vector3::new(1.0, 2.0, 3.0)
        );
        assert!((body_acceleration_raw(&state.accel_bias)[0] - 0.01).abs() < 1e-12);

        // A tenth of a radian of yaw, and it stays a unit quaternion.
        let r = quaternion_of(&state.attitude).to_rotation_matrix();
        let heading = r[(1, 0)].atan2(r[(0, 0)]);
        assert!((heading - 0.1).abs() < 1e-9, "{heading}");
        assert!((quaternion_of(&state.attitude).norm() - 1.0).abs() < 1e-12);
    }

    /// The attitude stays a rotation at any length of run.
    #[test]
    fn the_attitude_stays_normalised() {
        let mut state = level_at(0.0);
        let g = normal_gravity(state.position.latitude(), state.position.altitude());

        for i in 0..20_000 {
            let t = f64::from(i) * 0.005;
            state.propagate(
                accel([0.0, 0.0, -g]),
                rate([0.3 * t.sin(), 0.2 * t.cos(), 0.1]),
                0.005,
            );
        }

        assert!(
            (quaternion_of(&state.attitude).norm() - 1.0).abs() < 1e-12,
            "norm drifted to {}",
            quaternion_of(&state.attitude).norm()
        );
    }

    /// An interval at or below zero does nothing at all.
    #[test]
    fn a_nonsense_interval_is_ignored() {
        let mut state = level_at(0.0);
        let before = state;
        state.propagate(accel([1.0, 2.0, 3.0]), rate([0.1; 3]), 0.0);
        state.propagate(accel([1.0, 2.0, 3.0]), rate([0.1; 3]), -0.005);
        state.propagate(accel([1.0, 2.0, 3.0]), rate([0.1; 3]), f64::NAN);
        assert_eq!(state, before);
    }
}
