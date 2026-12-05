//! Simulated platform motion as a function of time.
//!
//! Attitude, velocity and angular rate are closed forms; position integrates at
//! a fixed step, so the query rate does not change the trajectory.
//!
//! The query methods return raw north-east-down and body components; the
//! assembled [`State`] carries the frame in its type.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use nalgebra::Vector3;
use sguaba::AngularVelocity;
use sguaba::math::Rotation;
use sguaba::vector::{AccelerationVector, VelocityVector};

use crate::frame::{Body, Ned, Wgs84, body_acceleration, ned_velocity, rotation_of};
use crate::geodesy::wgs84::wgs84;
use crate::geodesy::wgs84::{Curvature, move_ned, normal_gravity};
use crate::quantity::{Angle, AngleExt, LengthExt, Quaternion};

use core::f64::consts::TAU;

/// The integration step, at any rate that a caller asks.
const STEP_SEC: f64 = 0.005;

/// Earth's rotation rate, rad/s (WGS-84).
pub use crate::constants::EARTH_RATE;

fn gravity(at: Wgs84) -> f64 {
    normal_gravity(at.latitude(), at.altitude())
}

/// A sinusoid for roll, pitch, and heave.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Oscillation {
    /// Peak displacement from level.
    pub amplitude: f64,
    /// Seconds per cycle; <=0 is at rest.
    pub period_sec: f64,
}

impl Oscillation {
    /// No oscillation.
    pub const STILL: Self = Self {
        amplitude: 0.0,
        period_sec: 0.0,
    };

    /// An oscillation of a given amplitude and period.
    pub const fn new(amplitude: f64, period_sec: f64) -> Self {
        Self {
            amplitude,
            period_sec,
        }
    }

    fn omega(&self) -> f64 {
        if self.period_sec > 0.0 {
            TAU / self.period_sec
        } else {
            0.0
        }
    }

    fn at(&self, t: f64) -> f64 {
        self.amplitude * (self.omega() * t).sin()
    }

    /// First derivative.
    fn rate(&self, t: f64) -> f64 {
        self.amplitude * self.omega() * (self.omega() * t).cos()
    }

    /// Second derivative.
    fn acceleration(&self, t: f64) -> f64 {
        let w = self.omega();
        -self.amplitude * w * w * (w * t).sin()
    }
}

/// What to simulate.
#[derive(Debug, Clone, PartialEq)]
pub struct Scenario {
    /// Where it starts.
    pub origin: Wgs84,
    /// Ground speed, m/s.
    pub speed_mps: f64,
    /// The heading at the start, clockwise from north.
    pub heading: Angle,
    /// Radius of a constant turn, in metres. `None` runs straight.
    pub turn_radius_m: Option<f64>,
    /// Roll amplitude in radians and its period.
    pub roll: Oscillation,
    /// Pitch amplitude in radians and its period.
    pub pitch: Oscillation,
    /// Heave amplitude in metres, positive up, and its period.
    pub heave: Oscillation,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            origin: wgs84(-41.289_4, 174.784_9, 0.0),
            speed_mps: 5.0,
            heading: Angle::from_degrees(0.0),
            turn_radius_m: Some(300.0),
            // A moderate sea.
            roll: Oscillation::new(8f64.to_radians(), 7.0),
            pitch: Oscillation::new(3f64.to_radians(), 5.0),
            heave: Oscillation::new(0.8, 6.0),
        }
    }
}

/// The platform's state at one instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State {
    /// Geodetic position.
    pub position: Wgs84,
    /// Specific force in the body frame.
    pub specific_force: AccelerationVector<Body>,
    /// Velocity in north-east-down.
    pub velocity_ned: VelocityVector<Ned>,
    /// The body in the north-east-down frame.
    pub attitude: Rotation<Body, Ned>,
    /// Rotation in the local-level frame.
    pub angular_rate: AngularVelocity<Body>,
    /// Gyroscope reading: local-level rate plus Earth and transport rates.
    pub measured_angular_rate: AngularVelocity<Body>,
}

/// A platform in motion, advanced by the caller's clock.
#[derive(Debug, Clone)]
pub struct Motion {
    scenario: Scenario,
    position: Wgs84,
    time_sec: f64,
}

impl Motion {
    /// A platform at the scenario's origin, clock at zero.
    pub fn new(scenario: Scenario) -> Self {
        Self {
            position: scenario.origin,
            scenario,
            time_sec: 0.0,
        }
    }

    /// The scenario being flown.
    pub fn scenario(&self) -> &Scenario {
        &self.scenario
    }

    /// Seconds since the start.
    pub fn time_sec(&self) -> f64 {
        self.time_sec
    }

    /// Turn rate, rad/s. Zero on a straight track.
    fn yaw_rate(&self) -> f64 {
        match self.scenario.turn_radius_m {
            Some(r) if r.abs() > f64::EPSILON => self.scenario.speed_mps / r,
            _ => 0.0,
        }
    }

    /// Heading at a time, clockwise from north.
    pub fn heading_at(&self, t: f64) -> f64 {
        self.scenario.heading.as_radians() + self.yaw_rate() * t
    }

    /// Velocity in NED at a time, m/s.
    pub fn velocity_at(&self, t: f64) -> [f64; 3] {
        let psi = self.heading_at(t);
        [
            self.scenario.speed_mps * psi.cos(),
            self.scenario.speed_mps * psi.sin(),
            -self.scenario.heave.rate(t),
        ]
    }

    /// Acceleration in NED at a time, m/s²: the derivative of
    /// [`velocity_at`](Self::velocity_at) in closed form.
    pub fn acceleration_at(&self, t: f64) -> [f64; 3] {
        let psi = self.heading_at(t);
        let yaw_rate = self.yaw_rate();
        let v = self.scenario.speed_mps;

        [
            -v * yaw_rate * psi.sin(),
            v * yaw_rate * psi.cos(),
            -self.scenario.heave.acceleration(t),
        ]
    }

    /// Earth rate and transport rate in NED at a time and place, rad/s: the
    /// angular velocity of the local-level frame with respect to inertial.
    fn frame_rates_ned(&self, t: f64, at: Wgs84) -> (Vector3<f64>, Vector3<f64>) {
        let lat = at.latitude().as_radians();
        let earth = Vector3::new(EARTH_RATE * lat.cos(), 0.0, -EARTH_RATE * lat.sin());

        let curvature = Curvature::at(at.latitude());
        let h = at.altitude().as_metres();
        let v = self.velocity_at(t);
        let transport = Vector3::new(
            v[1] / (curvature.prime_vertical + h),
            -v[0] / (curvature.meridian + h),
            -v[1] * lat.tan() / (curvature.prime_vertical + h),
        );
        (earth, transport)
    }

    /// Specific force in the body frame, m/s² (≈9.8 up at rest).
    /// Gravity is taken at the platform's latitude and height.
    pub fn specific_force_at(&self, t: f64, at: Wgs84) -> [f64; 3] {
        let a = Vector3::from(self.acceleration_at(t));
        let g = gravity(at);
        let v = Vector3::from(self.velocity_at(t));
        let (earth, transport) = self.frame_rates_ned(t, at);

        // f = dv/dt + (2ω_ie + ω_en) × v − g, the inverse of the mechanisation
        // in `nominal`. Gravity is along +D.
        let f_ned = a + (2.0 * earth + transport).cross(&v) - Vector3::new(0.0, 0.0, g);

        let c_bn = self.attitude_quaternion_at(t).to_rotation_matrix();
        (c_bn.transpose() * f_ned).into()
    }

    /// Gyroscope reading in the body frame, rad/s: inertial rotation, with Earth
    /// and transport rates.
    fn measured_angular_rate_raw(&self, t: f64, at: Wgs84) -> [f64; 3] {
        let body_rel_ned = self.angular_rate_raw(t);
        let (earth, transport) = self.frame_rates_ned(t, at);
        let frame_ned = earth + transport;

        // The rotation matrix takes body to navigation, so its transpose comes
        // back.
        let c_bn = self.attitude_quaternion_at(t).to_rotation_matrix();
        (Vector3::from(body_rel_ned) + c_bn.transpose() * frame_ned).into()
    }

    /// Gyroscope reading in the body frame: inertial rotation, with Earth and
    /// transport rates.
    pub fn measured_angular_rate_at(&self, t: f64, at: Wgs84) -> AngularVelocity<Body> {
        AngularVelocity::from_radians_per_second(self.measured_angular_rate_raw(t, at))
    }

    /// Position of a body-frame point, metres.
    pub fn point_at(&self, t: f64, from: Wgs84, offset: [f64; 3]) -> Wgs84 {
        let c_bn = self.attitude_quaternion_at(t).to_rotation_matrix();
        let ned = c_bn * Vector3::from(offset);
        move_ned(&from, ned.x, ned.y, ned.z)
    }

    /// Velocity of a body-frame point in NED, m/s: vehicle velocity plus ω × r.
    pub fn point_velocity_at(&self, t: f64, offset: [f64; 3]) -> [f64; 3] {
        let v = self.velocity_at(t);
        let w = Vector3::from(self.angular_rate_raw(t));
        let swing = w.cross(&Vector3::from(offset));
        let c_bn = self.attitude_quaternion_at(t).to_rotation_matrix();
        (Vector3::from(v) + c_bn * swing).into()
    }

    fn attitude_quaternion_at(&self, t: f64) -> Quaternion {
        Quaternion::from_euler_ned(
            Angle::from_radians(self.scenario.roll.at(t)),
            Angle::from_radians(self.scenario.pitch.at(t)),
            Angle::from_radians(self.heading_at(t)),
        )
    }

    /// Attitude at a time, the body in the north-east-down frame.
    pub fn attitude_at(&self, t: f64) -> Rotation<Body, Ned> {
        rotation_of(self.attitude_quaternion_at(t))
    }

    /// Body-frame angular rate, rad/s.
    fn angular_rate_raw(&self, t: f64) -> [f64; 3] {
        let roll = self.scenario.roll.at(t);
        let pitch = self.scenario.pitch.at(t);

        let roll_rate = self.scenario.roll.rate(t);
        let pitch_rate = self.scenario.pitch.rate(t);
        let yaw_rate = self.yaw_rate();

        let (sin_roll, cos_roll) = (roll.sin(), roll.cos());
        let (sin_pitch, cos_pitch) = (pitch.sin(), pitch.cos());

        [
            roll_rate - yaw_rate * sin_pitch,
            pitch_rate * cos_roll + yaw_rate * cos_pitch * sin_roll,
            -pitch_rate * sin_roll + yaw_rate * cos_pitch * cos_roll,
        ]
    }

    /// Body-frame angular rate.
    pub fn angular_rate_at(&self, t: f64) -> AngularVelocity<Body> {
        AngularVelocity::from_radians_per_second(self.angular_rate_raw(t))
    }

    /// Advance to time `t`, integrating position by the midpoint rule. A move
    /// backwards does nothing.
    pub fn advance_to(&mut self, t: f64) {
        while self.time_sec < t {
            let step = STEP_SEC.min(t - self.time_sec);
            let mid = self.velocity_at(self.time_sec + step / 2.0);
            self.position = move_ned(&self.position, mid[0] * step, mid[1] * step, mid[2] * step);
            self.time_sec += step;
        }
    }

    /// The platform state now.
    pub fn state(&self) -> State {
        State {
            position: self.position,
            specific_force: body_acceleration(self.specific_force_at(self.time_sec, self.position)),
            velocity_ned: ned_velocity(self.velocity_at(self.time_sec)),
            attitude: self.attitude_at(self.time_sec),
            angular_rate: self.angular_rate_at(self.time_sec),
            measured_angular_rate: self.measured_angular_rate_at(self.time_sec, self.position),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet(scenario: Scenario) -> Scenario {
        Scenario {
            roll: Oscillation::STILL,
            pitch: Oscillation::STILL,
            heave: Oscillation::STILL,
            ..scenario
        }
    }

    #[test]
    fn a_full_turn_closes() {
        let scenario = quiet(Scenario {
            speed_mps: 5.0,
            turn_radius_m: Some(200.0),
            ..Scenario::default()
        });
        let start = scenario.origin;
        let mut motion = Motion::new(scenario);

        let period = core::f64::consts::TAU * 200.0 / 5.0;
        motion.advance_to(period);

        let end = motion.state().position;
        let north = (end.latitude().as_radians() - start.latitude().as_radians()) * 6_378_137.0;
        let east = (end.longitude().as_radians() - start.longitude().as_radians())
            * 6_378_137.0
            * start.latitude().as_radians().cos();

        let miss = (north * north + east * east).sqrt();
        assert!(
            miss < 0.05,
            "a 200 m circle should close to within centimetres, missed by {miss:.3} m"
        );
    }

    #[test]
    fn the_body_rate_matches_the_attitude_it_describes() {
        let motion = Motion::new(Scenario::default());
        let h = 1e-6;

        for &t in &[0.0, 0.37, 1.9, 4.4, 13.7] {
            let q0 = motion.attitude_at(t - h).to_quaternion();
            let q1 = motion.attitude_at(t + h).to_quaternion();
            let q = motion.attitude_at(t).to_quaternion();

            let dq = [
                (q1.0 - q0.0) / (2.0 * h),
                (q1.1 - q0.1) / (2.0 * h),
                (q1.2 - q0.2) / (2.0 * h),
                (q1.3 - q0.3) / (2.0 * h),
            ];

            let (w, x, y, z) = (q.0, -q.1, -q.2, -q.3);
            let omega = [
                2.0 * (w * dq[1] + x * dq[0] + y * dq[3] - z * dq[2]),
                2.0 * (w * dq[2] - x * dq[3] + y * dq[0] + z * dq[1]),
                2.0 * (w * dq[3] + x * dq[2] - y * dq[1] + z * dq[0]),
            ];

            let claimed = motion.angular_rate_at(t).to_radians_per_second();
            for axis in 0..3 {
                assert!(
                    (omega[axis] - claimed[axis]).abs() < 1e-6,
                    "t={t}, axis {axis}: differentiated {omega:?} vs claimed {claimed:?}"
                );
            }
        }
    }

    #[test]
    fn a_straight_track_holds_its_heading() {
        let mut motion = Motion::new(quiet(Scenario {
            speed_mps: 10.0,
            heading: Angle::from_degrees(90.0),
            turn_radius_m: None,
            ..Scenario::default()
        }));
        let start = motion.state().position;
        motion.advance_to(60.0);
        let end = motion.state().position;

        assert!(
            (end.latitude().as_radians() - start.latitude().as_radians()).abs() < 1e-12,
            "heading east should not change latitude"
        );
        assert!(end.longitude().as_radians() > start.longitude().as_radians());
    }

    #[test]
    fn the_track_does_not_depend_on_the_sample_rate() {
        let scenario = Scenario::default();

        let mut coarse = Motion::new(scenario.clone());
        coarse.advance_to(30.0);

        let mut fine = Motion::new(scenario);
        for i in 1..=3_000 {
            fine.advance_to(f64::from(i) * 0.01);
        }

        let a = coarse.state().position;
        let b = fine.state().position;
        assert!((a.latitude().as_radians() - b.latitude().as_radians()).abs() < 1e-12);
        assert!((a.longitude().as_radians() - b.longitude().as_radians()).abs() < 1e-12);
    }

    #[test]
    fn heave_is_vertical_only() {
        let mut motion = Motion::new(Scenario {
            speed_mps: 0.0,
            turn_radius_m: None,
            roll: Oscillation::STILL,
            pitch: Oscillation::STILL,
            heave: Oscillation::new(1.0, 4.0),
            ..Scenario::default()
        });
        let start = motion.state().position;

        motion.advance_to(1.0);
        let top = motion.state().position;

        assert!(
            (top.altitude().as_metres() - start.altitude().as_metres() - 1.0).abs() < 1e-3,
            "should be a metre up, is {:.4}",
            top.altitude().as_metres() - start.altitude().as_metres()
        );
        assert!((top.latitude().as_radians() - start.latitude().as_radians()).abs() < 1e-14);
    }

    #[test]
    fn nothing_moving_means_no_angular_rate() {
        let motion = Motion::new(quiet(Scenario {
            turn_radius_m: None,
            ..Scenario::default()
        }));
        assert_eq!(
            motion.angular_rate_at(3.3).to_radians_per_second(),
            [0.0; 3]
        );
    }
}

#[cfg(test)]
mod accelerometer {
    use super::*;

    #[test]
    fn a_still_level_platform_reads_one_g_upward() {
        let scenario = Scenario {
            speed_mps: 0.0,
            turn_radius_m: None,
            roll: Oscillation::STILL,
            pitch: Oscillation::STILL,
            heave: Oscillation::STILL,
            ..Scenario::default()
        };
        let motion = Motion::new(scenario.clone());
        let f = motion.specific_force_at(0.0, scenario.origin);

        let g = gravity(scenario.origin);
        assert!(f[0].abs() < 1e-12 && f[1].abs() < 1e-12, "{f:?}");
        assert!(
            (f[2] + g).abs() < 1e-9,
            "should read -g on the down axis, reads {}",
            f[2]
        );
        assert!(f[2] < 0.0, "upward is negative down");
    }

    #[test]
    fn rolling_tilts_gravity_into_the_lateral_axis() {
        let scenario = Scenario {
            speed_mps: 0.0,
            turn_radius_m: None,
            roll: Oscillation::new(30f64.to_radians(), 100.0),
            pitch: Oscillation::STILL,
            heave: Oscillation::STILL,
            ..Scenario::default()
        };
        let motion = Motion::new(scenario.clone());

        let t = 25.0;
        let f = motion.specific_force_at(t, scenario.origin);
        let g = gravity(scenario.origin);

        assert!((motion.scenario.roll.at(t) - 30f64.to_radians()).abs() < 1e-9);
        assert!((f[1] + g * 30f64.to_radians().sin()).abs() < 1e-6, "{f:?}");
        assert!((f[2] + g * 30f64.to_radians().cos()).abs() < 1e-6, "{f:?}");
        let magnitude = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        assert!((magnitude - g).abs() < 1e-9, "{magnitude} vs {g}");
    }

    #[test]
    fn a_turn_shows_up_as_lateral_acceleration() {
        let scenario = Scenario {
            speed_mps: 10.0,
            turn_radius_m: Some(50.0),
            roll: Oscillation::STILL,
            pitch: Oscillation::STILL,
            heave: Oscillation::STILL,
            ..Scenario::default()
        };
        let motion = Motion::new(scenario.clone());
        let f = motion.specific_force_at(0.0, scenario.origin);

        // Centripetal v²/r = 2 m/s², plus the Earth-rate Coriolis term 2ω_ie × v,
        // about 1e-3 m/s² at this latitude and speed.
        assert!((f[1] - 2.0).abs() < 2e-3, "lateral should be 2 m/s²: {f:?}");
        assert!(f[0].abs() < 1e-9, "no along-track acceleration: {f:?}");
    }

    #[test]
    fn acceleration_is_the_derivative_of_velocity() {
        let motion = Motion::new(Scenario::default());
        let h = 1e-6;

        for &t in &[0.0, 0.9, 3.3, 11.7] {
            let before = motion.velocity_at(t - h);
            let after = motion.velocity_at(t + h);
            let claimed = motion.acceleration_at(t);

            for axis in 0..3 {
                let differentiated = (after[axis] - before[axis]) / (2.0 * h);
                assert!(
                    (differentiated - claimed[axis]).abs() < 1e-5,
                    "t={t}, axis {axis}: {differentiated} vs {}",
                    claimed[axis]
                );
            }
        }
    }

    #[test]
    fn free_fall_reads_nothing() {
        let scenario = Scenario {
            speed_mps: 0.0,
            turn_radius_m: None,
            roll: Oscillation::STILL,
            pitch: Oscillation::STILL,
            heave: Oscillation::new(1.0, TAU / gravity(Scenario::default().origin).sqrt()),
            ..Scenario::default()
        };
        let motion = Motion::new(scenario.clone());

        let quarter = scenario.heave.period_sec / 4.0;
        let f = motion.specific_force_at(quarter, scenario.origin);
        assert!(
            f[2].abs() < 1e-6,
            "a platform in free fall measures nothing: {f:?}"
        );
    }
}

#[cfg(test)]
mod gyroscope {
    use super::*;

    fn still() -> Scenario {
        Scenario {
            speed_mps: 0.0,
            turn_radius_m: None,
            roll: Oscillation::STILL,
            pitch: Oscillation::STILL,
            heave: Oscillation::STILL,
            ..Scenario::default()
        }
    }

    #[test]
    fn a_still_gyroscope_reads_earth_rate() {
        let scenario = Scenario {
            origin: wgs84(0.0, 0.0, 0.0),
            ..still()
        };
        let motion = Motion::new(scenario.clone());

        assert_eq!(
            motion.angular_rate_at(0.0).to_radians_per_second(),
            [0.0; 3]
        );

        let measured = motion
            .measured_angular_rate_at(0.0, scenario.origin)
            .to_radians_per_second();
        assert!(
            (measured[0] - EARTH_RATE).abs() < 1e-12,
            "should read Earth rate forward: {measured:?}"
        );
        assert!(
            measured[1].abs() < 1e-12 && measured[2].abs() < 1e-9,
            "{measured:?}"
        );
    }

    #[test]
    fn at_the_pole_earth_rate_is_vertical() {
        let scenario = Scenario {
            origin: wgs84(90.0, 0.0, 0.0),
            ..still()
        };
        let motion = Motion::new(scenario.clone());
        let measured = motion
            .measured_angular_rate_at(0.0, scenario.origin)
            .to_radians_per_second();

        assert!((measured[2] + EARTH_RATE).abs() < 1e-9, "{measured:?}");
        assert!(measured[0].abs() < 1e-12, "{measured:?}");
    }

    #[test]
    fn the_two_rates_differ_by_the_frames_rotation() {
        let scenario = Scenario::default();
        let motion = Motion::new(scenario.clone());

        for &t in &[0.0, 1.7, 5.3] {
            let relative = motion.angular_rate_at(t).to_radians_per_second();
            let measured = motion
                .measured_angular_rate_at(t, scenario.origin)
                .to_radians_per_second();
            let difference: f64 = (0..3)
                .map(|i| (measured[i] - relative[i]).powi(2))
                .sum::<f64>()
                .sqrt();

            assert!(
                (difference - EARTH_RATE).abs() < EARTH_RATE * 0.01,
                "t={t}: the difference should be about Earth rate, is {difference:e}"
            );
        }
    }

    #[test]
    fn earth_rate_is_not_negligible() {
        let per_minute = (EARTH_RATE * 60.0).to_degrees();
        assert!((per_minute - 0.25).abs() < 0.01, "{per_minute}");
    }
}
