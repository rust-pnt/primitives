//! Reference frames for the typed geometry.

use sguaba::math::Rotation;
use sguaba::systems::{FrdComponents, NedComponents};
use sguaba::vector::{AccelerationVector, VelocityVector};
use sguaba::{AngularVelocity, Vector};

use crate::nalgebra::{Matrix3, Quaternion as NQuaternion, UnitQuaternion};
use crate::quantity::Quaternion;
use crate::uom::si::acceleration::meter_per_second_squared;
use crate::uom::si::f64::{Acceleration, Length, Velocity};
use crate::uom::si::length::meter;
use crate::uom::si::velocity::meter_per_second;

pub use sguaba::systems::{Ecef, Wgs84};

sguaba::system!(
    /// The local north-east-down navigation frame.
    pub struct Ned using NED
);
sguaba::system!(
    /// The vehicle's front-right-down body frame.
    pub struct Body using FRD
);

/// A body-to-north-east-down attitude from a quaternion, scalar first
/// (`w, x, y, z`), or `None` for a zero quaternion.
pub fn attitude_from_quaternion(w: f64, x: f64, y: f64, z: f64) -> Option<Rotation<Body, Ned>> {
    Rotation::<Body, Ned>::try_from_quaternion(w, x, y, z)
}

/// The body-to-north-east-down unit quaternion of an attitude, scalar first
/// (`w, x, y, z`).
pub fn quaternion_from_attitude(attitude: &Rotation<Body, Ned>) -> (f64, f64, f64, f64) {
    attitude.to_quaternion()
}

/// A body-to-north-east-down attitude from roll, pitch and yaw in radians,
/// applied in that order.
pub fn attitude_from_euler_ned(roll: f64, pitch: f64, yaw: f64) -> Rotation<Body, Ned> {
    let q = UnitQuaternion::from_euler_angles(roll, pitch, yaw);
    let q = q.quaternion();
    attitude_from_quaternion(q.w, q.i, q.j, q.k).expect("a unit quaternion names a rotation")
}

/// The body-to-north-east-down rotation matrix of an attitude.
/// The columns are the body axes in NED; row `i`, column `j` is the component
/// of body axis `j` along NED axis `i`.
pub fn rotation_matrix(attitude: &Rotation<Body, Ned>) -> Matrix3<f64> {
    let (w, x, y, z) = attitude.to_quaternion();
    UnitQuaternion::from_quaternion(NQuaternion::new(w, x, y, z))
        .to_rotation_matrix()
        .into_inner()
}

/// A north-east-down velocity in metres per second.
pub fn ned_velocity([north, east, down]: [f64; 3]) -> VelocityVector<Ned> {
    VelocityVector::<Ned>::build(NedComponents {
        north: Velocity::new::<meter_per_second>(north),
        east: Velocity::new::<meter_per_second>(east),
        down: Velocity::new::<meter_per_second>(down),
    })
}

/// A body-frame specific force in metres per second squared.
pub fn body_acceleration([front, right, down]: [f64; 3]) -> AccelerationVector<Body> {
    AccelerationVector::<Body>::build(FrdComponents {
        front: Acceleration::new::<meter_per_second_squared>(front),
        right: Acceleration::new::<meter_per_second_squared>(right),
        down: Acceleration::new::<meter_per_second_squared>(down),
    })
}

/// A north-east-down acceleration in metres per second squared.
pub fn ned_acceleration([north, east, down]: [f64; 3]) -> AccelerationVector<Ned> {
    AccelerationVector::<Ned>::build(NedComponents {
        north: Acceleration::new::<meter_per_second_squared>(north),
        east: Acceleration::new::<meter_per_second_squared>(east),
        down: Acceleration::new::<meter_per_second_squared>(down),
    })
}

/// A body-frame lever arm in metres.
pub fn body_lever([front, right, down]: [f64; 3]) -> Vector<Body> {
    Vector::<Body>::build(FrdComponents {
        front: Length::new::<meter>(front),
        right: Length::new::<meter>(right),
        down: Length::new::<meter>(down),
    })
}

/// A body-frame angular rate in radians per second.
pub fn body_rate(rate: [f64; 3]) -> AngularVelocity<Body> {
    AngularVelocity::from_radians_per_second(rate)
}

/// The internal [`Quaternion`] bridge used by the mechanisation.
pub(crate) fn rotation_of(q: Quaternion) -> Rotation<Body, Ned> {
    attitude_from_quaternion(q.w, q.x, q.y, q.z)
        .expect("the mechanisation maintains a non-zero quaternion")
}

/// The internal [`Quaternion`] of an attitude, for the mechanisation.
pub(crate) fn quaternion_of(attitude: &Rotation<Body, Ned>) -> Quaternion {
    let (w, x, y, z) = quaternion_from_attitude(attitude);
    Quaternion::new(w, x, y, z)
}
