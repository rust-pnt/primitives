//! Physical quantities: angles in radians, lengths in metres, velocities in
//! m/s.
//!
//! [`Angle`], [`Length`], and [`Velocity`] are `uom::si::f64` types; the
//! `from_*`/`as_*` spellings are extension traits. `as_*` takes `self` by value
//! since each quantity is `Copy`, which is why the `wrong_self_convention` lint
//! is allowed.

use core::fmt;

use nalgebra::Matrix3;

#[cfg(not(feature = "std"))]
use num_traits::Float;

pub use uom::si::f64::{Angle, Length, Velocity};
use uom::si::{
    angle::{degree, radian},
    length::{kilometer, meter, millimeter},
    velocity::{meter_per_second, millimeter_per_second},
};

/// Angle constructors and accessors by unit.
#[allow(clippy::wrong_self_convention)]
pub trait AngleExt: Sized {
    /// Zero.
    const ZERO: Self;

    /// From radians.
    fn from_radians(value: f64) -> Self;

    /// From degrees.
    fn from_degrees(value: f64) -> Self;

    /// As radians.
    fn as_radians(self) -> f64;

    /// As degrees.
    fn as_degrees(self) -> f64;
}

impl AngleExt for Angle {
    const ZERO: Self = Self {
        dimension: core::marker::PhantomData,
        units: core::marker::PhantomData,
        value: 0.0,
    };

    fn from_radians(value: f64) -> Self {
        Self::new::<radian>(value)
    }

    fn from_degrees(value: f64) -> Self {
        Self::new::<degree>(value)
    }

    fn as_radians(self) -> f64 {
        self.get::<radian>()
    }

    fn as_degrees(self) -> f64 {
        self.get::<degree>()
    }
}

/// Length constructors and accessors by unit.
#[allow(clippy::wrong_self_convention)]
pub trait LengthExt: Sized {
    /// Zero.
    const ZERO: Self;

    /// From metres.
    fn from_metres(value: f64) -> Self;

    /// From millimetres.
    fn from_millimetres(value: f64) -> Self;

    /// From kilometres.
    fn from_kilometres(value: f64) -> Self;

    /// As metres.
    fn as_metres(self) -> f64;

    /// As kilometres.
    fn as_kilometres(self) -> f64;
}

impl LengthExt for Length {
    const ZERO: Self = Self {
        dimension: core::marker::PhantomData,
        units: core::marker::PhantomData,
        value: 0.0,
    };

    fn from_metres(value: f64) -> Self {
        Self::new::<meter>(value)
    }

    fn from_millimetres(value: f64) -> Self {
        Self::new::<millimeter>(value)
    }

    fn from_kilometres(value: f64) -> Self {
        Self::new::<kilometer>(value)
    }

    fn as_metres(self) -> f64 {
        self.get::<meter>()
    }

    fn as_kilometres(self) -> f64 {
        self.get::<kilometer>()
    }
}

/// Velocity constructors and accessors by unit.
#[allow(clippy::wrong_self_convention)]
pub trait VelocityExt: Sized {
    /// Zero.
    const ZERO: Self;

    /// From metres per second.
    fn from_metres_per_second(value: f64) -> Self;

    /// From millimetres per second.
    fn from_millimetres_per_second(value: f64) -> Self;

    /// As metres per second.
    fn as_metres_per_second(self) -> f64;
}

impl VelocityExt for Velocity {
    const ZERO: Self = Self {
        dimension: core::marker::PhantomData,
        units: core::marker::PhantomData,
        value: 0.0,
    };

    fn from_metres_per_second(value: f64) -> Self {
        Self::new::<meter_per_second>(value)
    }

    fn from_millimetres_per_second(value: f64) -> Self {
        Self::new::<millimeter_per_second>(value)
    }

    fn as_metres_per_second(self) -> f64 {
        self.get::<meter_per_second>()
    }
}

/// A one-sigma uncertainty, in the units of the quantity it applies to; a
/// covariance uses its square. The unit comes from the field name or the
/// constructor rather than the type. To avoid dividing by a tiny sigma, floor
/// it with [`at_least`](Self::at_least) or
/// [`estimation::noise`](crate::estimation::noise).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Sigma(f64);

impl Sigma {
    /// No uncertainty.
    pub const ZERO: Self = Self(0.0);

    /// Takes the magnitude; the sign of an uncertainty is meaningless. A NaN
    /// stays NaN.
    pub fn new(value: f64) -> Self {
        Self(value.abs())
    }

    /// The larger of the two.
    #[must_use]
    pub fn at_least(self, floor: Self) -> Self {
        if self.0 > floor.0 { self } else { floor }
    }

    /// A sigma in metres.
    pub fn from_metres(value: f64) -> Self {
        Self::new(value)
    }

    /// A sigma in metres per second.
    pub fn from_metres_per_second(value: f64) -> Self {
        Self::new(value)
    }

    /// A sigma in radians.
    pub fn from_radians(value: f64) -> Self {
        Self::new(value)
    }

    /// The magnitude, in the quantity's own units.
    pub fn value(self) -> f64 {
        self.0
    }

    /// The square, for a covariance diagonal.
    pub fn variance(self) -> f64 {
        self.0 * self.0
    }
}

impl fmt::Display for Sigma {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "±{}", self.0)
    }
}

/// An attitude as a unit quaternion, scalar first: `w, x, y, z`.
///
/// The strapdown mechanisation integrates in this, where the per-step
/// composition and the error-state reset are simpler than the frame-typed
/// [`sguaba::math::Rotation`] the public state carries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Quaternion {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Quaternion {
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// Scalar first.
    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    /// An attitude from roll, pitch, and yaw (body relative to NED), 3-2-1:
    /// yaw, then pitch, then roll.
    #[cfg(feature = "simulate")]
    pub fn from_euler_ned(roll: Angle, pitch: Angle, yaw: Angle) -> Self {
        let (hr, hp, hy) = (
            roll.as_radians() / 2.0,
            pitch.as_radians() / 2.0,
            yaw.as_radians() / 2.0,
        );
        let (sr, cr) = ((hr).sin(), (hr).cos());
        let (sp, cp) = ((hp).sin(), (hp).cos());
        let (sy, cy) = ((hy).sin(), (hy).cos());

        Self {
            w: cy * cp * cr + sy * sp * sr,
            x: cy * cp * sr - sy * sp * cr,
            y: cy * sp * cr + sy * cp * sr,
            z: sy * cp * cr - cy * sp * sr,
        }
    }

    pub fn norm(self) -> f64 {
        (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    /// Scale to unit length, or `None` if it has none to scale.
    pub fn normalised(self) -> Option<Self> {
        let n = self.norm();
        if !n.is_finite() || n < f64::EPSILON {
            return None;
        }
        Some(Self {
            w: self.w / n,
            x: self.x / n,
            y: self.y / n,
            z: self.z / n,
        })
    }

    /// Rotation matrix taking a body-frame vector into the navigation frame
    /// (the transpose of the reference-to-body quaternion).
    pub fn to_rotation_matrix(self) -> Matrix3<f64> {
        let (w, x, y, z) = (self.w, self.x, self.y, self.z);
        Matrix3::new(
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn a_conversion_has_to_be_named(degrees in -720.0f64..720.0) {
            let angle = Angle::from_degrees(degrees);
            prop_assert!((angle.as_degrees() - degrees).abs() < 1e-9);
            prop_assert!((angle.as_radians() - degrees.to_radians()).abs() < 1e-12);
        }

        #[test]
        fn lengths_convert_from_what_receivers_report(mm in -1e9f64..1e9) {
            prop_assert!((Length::from_millimetres(mm).as_metres() - mm / 1_000.0).abs() < 1e-6);
            prop_assert!(
                (Velocity::from_millimetres_per_second(mm).as_metres_per_second() - mm / 1_000.0)
                    .abs()
                    < 1e-6
            );
        }

        #[test]
        fn a_sigma_is_not_a_variance(metres in 0.0f64..1e6) {
            let sigma = Sigma::from_metres(metres);
            prop_assert_eq!(sigma.value(), metres);
            prop_assert!((sigma.variance() - metres * metres).abs() <= 1e-9 * (metres * metres));
        }
    }

    #[test]
    fn a_sigma_states_what_it_was_given() {
        assert_eq!(Sigma::new(0.0), Sigma::ZERO);
        assert_eq!(Sigma::new(1e-9).value(), 1e-9);
        assert_eq!(Sigma::new(-2.0).value(), 2.0, "sign is meaningless here");
        assert!(Sigma::new(f64::NAN).value().is_nan());

        assert_eq!(Sigma::ZERO.at_least(Sigma::new(1e-3)).value(), 1e-3);
        assert_eq!(Sigma::new(2.0).at_least(Sigma::new(1e-3)).value(), 2.0);
    }

    #[test]
    fn quaternions_are_scalar_first() {
        let q = Quaternion::new(1.0, 0.0, 0.0, 0.0);
        assert_eq!(q, Quaternion::IDENTITY);
        assert_eq!([q.w, q.x, q.y, q.z], [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn a_degenerate_quaternion_cannot_be_normalised() {
        assert!(Quaternion::new(0.0, 0.0, 0.0, 0.0).normalised().is_none());
        let n = Quaternion::new(2.0, 0.0, 0.0, 0.0).normalised().unwrap();
        assert!((n.norm() - 1.0).abs() < 1e-12);
    }
}
