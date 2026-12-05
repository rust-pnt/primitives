//! Navigation and estimation math for PNT.
//!
//! | | |
//! |---|---|
//! | [`estimation`] | Filters, smoothers, typed state layout, gating statistics |
//! | [`inertial`] | Strapdown mechanisation and Pinson error states |
//! | [`geodesy`] | Earth shape and reference frames |
//! | [`gnss`] | Satellite positions and clocks |
//! | [`grid`] | Gridded lat/long data with interpolation |
//! | [`magnetic`] | Spherical-harmonic geomagnetic field |
//! | [`atmosphere`] | Standard atmosphere for barometric height |
//! | `simulate` | Trajectories, constellations, sensor errors |
//! | [`rng`] | Deterministic RNG |
//! | [`Angle`] | Unit-typed angles, lengths, velocities, attitude |
//! | [`constants`] | Shared physical constants |
//!
//! `no_std` with `--no-default-features --features libm`. `estimation` and
//! `constants` build with no features; the rest need `std` or `libm`.

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

pub mod constants;
mod error;
pub mod estimation;

/// The frames, the atmosphere and the mechanization all measure the Earth,
/// which takes square roots and trigonometry, and thus want `std` or `libm`.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod atmosphere;

/// A quantity carries its unit in its type, and a conversion has a name.
#[cfg(any(feature = "std", feature = "libm"))]
mod quantity;

/// The reference frames the typed geometry is expressed in.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod frame;

#[cfg(any(feature = "std", feature = "libm"))]
pub mod geodesy;

/// Kepler's equation and a clock polynomial, both of which take trigonometry.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod gnss;

/// The interpolation takes a floor and a remainder, and the deflection takes
/// the curvature of the Earth.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod grid;

/// The expansion is a sum of trigonometry and powers.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod magnetic;

#[cfg(any(feature = "std", feature = "libm"))]
pub mod inertial;

/// Deterministic pseudo-random numbers. The normal deviate is Box-Muller,
/// which takes a logarithm, a square root and a sine, so this wants `std` or
/// `libm` like the categories above.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod rng;

/// Trajectories, constellations and sensor errors. It measures the Earth, so
/// it wants `std` or `libm` like the categories above.
#[cfg(feature = "simulate")]
pub mod simulate;

pub use error::{Error, Result};

/// nalgebra itself, so a consumer can name the version this crate's `Matrix`
/// and `Vector` come from.
pub use nalgebra;

/// uom itself, for a crate that must name a unit without a direct dependency.
#[cfg(any(feature = "std", feature = "libm"))]
pub use uom;

/// sguaba itself, for the typed coordinate frames the geometry uses.
#[cfg(any(feature = "std", feature = "libm"))]
pub use sguaba;

#[cfg(any(feature = "std", feature = "libm"))]
pub use quantity::{Angle, AngleExt, Length, LengthExt, Sigma, Velocity, VelocityExt};
