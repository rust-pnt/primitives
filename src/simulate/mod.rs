//! A simulated platform and the sensors that report it.
//!
//! [`Motion`](crate::simulate::motion::Motion) is the truth: position,
//! velocity, attitude, turn rate.
//! [`SensorErrors`](crate::simulate::errors::SensorErrors) is a device's
//! reading of it, deterministic from a seed.
//! [`Constellation`](crate::simulate::constellation::Constellation) is the sky
//! above.

pub mod constellation;
pub mod errors;
pub mod motion;
