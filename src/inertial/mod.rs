//! Inertial navigation: the nominal state that an IMU drives, and the error
//! states that an estimator corrects it with.
//!
//! The split is the one that a strapdown system makes. [`Nominal`] is the
//! whole navigation state, integrated forward from angular rate and specific
//! force. The Pinson states in [`PinsonStates`] are the *error* in that state, which
//! is small, and which linear dynamics therefore describe well.

mod dynamics;
pub mod lever;
mod nominal;
mod states;

pub use dynamics::{Noise, process_noise, transition};
pub use nominal::{Correction, EARTH_RATE, GravityDisturbance, Nominal};
pub use states::{BaroBias, Block, Clock, ImuBiasStates, Pinson15, PinsonStates, StateBlocks};
