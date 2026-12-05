//! Filters, smoothers, and the statistics that gate them.
//!
//! Three vocabularies address a state vector, at three granularities:
//! - [`StateGroup`], [`Composition`] and [`Contains`] name whole blocks and
//!   their column offsets, checked at compile time. A measurement model reads
//!   its own block out of a joint Jacobian with them.
//! - [`Block`](crate::inertial::Block) labels the 3-wide sub-blocks inside one
//!   Pinson state: the position, velocity and tilt triads a transition matrix
//!   is built from.
//! - [`StateRange`] and [`Joint`] address blocks by a runtime offset and width,
//!   for a filter whose states are added and removed as the deployment runs.

mod joint;
mod layout;
mod model;
mod numeric;
mod range;
pub mod unscented;

/// The autocorrelation and the normal quantile both take float maths, as the
/// distribution below them does.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod autocorrelation;

#[cfg(any(feature = "std", feature = "libm"))]
pub mod normal;

/// The gate inverts the innovation covariance, and the sigma floor takes a
/// square root.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod gate;

#[cfg(any(feature = "std", feature = "libm"))]
pub mod noise;

/// The distribution needs a logarithm and an exponential, which `core` has
/// not. A consumer that wants only the vocabulary (a matrix, a model, a range)
/// needs neither feature and does not pay for this.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod chi_square;

/// `update` inverts the innovation covariance, which nalgebra does with the
/// float maths `core` has not.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod kalman;

/// The time update is a QR and the measurement update a Cholesky, both of
/// which nalgebra does with the float maths `core` has not.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod sqrt;

/// The backward recursion inverts a covariance, which nalgebra does with the
/// float maths `core` has not.
#[cfg(any(feature = "std", feature = "libm"))]
pub mod smoother;

/// The recorders keep a map behind a lock, and the lock is `std::sync::Mutex`.
/// A bare-metal consumer runs the filter without the diagnostics.
#[cfg(feature = "std")]
mod residuals;

#[cfg(feature = "std")]
mod transitions;

pub use joint::{Joint, write_mirrored_block};
pub use layout::{
    BoundComposition, Composition, Contains, EstimateView, Here, Jacobian, Nth, StateGroup,
    StateView, There, TypedMeasurementModel,
};
pub use model::{DynamicsModel, MeasurementModel};
pub use numeric::{
    Matrix, MatrixView, MatrixViewMut, Vector, VectorView, matrix_from_row_major,
    matrix_to_row_major,
};
pub use range::StateRange;

#[cfg(feature = "std")]
pub use residuals::{Declined, Residual, Residuals};

#[cfg(feature = "std")]
pub use transitions::{Transition, Transitions};
