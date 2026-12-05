//! The state vocabulary: what a Pinson block's columns mean.
//!
//! What the filter estimates is the *error* in the mechanised state. Fifteen
//! of them:
//!
//! | Index | Error | Unit |
//! |---|---|---|
//! | 0–2 | position, north-east-down | m |
//! | 3–5 | velocity, north-east-down | m/s |
//! | 6–8 | attitude, as a rotation of the navigation frame | rad |
//! | 9–11 | accelerometer bias, body | m/s² |
//! | 12–14 | gyroscope bias, body | rad/s |
//!
//! Everything indexes by the constants below. [`BaroBias`] and [`Clock`] are
//! here too.

use nalgebra::Matrix3;

use crate::estimation::{Matrix, StateGroup};

/// One of the five three-column error triads of a Pinson state. Addressing a
/// block by name keeps an offset from pairing with the wrong triad, and keeps a
/// row from transposing with a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Block {
    /// The north-east-down position error.
    Position,
    /// The north-east-down velocity error.
    Velocity,
    /// The tilt error, a small-angle rotation of the navigation frame.
    Attitude,
    /// The accelerometer bias error, body frame.
    AccelBias,
    /// The gyroscope bias error, body frame.
    GyroBias,
}

impl Block {
    /// The first column of the triad.
    pub const fn offset(self) -> usize {
        match self {
            Block::Position => <Pinson15 as PinsonStates>::NED_POSITION_ERROR,
            Block::Velocity => <Pinson15 as PinsonStates>::NED_VELOCITY_ERROR,
            Block::Attitude => <Pinson15 as PinsonStates>::NED_TILT_ERROR,
            Block::AccelBias => <Pinson15 as ImuBiasStates>::ACCEL_BIAS,
            Block::GyroBias => <Pinson15 as ImuBiasStates>::GYRO_BIAS,
        }
    }
}

/// The three-by-three triad blocks of a Pinson matrix, by name.
pub trait StateBlocks {
    /// The three-by-three block at `row`, `col`.
    fn block(&self, row: Block, col: Block) -> Matrix3<f64>;
    /// Write the three-by-three block at `row`, `col`.
    fn set_block(&mut self, row: Block, col: Block, value: Matrix3<f64>);
}

impl StateBlocks for Matrix {
    fn block(&self, row: Block, col: Block) -> Matrix3<f64> {
        self.fixed_view::<3, 3>(row.offset(), col.offset())
            .into_owned()
    }

    fn set_block(&mut self, row: Block, col: Block, value: Matrix3<f64>) {
        self.fixed_view_mut::<3, 3>(row.offset(), col.offset())
            .copy_from(&value);
    }
}

/// Fifteen Pinson error states. A [`StateGroup`], so the shape is available
/// without a Rust type.
pub struct Pinson15;

impl StateGroup for Pinson15 {
    const WIDTH: usize = 15;
    const NAME: &'static str = "pinson15";
}

/// Any error block laid out Pinson-style: position first, velocity at three,
/// tilt at six. Width-tolerant, so a nine-state block satisfies it too.
pub trait PinsonStates: StateGroup {
    /// The first column of the north-east-down position error, in metres.
    const NED_POSITION_ERROR: usize = 0;
    /// The first column of the north-east-down velocity error, in m/s.
    const NED_VELOCITY_ERROR: usize = 3;
    /// The first column of the tilt error, a small-angle rotation of the
    /// navigation frame, in radians.
    const NED_TILT_ERROR: usize = 6;
}

/// A Pinson block that also includes the inertial sensor's bias errors, beyond
/// [`PinsonStates`]. Code needing bias columns against a nine-wide block fails
/// to compile rather than indexing out of bounds.
pub trait ImuBiasStates: PinsonStates {
    /// The first column of the accelerometer bias error, body frame, m/s².
    const ACCEL_BIAS: usize = 9;
    /// The first column of the gyroscope bias error, body frame, rad/s.
    const GYRO_BIAS: usize = 12;
}

impl PinsonStates for Pinson15 {}
impl ImuBiasStates for Pinson15 {}

/// One state: the error in the height a barometer reports, in metres, positive
/// when the barometer reads higher than the truth.
///
/// Positive *up*, so its Jacobian is `−1` here against the `+1` on the Pinson
/// down-position error.
pub struct BaroBias;

impl StateGroup for BaroBias {
    const WIDTH: usize = 1;
    const NAME: &'static str = "baro_bias";
}

/// Two states: how far the receiver's clock is from system time, and how fast
/// that offset increases.
///
/// Both are a *range*, in metres and m/s, so the speed of light enters once.
/// See [`SPEED_OF_LIGHT`](crate::constants::SPEED_OF_LIGHT). This also matches
/// the covariance magnitude to the position states. The bias integrates the
/// drift, spanning an outage and making the drift observable through `Phi`.
pub struct Clock;

impl StateGroup for Clock {
    const WIDTH: usize = 2;
    const NAME: &'static str = "clock";
}

impl Clock {
    /// The receiver clock's offset from system time, in metres, positive when
    /// the clock is fast and each pseudorange comes out too long.
    pub const BIAS: usize = 0;
    /// The rate of change of that offset, in m/s.
    pub const DRIFT: usize = 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_triads_are_where_every_other_file_assumes_they_are() {
        assert_eq!(Pinson15::WIDTH, 15);
        assert_eq!(Pinson15::NED_POSITION_ERROR, 0);
        assert_eq!(Pinson15::NED_VELOCITY_ERROR, 3);
        assert_eq!(Pinson15::NED_TILT_ERROR, 6);
        assert_eq!(Pinson15::ACCEL_BIAS, 9);
        assert_eq!(Pinson15::GYRO_BIAS, 12);
        // The last triad ends at the block width.
        assert_eq!(Pinson15::GYRO_BIAS + 3, Pinson15::WIDTH);
    }

    /// `Phi = [[1, dt], [0, 1]]` is the two-state clock model only if the bias
    /// is the row with the `dt`.
    #[test]
    fn the_clock_carries_its_bias_before_its_drift() {
        assert_eq!(Clock::WIDTH, 2);
        assert_eq!(Clock::BIAS, 0);
        assert_eq!(Clock::DRIFT, 1);
        assert_eq!(Clock::DRIFT + 1, Clock::WIDTH);
    }
}
