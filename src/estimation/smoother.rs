//! Rauch–Tung–Striebel backward smoother over a bounded ring of epochs.
//!
//! Each epoch stores the filtered estimate and covariance, the predicted
//! estimate and covariance at the next epoch, and the transition between them.
//! An error-state filter applies the smoothed correction to the nominal at each
//! epoch.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use crate::estimation::{Matrix, Vector};

/// One epoch's inputs to the backward pass.
#[derive(Debug, Clone)]
pub struct Epoch {
    /// Nanoseconds for this epoch.
    pub time_nsec: i64,
    /// The filtered estimate: all data up to and including `time`.
    pub estimate: Vector,
    /// The covariance of that estimate.
    pub covariance: Matrix,
    /// The transition to the next epoch, as the filter linearised it.
    pub transition: Matrix,
    /// This epoch's prediction for the next, before the next epoch's
    /// measurements. `None` for the most recent epoch.
    pub predicted: Option<Prediction>,
}

/// The prior this epoch made for the next.
#[derive(Debug, Clone)]
pub struct Prediction {
    /// The predicted mean at the next epoch.
    pub estimate: Vector,
    /// Its covariance.
    pub covariance: Matrix,
}

/// One epoch after the backward pass.
#[derive(Debug, Clone)]
pub struct Smoothed {
    /// Nanoseconds for this epoch.
    pub time_nsec: i64,
    /// The smoothed estimate: every epoch in the window.
    pub estimate: Vector,
    /// Its covariance.
    pub covariance: Matrix,
}

/// Why a backward pass cannot run.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Fewer than two epochs.
    TooShort,
    /// The filter layout changed within the window.
    WidthChanged {
        /// Nanoseconds where the width changed.
        at: i64,
        /// The earlier width.
        from: usize,
        /// The later width.
        to: usize,
    },
    /// A predicted covariance does not invert.
    Singular {
        /// Nanoseconds of the covariance that will not invert.
        at: i64,
    },
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooShort => f.write_str("a backward pass needs at least two epochs"),
            Self::WidthChanged { at, from, to } => write!(
                f,
                "the filter was {from} states and is {to} at {at} ns; the window spans a layout change"
            ),
            Self::Singular { at } => {
                write!(f, "the predicted covariance at {at} ns will not invert")
            }
        }
    }
}

impl core::error::Error for Error {}

/// A bounded ring of epochs, oldest first.
pub struct History {
    epochs: VecDeque<Epoch>,
    capacity: usize,
}

impl History {
    /// A window of at most `capacity` epochs.
    pub fn new(capacity: usize) -> Self {
        Self {
            epochs: VecDeque::new(),
            capacity,
        }
    }

    /// The window's capacity in epochs.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Epochs stored now.
    pub fn len(&self) -> usize {
        self.epochs.len()
    }

    /// True with no epochs.
    pub fn is_empty(&self) -> bool {
        self.epochs.is_empty()
    }

    /// Oldest and newest time in the window.
    pub fn span(&self) -> Option<(i64, i64)> {
        Some((
            self.epochs.front()?.time_nsec,
            self.epochs.back()?.time_nsec,
        ))
    }

    /// Record an epoch, dropping the oldest when full. An epoch at the newest
    /// time replaces it.
    pub fn push(&mut self, epoch: Epoch) {
        if self.capacity == 0 {
            return;
        }
        if let Some(last) = self.epochs.back() {
            if epoch.time_nsec < last.time_nsec {
                return;
            }
            if epoch.time_nsec == last.time_nsec {
                *self.epochs.back_mut().expect("just checked") = epoch;
                return;
            }
        }
        if self.epochs.len() == self.capacity {
            self.epochs.pop_front();
        }
        self.epochs.push_back(epoch);
    }

    /// Fill the previous epoch's transition and prediction from the
    /// propagation into this one. An epoch with no successor ends the pass.
    pub fn link_previous(&mut self, transition: Matrix, prediction: Prediction) {
        if let Some(last) = self.epochs.back_mut() {
            last.transition = transition;
            last.predicted = Some(prediction);
        }
    }

    /// The smoothed window, oldest first. Backward from the newest epoch
    /// (whose smoothed answer is the filtered one):
    ///
    /// ```text
    ///   C_k   = P_k Phi_k^T (P_{k+1}^-)^-1
    ///   x_k^s = x_k + C_k (x_{k+1}^s - x_{k+1}^-)
    ///   P_k^s = P_k + C_k (P_{k+1}^s - P_{k+1}^-) C_k^T
    /// ```
    pub fn smooth(&self) -> Result<Vec<Smoothed>, Error> {
        if self.epochs.len() < 2 {
            return Err(Error::TooShort);
        }

        let n = self.epochs[0].estimate.len();
        for epoch in &self.epochs {
            if epoch.estimate.len() != n {
                return Err(Error::WidthChanged {
                    at: epoch.time_nsec,
                    from: n,
                    to: epoch.estimate.len(),
                });
            }
        }

        // Start each epoch at its filtered answer.
        let mut out: Vec<Smoothed> = self
            .epochs
            .iter()
            .map(|e| Smoothed {
                time_nsec: e.time_nsec,
                estimate: e.estimate.clone(),
                covariance: e.covariance.clone(),
            })
            .collect();

        for k in (0..self.epochs.len() - 1).rev() {
            let epoch = &self.epochs[k];
            let Some(predicted) = &epoch.predicted else {
                // No prediction; earlier epochs stay at their filtered estimate.
                break;
            };

            let inverse = predicted
                .covariance
                .clone()
                .try_inverse()
                .ok_or(Error::Singular {
                    at: self.epochs[k + 1].time_nsec,
                })?;
            let gain = &epoch.covariance * epoch.transition.transpose() * inverse;

            let estimate_gap = &out[k + 1].estimate - &predicted.estimate;
            let covariance_gap = &out[k + 1].covariance - &predicted.covariance;

            out[k].estimate = &epoch.estimate + &gain * estimate_gap;
            out[k].covariance = &epoch.covariance + &gain * covariance_gap * gain.transpose();
            // Symmetrise against float drift.
            let transposed = out[k].covariance.transpose();
            out[k].covariance = (&out[k].covariance + transposed) * 0.5;
        }

        Ok(out)
    }

    /// The filtered estimate at one time; an error-state caller applies the
    /// smoothed−filtered difference, not the full smoothed estimate.
    pub fn applied_at(&self, time_nsec: i64) -> Option<Vector> {
        self.epochs
            .iter()
            .find(|e| e.time_nsec == time_nsec)
            .map(|e| e.estimate.clone())
    }

    /// The smoothed answer at an exact epoch time.
    pub fn at(&self, time_nsec: i64) -> Option<Smoothed> {
        let smoothed = self.smooth().ok()?;
        smoothed.into_iter().find(|s| s.time_nsec == time_nsec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    struct Walk {
        history: History,
        x: f64,
        p: f64,
        q: f64,
    }

    impl Walk {
        fn new(capacity: usize, p0: f64, q: f64) -> Self {
            Self {
                history: History::new(capacity),
                x: 0.0,
                p: p0,
                q,
            }
        }

        fn step(&mut self, nsec: i64, measurement: Option<(f64, f64)>) {
            if let Some((z, r)) = measurement {
                let gain = self.p / (self.p + r);
                self.x += gain * (z - self.x);
                self.p *= 1.0 - gain;
            }

            self.history.push(Epoch {
                time_nsec: nsec,
                estimate: Vector::from_row_slice(&[self.x]),
                covariance: Matrix::from_row_slice(1, 1, &[self.p]),
                transition: Matrix::identity(1, 1),
                predicted: None,
            });

            self.p += self.q;
            self.history.link_previous(
                Matrix::identity(1, 1),
                Prediction {
                    estimate: Vector::from_row_slice(&[self.x]),
                    covariance: Matrix::from_row_slice(1, 1, &[self.p]),
                },
            );
        }
    }

    #[test]
    fn a_late_measurement_improves_an_earlier_estimate() {
        let mut walk = Walk::new(8, 1.0, 0.1);
        walk.step(0, None);
        walk.step(1_000, None);
        walk.step(2_000, Some((10.0, 0.01)));

        let smoothed = walk.history.smooth().expect("three epochs");
        assert_eq!(smoothed.len(), 3);

        assert!(
            smoothed[2].estimate[0] > 9.9,
            "the last epoch saw the measurement directly and is at {}",
            smoothed[2].estimate[0]
        );
        assert!(
            smoothed[0].estimate[0] > 8.0,
            "the first epoch should have been pulled most of the way to the \
             measurement, and is at {}",
            smoothed[0].estimate[0]
        );

        assert!(
            smoothed[0].estimate[0] < smoothed[1].estimate[0],
            "epoch 0 at {} should be pulled less than epoch 1 at {}",
            smoothed[0].estimate[0],
            smoothed[1].estimate[0]
        );
        assert!(
            smoothed[1].estimate[0] < smoothed[2].estimate[0],
            "epoch 1 at {} should be pulled less than epoch 2 at {}",
            smoothed[1].estimate[0],
            smoothed[2].estimate[0]
        );
    }

    proptest! {
        #[test]
        fn smoothing_never_makes_the_answer_less_certain(
            measurements in prop::collection::vec(
                proptest::option::of((-10.0f64..10.0, 0.05f64..2.0)),
                3..20,
            ),
        ) {
            let mut walk = Walk::new(32, 1.0, 0.1);
            for (epoch, &measurement) in measurements.iter().enumerate() {
                walk.step(epoch as i64 * 1_000, measurement);
            }

            let filtered: Vec<f64> = walk
                .history
                .epochs
                .iter()
                .map(|e| e.covariance[(0, 0)])
                .collect();
            let smoothed = walk.history.smooth().expect("a smoothed history");

            for (i, s) in smoothed.iter().enumerate() {
                prop_assert!(
                    s.covariance[(0, 0)] <= filtered[i] + 1e-9,
                    "epoch {}: smoothed variance {} is larger than filtered {}",
                    i,
                    s.covariance[(0, 0)],
                    filtered[i]
                );
                prop_assert!(
                    s.covariance[(0, 0)] > 0.0,
                    "epoch {}: smoothed variance came out at {}",
                    i,
                    s.covariance[(0, 0)]
                );
            }
        }
    }

    #[test]
    fn the_newest_epoch_is_its_own_filtered_answer() {
        let mut walk = Walk::new(8, 1.0, 0.1);
        walk.step(0, Some((3.0, 0.5)));
        walk.step(1_000, Some((4.0, 0.5)));

        let last_filtered = walk.history.epochs.back().expect("two epochs").clone();
        let smoothed = walk.history.smooth().expect("two epochs");
        let last = smoothed.last().expect("two epochs");

        assert_eq!(last.estimate[0], last_filtered.estimate[0]);
        assert_eq!(last.covariance[(0, 0)], last_filtered.covariance[(0, 0)]);
    }

    #[test]
    fn a_state_that_cannot_move_smooths_to_one_answer() {
        let mut walk = Walk::new(8, 1.0, 0.0);
        walk.step(0, None);
        walk.step(1_000, None);
        walk.step(2_000, Some((7.0, 0.1)));

        let smoothed = walk.history.smooth().expect("three epochs");
        let last = smoothed.last().expect("three epochs").estimate[0];
        for (i, s) in smoothed.iter().enumerate() {
            assert!(
                (s.estimate[0] - last).abs() < 1e-9,
                "epoch {i} is at {} and the last is at {last}",
                s.estimate[0]
            );
        }
    }

    #[test]
    fn one_epoch_is_not_a_window() {
        let mut walk = Walk::new(8, 1.0, 0.1);
        walk.step(0, None);
        assert_eq!(walk.history.smooth().unwrap_err(), Error::TooShort);
        assert_eq!(History::new(4).smooth().unwrap_err(), Error::TooShort);
    }

    #[test]
    fn the_window_does_not_grow_past_its_capacity() {
        let mut walk = Walk::new(4, 1.0, 0.1);
        for epoch in 0..20 {
            walk.step(epoch * 1_000, None);
        }
        assert_eq!(walk.history.len(), 4);
        let (first, last) = walk.history.span().expect("four epochs");
        assert_eq!(first, 16_000);
        assert_eq!(last, 19_000);
    }

    #[test]
    fn a_capacity_of_zero_keeps_nothing() {
        let mut walk = Walk::new(0, 1.0, 0.1);
        for epoch in 0..5 {
            walk.step(epoch * 1_000, None);
        }
        assert!(walk.history.is_empty());
    }

    #[test]
    fn an_out_of_order_epoch_is_not_spliced_in() {
        let mut history = History::new(8);
        for nsec in [0, 1_000, 2_000] {
            history.push(Epoch {
                time_nsec: nsec,
                estimate: Vector::zeros(1),
                covariance: Matrix::identity(1, 1),
                transition: Matrix::identity(1, 1),
                predicted: None,
            });
        }
        history.push(Epoch {
            time_nsec: 1_500,
            estimate: Vector::zeros(1),
            covariance: Matrix::identity(1, 1),
            transition: Matrix::identity(1, 1),
            predicted: None,
        });
        assert_eq!(history.len(), 3);
        assert_eq!(history.span().expect("three").1, 2_000);
    }

    #[test]
    fn a_width_change_inside_the_window_is_refused() {
        let mut history = History::new(8);
        history.push(Epoch {
            time_nsec: 0,
            estimate: Vector::zeros(2),
            covariance: Matrix::identity(2, 2),
            transition: Matrix::identity(2, 2),
            predicted: None,
        });
        history.push(Epoch {
            time_nsec: 1_000,
            estimate: Vector::zeros(3),
            covariance: Matrix::identity(3, 3),
            transition: Matrix::identity(3, 3),
            predicted: None,
        });
        assert!(matches!(
            history.smooth().unwrap_err(),
            Error::WidthChanged { .. }
        ));
    }

    #[test]
    fn a_time_inside_the_window_can_be_asked_for() {
        let mut walk = Walk::new(8, 1.0, 0.1);
        walk.step(0, None);
        walk.step(1_000, None);
        walk.step(2_000, Some((10.0, 0.01)));

        let early = walk.history.at(0).expect("inside the window");
        assert!(early.estimate[0] > 8.0, "{}", early.estimate[0]);
        assert!(walk.history.at(500).is_none(), "between two epochs");
        assert!(walk.history.at(9_000).is_none(), "past the window");
    }
}
