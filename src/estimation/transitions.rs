//! The transition each block produced, kept for a backward pass. Recomputing
//! `Phi` later would linearise about a state the filter did not propagate
//! through.
//!
//! Nothing is recorded for an external state block, so the joint matrix has a
//! gap there. See [`Transitions::at`].

use alloc::borrow::ToOwned;
use alloc::collections::BTreeMap;
use alloc::string::String;
use std::sync::Mutex;

use crate::estimation::Matrix;

/// One block's transition across one interval.
#[derive(Debug, Clone)]
pub struct Transition {
    /// The block's label.
    pub label: String,
    /// The end of the interval this propagated to, in whole nanoseconds from
    /// the caller's epoch.
    pub to: i64,
    /// `Phi` for this block's own states, square and the block's width.
    pub phi: Matrix,
}

/// What each block last propagated with. One entry for each label, read
/// directly after the propagation it belongs to.
#[derive(Debug, Default)]
pub struct Transitions {
    latest: Mutex<BTreeMap<String, Transition>>,
}

impl Transitions {
    /// An empty record.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record what a block propagated with. This does not fail.
    pub fn record(&self, label: &str, to: i64, phi: Matrix) {
        let Ok(mut latest) = self.latest.lock() else {
            return;
        };
        latest.insert(
            label.to_owned(),
            Transition {
                label: label.to_owned(),
                to,
                phi,
            },
        );
    }

    /// The transition `label` propagated to `to`, matched by time. A block that
    /// errored in `generate_dynamics` reuses the previous interval's matrix.
    pub fn at(&self, label: &str, to: i64) -> Option<Matrix> {
        let latest = self.latest.lock().ok()?;
        let held = latest.get(label)?;
        (held.to == to).then(|| held.phi.clone())
    }

    /// True with nothing recorded.
    pub fn is_empty(&self) -> bool {
        self.latest.lock().map(|l| l.is_empty()).unwrap_or(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transition_comes_back_for_the_epoch_it_belongs_to() {
        let transitions = Transitions::new();
        transitions.record("pinson15", 100, Matrix::identity(15, 15));

        assert!(transitions.at("pinson15", 100).is_some());
    }

    #[test]
    fn the_previous_interval_is_not_offered_for_this_one() {
        let transitions = Transitions::new();
        transitions.record("pinson15", 100, Matrix::identity(15, 15));

        assert!(transitions.at("pinson15", 200).is_none());
    }

    #[test]
    fn a_block_that_never_recorded_has_nothing() {
        let transitions = Transitions::new();
        transitions.record("pinson15", 100, Matrix::identity(15, 15));

        assert!(transitions.at("someone_elses_block", 100).is_none());
    }
}
