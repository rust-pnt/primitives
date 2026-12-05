//! What became of each measurement, for inspection outside the filter. Stores
//! the normalised innovation `d² = rᵀ S⁻¹ r` for each measurement, so a `d²`
//! approaching the bound is visible before it crosses.
//!
//! A *refusal* means the filter understood the measurement and disagreed with
//! it. A *decline* means it did not become a measurement.
//!
//! Only the latest value for each label is stored; a poisoned lock is ignored.

use alloc::borrow::ToOwned;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

/// One measurement's last result at the gate.
#[derive(Debug, Clone, PartialEq)]
pub struct Residual {
    /// The label.
    pub label: String,
    /// `d² = rᵀ S⁻¹ r`, the squared normalised innovation. Dimensionless, so a
    /// caller can compare a position residual with a velocity residual.
    pub distance: f64,
    /// `gate²`, the value that the code compares `distance` with. `None` when
    /// there is no gate, and then `accepted` is always true.
    pub bound: Option<f64>,
    /// True if the filter used the measurement.
    pub accepted: bool,
    /// How many measurements with this label reached the gate, this one
    /// included. A caller can then see the difference between this result and
    /// the one before it.
    pub observations: u64,
}

/// A measurement that did not reach the gate, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declined {
    /// The label.
    pub label: String,
    /// Why the last one was declined. A fixed string, for matching.
    pub reason: &'static str,
    /// How many were declined since the filter started. Monotonic.
    pub count: u64,
}

/// What became of each measurement.
#[derive(Debug, Default)]
pub struct Residuals {
    latest: Mutex<BTreeMap<String, Residual>>,
    declined: Mutex<BTreeMap<String, Declined>>,
}

impl Residuals {
    /// An empty record.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record what the gate decided. This function keeps a non-finite distance
    /// as it came: it means the innovation covariance is not usable.
    pub fn record(&self, label: &str, distance: f64, bound: Option<f64>, accepted: bool) {
        let Ok(mut latest) = self.latest.lock() else {
            return;
        };
        let observations = latest.get(label).map_or(1, |r| r.observations + 1);
        latest.insert(
            label.to_owned(),
            Residual {
                label: label.to_owned(),
                distance,
                bound,
                accepted,
                observations,
            },
        );
    }

    /// Record that a measurement did not become one. Call this only for a
    /// message this label is meant to handle.
    pub fn decline(&self, label: &str, reason: &'static str) {
        let Ok(mut declined) = self.declined.lock() else {
            return;
        };
        let entry = declined.entry(label.to_owned()).or_insert(Declined {
            label: label.to_owned(),
            reason,
            count: 0,
        });
        entry.reason = reason;
        entry.count += 1;
    }

    /// Each measurement that this filter declined, in label sequence.
    pub fn declines(&self) -> Vec<Declined> {
        self.declined
            .lock()
            .map(|d| d.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Each measurement's last residual, in label sequence.
    pub fn latest(&self) -> Vec<Residual> {
        self.latest
            .lock()
            .map(|latest| latest.values().cloned().collect())
            .unwrap_or_default()
    }

    /// `None` for a label that has not reached the gate.
    pub fn latest_for(&self, label: &str) -> Option<Residual> {
        self.latest.lock().ok()?.get(label).cloned()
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
    fn declines_accumulate_and_keep_the_latest_reason() {
        let residuals = Residuals::new();
        assert!(residuals.declines().is_empty());

        residuals.decline("pinson_barometer", "outside the band");
        residuals.decline("pinson_barometer", "outside the band");
        residuals.decline("pinson_barometer", "no usable variance");

        let declined = residuals.declines();
        assert_eq!(declined.len(), 1, "one label, one entry");
        assert_eq!(declined[0].count, 3);
        assert_eq!(declined[0].reason, "no usable variance");
    }

    #[test]
    fn a_decline_and_a_residual_are_kept_apart() {
        let residuals = Residuals::new();
        residuals.decline("pinson_barometer", "outside the band");
        residuals.record("pinson_barometer", 2.0, Some(25.0), true);

        assert_eq!(residuals.declines()[0].count, 1, "still counted");
        assert_eq!(residuals.latest()[0].distance, 2.0);
        assert!(residuals.latest()[0].accepted);
    }

    #[test]
    fn the_latest_replaces_the_one_before() {
        let residuals = Residuals::new();
        assert!(residuals.is_empty());

        residuals.record("position", 1.5, Some(25.0), true);
        residuals.record("position", 4.0, Some(25.0), true);

        let latest = residuals.latest();
        assert_eq!(latest.len(), 1);
        assert_eq!(latest[0].distance, 4.0);
    }

    #[test]
    fn measurements_are_kept_apart() {
        let residuals = Residuals::new();
        residuals.record("position", 1.0, Some(25.0), true);
        residuals.record("velocity", 900.0, Some(25.0), false);

        let latest = residuals.latest();
        assert_eq!(latest.len(), 2);
        // Labels come back in insertion order.
        assert_eq!(latest[0].label, "position");
        assert_eq!(latest[1].label, "velocity");
        assert!(latest[0].accepted);
        assert!(!latest[1].accepted);
    }

    #[test]
    fn a_broken_innovation_is_recorded_as_broken() {
        let residuals = Residuals::new();
        residuals.record("position", 1.0, Some(25.0), true);
        residuals.record("position", f64::NAN, Some(25.0), false);

        let latest = residuals.latest();
        assert!(latest[0].distance.is_nan(), "{:?}", latest[0]);
        assert!(!latest[0].accepted);
    }

    /// With no gate there is no bound.
    #[test]
    fn an_ungated_filter_reports_no_bound() {
        let residuals = Residuals::new();
        residuals.record("position", 1e6, None, true);

        assert_eq!(residuals.latest()[0].bound, None);
        assert!(residuals.latest()[0].accepted);
    }
}
