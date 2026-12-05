//! A mean and a covariance, with the layout rules a filter over them obeys.
//!
//! A new block goes at the end, never into a gap a removal left. A removal
//! moves the states above it down. A rejected write leaves the filter
//! unchanged.
//!
//! No lock here; the needed discipline depends on the caller.

use alloc::format;
use alloc::string::String;

use super::{Matrix, StateRange, Vector};
use crate::{Error, Result};

/// A state vector and its covariance. Each failure returns before a write.
#[derive(Debug, Clone)]
pub struct Joint {
    /// The state vector.
    pub x: Vector,
    /// The covariance.
    pub p: Matrix,
}

impl Joint {
    /// An empty state, no columns.
    pub fn new() -> Self {
        Self {
            x: Vector::zeros(0),
            p: Matrix::zeros(0, 0),
        }
    }

    /// The number of states.
    pub fn num_states(&self) -> usize {
        self.x.len()
    }

    /// Append `M` states, with their own covariance and their correlation with
    /// the existing states. New states go at the end; the layout maps columns
    /// to blocks by position.
    pub fn add(
        &mut self,
        initial_estimate: Vector,
        initial_covariance: Matrix,
        cross_covariance: Option<Matrix>,
    ) -> Result<StateRange> {
        let n = self.num_states();
        let m = initial_estimate.len();
        if m == 0 {
            return Err(Error::Dimension(String::from(
                "a state block of no states names nothing and nothing can be \
                 attributed to it; got a 0x1 initial estimate",
            )));
        }
        if initial_covariance.nrows() != m || initial_covariance.ncols() != m {
            return Err(Error::Dimension(format!(
                "an initial estimate of {m} states needs a {m}x{m} covariance, got {}x{}",
                initial_covariance.nrows(),
                initial_covariance.ncols()
            )));
        }
        if let Some(cross) = &cross_covariance
            && (cross.nrows() != n || cross.ncols() != m)
        {
            return Err(Error::Dimension(format!(
                "a cross-covariance between {n} existing states and {m} new ones \
                 must be {n}x{m}, got {}x{}",
                cross.nrows(),
                cross.ncols()
            )));
        }

        // No symmetry check: a tolerance needs units (m² or rad²) unknown here.

        let total = n + m;
        let mut x = Vector::zeros(total);
        x.rows_mut(0, n).copy_from(&self.x);
        x.rows_mut(n, m).copy_from(&initial_estimate);

        let mut p = Matrix::zeros(total, total);
        p.view_mut((0, 0), (n, n)).copy_from(&self.p);
        p.view_mut((n, n), (m, m)).copy_from(&initial_covariance);
        if let Some(cross) = &cross_covariance {
            // One corner given; fill it and its transpose.
            p.view_mut((0, n), (n, m)).copy_from(cross);
            p.view_mut((n, 0), (m, n)).copy_from(&cross.transpose());
        }

        self.x = x;
        self.p = p;
        Ok(StateRange::new(n, m))
    }

    /// Remove a range of states from `x` and `P`, and move the states above it
    /// down.
    pub fn remove(&mut self, range: StateRange) -> Result<()> {
        let n = self.num_states();
        // Bound-check the end even when the range is empty.
        let end = range.first().checked_add(range.count()).ok_or_else(|| {
            Error::OutOfRange(format!(
                "states {}..+{} overflow, and this filter has {n}",
                range.first(),
                range.count()
            ))
        })?;
        if end > n {
            return Err(Error::OutOfRange(format!(
                "states {}..{end} are not in a filter of {n} states",
                range.first()
            )));
        }
        if range.is_empty() {
            return Ok(());
        }

        self.x = self.x.clone().remove_rows(range.first(), range.count());
        self.p = self
            .p
            .clone()
            .remove_rows(range.first(), range.count())
            .remove_columns(range.first(), range.count());
        Ok(())
    }

    /// Overwrite a range of the estimate, and do not change `P`.
    pub fn set_estimate_slice(&mut self, estimate: &Vector, first_index: usize) -> Result<()> {
        let n = self.num_states();
        let rows = estimate.len();
        let end = first_index.checked_add(rows).ok_or_else(|| {
            Error::Dimension(format!(
                "an estimate of {rows} states at index {first_index} overflows, \
                 and this filter has {n} states"
            ))
        })?;
        if end > n {
            return Err(Error::Dimension(format!(
                "an estimate of {rows} states at index {first_index} needs {end} \
                 states, and this filter has {n}"
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        self.x.rows_mut(first_index, rows).copy_from(estimate);
        Ok(())
    }

    /// Overwrite one rectangle of `P`, and its mirror across the diagonal.
    ///
    /// The mirror may be left unspecified. A factorised form `U D Uᵀ` is
    /// symmetric, so both corners are written. [`write_mirrored_block`] states
    /// the order.
    pub fn set_block(
        &mut self,
        covariance: &Matrix,
        first_row: usize,
        first_col: usize,
    ) -> Result<()> {
        let n = self.num_states();
        let (rows, cols) = (covariance.nrows(), covariance.ncols());
        let (last_row, last_col) = match (first_row.checked_add(rows), first_col.checked_add(cols))
        {
            (Some(r), Some(c)) => (r, c),
            _ => {
                return Err(Error::Dimension(format!(
                    "a {rows}x{cols} block at ({first_row}, {first_col}) overflows, \
                     and this filter's P is {n}x{n}"
                )));
            }
        };
        if last_row > n || last_col > n {
            return Err(Error::Dimension(format!(
                "a {rows}x{cols} block at ({first_row}, {first_col}) reaches \
                 ({last_row}, {last_col}), and this filter's P is {n}x{n}"
            )));
        }
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        write_mirrored_block(&mut self.p, covariance, first_row, first_col);
        Ok(())
    }
}

/// Write `covariance` into `p` with its top-left corner at
/// `(first_row, first_col)`, and its transpose into the mirror across the
/// diagonal.
///
/// This function is the one statement of the mirror rule, so each filter
/// writes a block the same way.
/// The caller examines the bounds first, at whatever price its own
/// representation puts on a refusal.
///
/// The transpose goes down first.
/// A block that straddles the diagonal keeps the value that the caller
/// wrote, in the corner that the caller named.
pub fn write_mirrored_block(
    p: &mut Matrix,
    covariance: &Matrix,
    first_row: usize,
    first_col: usize,
) {
    let (rows, cols) = (covariance.nrows(), covariance.ncols());
    p.view_mut((first_col, first_row), (cols, rows))
        .copy_from(&covariance.transpose());
    p.view_mut((first_row, first_col), (rows, cols))
        .copy_from(covariance);
}

impl Default for Joint {
    fn default() -> Self {
        Self::new()
    }
}

impl Joint {
    /// Make `P` symmetric again.
    /// Each estimator calls this at the end of its own propagate and update.
    /// [`Joint::set_block`] writes the two corners itself, and needs none of
    /// this.
    pub fn symmetrise(&mut self) {
        let transposed = self.p.transpose();
        self.p = (&self.p + transposed) * 0.5;
    }
}
