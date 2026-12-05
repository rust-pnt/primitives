//! Dense `f64` matrices and vectors with runtime dimensions.

use alloc::format;
use alloc::vec::Vec;

use crate::{Error, Result};

/// A dense matrix of `f64` with runtime dimensions, for a block whose width is
/// known only at runtime.
pub type Matrix = nalgebra::DMatrix<f64>;

/// A dense column vector of `f64` with a runtime length.
pub type Vector = nalgebra::DVector<f64>;

/// A borrowed rectangular region of a [`Matrix`].
pub type MatrixView<'a> = nalgebra::DMatrixView<'a, f64>;

/// A mutably borrowed rectangular region of a [`Matrix`].
pub type MatrixViewMut<'a> = nalgebra::DMatrixViewMut<'a, f64>;

/// A borrowed run of adjacent rows of a [`Vector`].
pub type VectorView<'a> = nalgebra::DVectorView<'a, f64>;

/// Make a [`Matrix`] from row-major data, the usual layout for interchange with
/// other code. [`Error::Dimension`] when `data.len() != rows * cols`.
///
/// nalgebra stores column-major, so the elements are transposed on the way in.
pub fn matrix_from_row_major(rows: usize, cols: usize, data: &[f64]) -> Result<Matrix> {
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        Error::Dimension(format!(
            "{rows}x{cols} does not describe an addressable matrix"
        ))
    })?;
    if data.len() != expected {
        return Err(Error::Dimension(format!(
            "{rows}x{cols} needs {expected} elements, got {}",
            data.len()
        )));
    }
    Ok(Matrix::from_row_slice(rows, cols, data))
}

/// The row-major elements of `m`, for a row-major consumer.
pub fn matrix_to_row_major(m: &Matrix) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for row in 0..m.nrows() {
        for col in 0..m.ncols() {
            out.push(m[(row, col)]);
        }
    }
    out
}
