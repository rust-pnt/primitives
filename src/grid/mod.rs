//! A regular grid of samples in latitude and longitude, and what it reads at a
//! position between them.
//!
//! A cell of `NaN` is no data. Zero is data.
//!
//! A grid is an array with a corner and a step. Any convention for sharing one
//! between processes is defined elsewhere.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::{Error, Result};

mod deflection;

pub use deflection::{Deflection, from_geoid as deflection_from_geoid, grids_from_geoid};

/// `x.rem_euclid(m)`.
///
/// `core` puts this on `f64` only with `std`, and `num_traits` provides it on
/// a different trait that takes references, so neither name works on both. The
/// two arms are the same operation.
fn rem_euclid(x: f64, m: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.rem_euclid(m)
    }
    #[cfg(not(feature = "std"))]
    {
        num_traits::Euclid::rem_euclid(&x, &m)
    }
}

/// A regular grid of samples in latitude and longitude.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    /// The latitude of row 0, in degrees.
    pub lat0: f64,
    /// The longitude of column 0, in degrees.
    pub lon0: f64,
    /// The degrees of latitude between rows. This is negative for a dataset
    /// that goes north to south, and most datasets do.
    pub dlat: f64,
    /// The degrees of longitude between columns.
    pub dlon: f64,
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Row-major, `rows * cols` long.
    pub values: Vec<f32>,
    /// What a value means: `"metres"`, `"degrees"`. Free text.
    pub units: String,
    /// The reference surface of the values: `"AHD"`, `"AVWS"`, `"geoid"`,
    /// `"ellipsoid"`. Empty where the question does not apply, as for magnetic
    /// declination. Empty where the question does not apply.
    pub surface: String,
}

impl Grid {
    /// Make a grid, and check that its fields agree with each other.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lat0: f64,
        lon0: f64,
        dlat: f64,
        dlon: f64,
        rows: usize,
        cols: usize,
        values: Vec<f32>,
        units: impl Into<String>,
        surface: impl Into<String>,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(Error::Dimension(String::from(
                "a grid needs at least one row and one column",
            )));
        }
        if values.len() != rows * cols {
            return Err(Error::Dimension(format!(
                "a {rows}x{cols} grid needs {} values, got {}",
                rows * cols,
                values.len()
            )));
        }
        // A zero step divides by zero in each lookup.
        if dlat == 0.0 || dlon == 0.0 {
            return Err(Error::Dimension(String::from(
                "a grid step of zero describes no grid",
            )));
        }
        Ok(Self {
            lat0,
            lon0,
            dlat,
            dlon,
            rows,
            cols,
            values,
            units: units.into(),
            surface: surface.into(),
        })
    }

    /// The value at a cell, or `None` where the cell is not in the grid or has
    /// no data.
    pub fn at(&self, row: usize, col: usize) -> Option<f32> {
        // This code checks against the width, and does not leave it to the flat
        // index: row-major arithmetic turns a column east of the last column
        // into the first column of the row below.
        if col >= self.cols {
            return None;
        }
        let v = *self.values.get(row * self.cols + col)?;
        (!v.is_nan()).then_some(v)
    }

    /// True if the column after the last one is the first one again: a
    /// one-degree global grid of 360 columns wraps, and one of 361 does not.
    /// The tolerance is a thousandth of a cell, for bounds published to six
    /// decimals.
    fn columns_wrap(&self) -> bool {
        let step = self.dlon.abs();
        (self.cols as f64 * step - 360.0).abs() < 1e-3 * step
    }

    /// The fractional column a longitude falls in, or `None` where the grid
    /// does not reach it. This function tries a longitude that misses one more
    /// time, a revolution away: 175 west is 185 east.
    fn column(&self, longitude_deg: f64) -> Option<f64> {
        // On a global dataset the cell between the last column and the first
        // covers ground. The limit goes one cell after the last column.
        let limit = if self.columns_wrap() {
            self.cols as f64
        } else {
            (self.cols - 1) as f64
        };

        let x = (longitude_deg - self.lon0) / self.dlon;
        if !x.is_finite() {
            return None;
        }
        // Where the caller pointed, before the position of the wrap.
        if (0.0..=limit).contains(&x) {
            return Some(x);
        }
        let wrapped = rem_euclid(x, 360.0 / self.dlon.abs());
        (0.0..=limit).contains(&wrapped).then_some(wrapped)
    }

    /// Bilinear interpolation at a position, or `None` if the position is not
    /// in the grid, or if a corner it uses has no data. Longitude wraps,
    /// latitude does not.
    pub fn sample(&self, latitude_deg: f64, longitude_deg: f64) -> Option<f64> {
        let x = self.column(longitude_deg)?;
        let y = (latitude_deg - self.lat0) / self.dlat;
        // The last row is an edge past the last cell. The finite check comes first
        // because a `NaN` latitude fails each comparison below.
        if !y.is_finite() || y < 0.0 || y > (self.rows - 1) as f64 {
            return None;
        }

        let r0 = y.floor() as usize;
        let c0 = x.floor() as usize;
        let fy = y - r0 as f64;
        let fx = x - c0 as f64;
        let r1 = (r0 + 1).min(self.rows - 1);
        // East of the last column is the first again, on a grid that wraps. On
        // a grid that does not wrap, it is the last column itself.
        let (c0, c1) = if self.columns_wrap() {
            (c0 % self.cols, (c0 + 1) % self.cols)
        } else {
            (c0, (c0 + 1).min(self.cols - 1))
        };

        // The loop ignores a zero-weight corner, so a hole does not reach a
        // cell in all directions.
        let mut total = 0.0;
        let mut weight = 0.0;
        for (r, c, w) in [
            (r0, c0, (1.0 - fy) * (1.0 - fx)),
            (r0, c1, (1.0 - fy) * fx),
            (r1, c0, fy * (1.0 - fx)),
            (r1, c1, fy * fx),
        ] {
            if w == 0.0 {
                continue;
            }
            // A necessary corner with no data refuses the full sample. This
            // code does not normalise again across the other corners.
            total += self.at(r, c)? as f64 * w;
            weight += w;
        }
        // `weight` is 1 by construction. The division checks that it is.
        (weight > 0.0).then_some(total / weight)
    }
}
