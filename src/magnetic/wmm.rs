//! The field is the gradient of a potential expanded in Schmidt semi-normalised
//! associated Legendre functions:
//!
//! ```text
//! V = a Σ_n (a/r)^(n+1) Σ_m (g_nm cos(mλ) + h_nm sin(mλ)) P_nm(sin φ')
//! ```
//!
//! with `a` the reference radius, `φ'` geocentric latitude and `λ` longitude.
//! Declination is `atan2(B_east, B_north)`.
//!
//! This module advances the coefficients linearly from the model epoch, as the
//! WMM documentation states. They are valid only for the five-year window of
//! the model.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// One `n, m` pair of Gauss coefficients and their rates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coefficient {
    /// Degree.
    pub n: usize,
    /// Order.
    pub m: usize,
    /// The `g` coefficient, nT at the epoch.
    pub g: f64,
    /// The `h` coefficient, nT at the epoch.
    pub h: f64,
    /// The `g` rate, nT per year.
    pub g_dot: f64,
    /// The `h` rate, nT per year.
    pub h_dot: f64,
}

/// A geomagnetic model: Gauss coefficients at a decimal-year epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// The decimal year of the coefficients.
    pub epoch: f64,
    /// The model name.
    pub name: String,
    /// The maximum degree.
    pub degree: usize,
    /// The Gauss coefficients.
    pub coefficients: Vec<Coefficient>,
}

/// WGS-84, the datum of the WMM, from the ellipsoid module. The model shares
/// that datum rather than repeating its digits.
const SEMI_MAJOR_KM: f64 = crate::geodesy::wgs84::SEMI_MAJOR_AXIS / 1000.0;
use crate::geodesy::wgs84::FLATTENING;
/// The model's reference radius, distinct from the ellipsoid semi-major axis.
const GEOMAGNETIC_RADIUS_KM: f64 = 6371.2;

impl Model {
    /// Parse a `.COF` file: a header line of epoch, model name and release
    /// date, then one line for each coefficient of `n m g h g_dot h_dot`. A
    /// line of nines ends the file. This function splits on whitespace, because
    /// published files disagree about the columns.
    pub fn parse(text: &str) -> crate::Result<Self> {
        use crate::Error::Parse;
        let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());

        let header = lines
            .next()
            .ok_or_else(|| Parse(String::from("the file is empty")))?;
        let mut fields = header.split_whitespace();
        let epoch: f64 = fields
            .next()
            .ok_or_else(|| Parse(String::from("the header has no epoch")))?
            .parse()
            .map_err(|_| Parse(String::from("the epoch is not a number")))?;
        let name = fields.next().unwrap_or("unnamed").to_owned();

        let mut coefficients = Vec::new();
        let mut degree = 0usize;
        for line in lines {
            // The terminator line begins with 9999.
            if line.starts_with("9999") {
                break;
            }
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() < 6 {
                return Err(Parse(format!("`{line}` is not n m g h g_dot h_dot")));
            }
            let num = |i: usize| -> crate::Result<f64> {
                f[i].parse()
                    .map_err(|_| Parse(format!("`{}` in `{line}` is not a number", f[i])))
            };
            let n = num(0)? as usize;
            let m = num(1)? as usize;
            if m > n {
                return Err(Parse(format!(
                    "`{line}` has m > n, which is not a coefficient"
                )));
            }
            degree = degree.max(n);
            coefficients.push(Coefficient {
                n,
                m,
                g: num(2)?,
                h: num(3)?,
                g_dot: num(4)?,
                h_dot: num(5)?,
            });
        }

        if coefficients.is_empty() {
            return Err(Parse(String::from("the file carries no coefficients")));
        }
        Ok(Self {
            epoch,
            name,
            degree,
            coefficients,
        })
    }

    /// The field in nT, as north/east/down. `height_km` is above the
    /// ellipsoid, `year` a decimal year.
    pub fn field(&self, lat_deg: f64, lon_deg: f64, height_km: f64, year: f64) -> [f64; 3] {
        let dt = year - self.epoch;
        let lambda = lon_deg.to_radians();
        let phi = lat_deg.to_radians();

        // Geodetic to geocentric: the expansion centres on the Earth, and the
        // latitudes differ by up to 0.19°.
        let e2 = FLATTENING * (2.0 - FLATTENING);
        let rc = SEMI_MAJOR_KM / (1.0 - e2 * phi.sin().powi(2)).sqrt();
        let p = (rc + height_km) * phi.cos();
        let z = (rc * (1.0 - e2) + height_km) * phi.sin();
        let r = (p * p + z * z).sqrt();
        let phi_prime = (z / r).asin();

        let (sin_phi, cos_phi) = phi_prime.sin_cos();
        // The east component divides by `cos_phi`, zero at the pole. Nudge it
        // to avoid a branch; the field is continuous there.
        let cos_phi = if cos_phi.abs() < 1e-10 {
            1e-10
        } else {
            cos_phi
        };

        let (legendre, derivative) = schmidt(self.degree, sin_phi, cos_phi);

        let mut bx = 0.0; // north, geocentric
        let mut by = 0.0; // east
        let mut bz = 0.0; // down

        for c in &self.coefficients {
            if c.n == 0 {
                continue;
            }
            let g = c.g + c.g_dot * dt;
            let h = c.h + c.h_dot * dt;
            let ratio = (GEOMAGNETIC_RADIUS_KM / r).powi(c.n as i32 + 2);
            let (sin_ml, cos_ml) = ((c.m as f64) * lambda).sin_cos();
            let idx = index(c.n, c.m);

            bx -= ratio * (g * cos_ml + h * sin_ml) * derivative[idx];
            by += ratio * (c.m as f64) * (g * sin_ml - h * cos_ml) * legendre[idx] / cos_phi;
            bz -= ratio * (c.n as f64 + 1.0) * (g * cos_ml + h * sin_ml) * legendre[idx];
        }

        // Back to geodetic: rotate north and down by the latitude difference.
        let d = phi_prime - phi;
        let (sin_d, cos_d) = d.sin_cos();
        [bx * cos_d - bz * sin_d, by, bx * sin_d + bz * cos_d]
    }

    /// The angle from true north to magnetic north, in degrees, positive east.
    pub fn declination(&self, lat_deg: f64, lon_deg: f64, height_km: f64, year: f64) -> f64 {
        let [north, east, _down] = self.field(lat_deg, lon_deg, height_km, year);
        east.atan2(north).to_degrees()
    }
}

/// Where `n, m` sits in a triangular array.
pub(crate) fn index(n: usize, m: usize) -> usize {
    n * (n + 1) / 2 + m
}

/// Schmidt semi-normalised associated Legendre functions and their derivatives
/// with respect to latitude, up to `degree`. The Gauss coefficients use the
/// semi-normalised convention, thus this recursion is in that form directly and
/// does not normalise at the end.
///
/// ```text
/// P(0,0) = 1                                    dP(0,0) = 0
/// P(1,0) = s                                    dP(1,0) = c
/// P(n,n) = sqrt((2n-1)/2n) c P(n-1,n-1)
/// P(n,m) = [(2n-1) s P(n-1,m) - r(n-1,m) P(n-2,m)] / r(n,m)
/// ```
///
/// with `s = sin(lat)`, `c = cos(lat)` and `r(n,m) = sqrt(n^2 - m^2)`.
pub(crate) fn schmidt(degree: usize, sin_phi: f64, cos_phi: f64) -> (Vec<f64>, Vec<f64>) {
    let size = index(degree, degree) + 1;
    let mut p = vec![0.0; size];
    let mut dp = vec![0.0; size];

    p[index(0, 0)] = 1.0;
    dp[index(0, 0)] = 0.0;

    for n in 1..=degree {
        for m in 0..=n {
            let i = index(n, m);
            if n == m {
                let prev = index(n - 1, m - 1);
                // n == 1 is the seed: P(1,1) = c exactly, with no factor.
                let f = if n == 1 {
                    1.0
                } else {
                    ((2 * n - 1) as f64 / (2 * n) as f64).sqrt()
                };
                p[i] = f * cos_phi * p[prev];
                dp[i] = f * (cos_phi * dp[prev] - sin_phi * p[prev]);
            } else {
                let r = |a: usize, b: usize| ((a * a) as f64 - (b * b) as f64).sqrt();
                let one = index(n - 1, m);
                let two = (m + 2 <= n).then(|| index(n - 2, m));
                let scale = r(n, m);
                let back = if n >= 2 { r(n - 1, m) } else { 0.0 };

                p[i] = ((2 * n - 1) as f64 * sin_phi * p[one] - back * two.map_or(0.0, |t| p[t]))
                    / scale;
                dp[i] = ((2 * n - 1) as f64 * (cos_phi * p[one] + sin_phi * dp[one])
                    - back * two.map_or(0.0, |t| dp[t]))
                    / scale;
            }
        }
    }

    (p, dp)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed forms up to degree two, with `s = sin(lat)` and `c = cos(lat)`:
    ///
    /// | n,m | P            |
    /// |-----|--------------|
    /// | 0,0 | 1            |
    /// | 1,0 | s            |
    /// | 1,1 | c            |
    /// | 2,0 | (3s^2 - 1)/2 |
    /// | 2,1 | sqrt(3) s c  |
    /// | 2,2 | sqrt(3) c^2 / 2 |
    #[test]
    fn the_legendre_functions_match_their_closed_forms() {
        for lat_deg in [0.0f64, 23.5, 45.0, -60.0, 89.0] {
            let (s, c) = lat_deg.to_radians().sin_cos();
            let (p, _) = schmidt(2, s, c);
            let close = |got: f64, want: f64, what: &str| {
                assert!(
                    (got - want).abs() < 1e-12,
                    "{what} at {lat_deg} deg: got {got}, want {want}"
                );
            };
            close(p[index(0, 0)], 1.0, "P(0,0)");
            close(p[index(1, 0)], s, "P(1,0)");
            close(p[index(1, 1)], c, "P(1,1)");
            close(p[index(2, 0)], (3.0 * s * s - 1.0) / 2.0, "P(2,0)");
            close(p[index(2, 1)], 3.0_f64.sqrt() * s * c, "P(2,1)");
            close(p[index(2, 2)], 3.0_f64.sqrt() * c * c / 2.0, "P(2,2)");
        }
    }

    /// An error in the derivative recursion tilts the field north-south, but it
    /// does not change the magnitude much.
    #[test]
    fn the_derivatives_match_the_functions_they_come_from() {
        let h = 1e-6;
        for lat_deg in [0.0f64, 30.0, -45.0, 70.0] {
            let phi = lat_deg.to_radians();
            let (s, c) = phi.sin_cos();
            let (_, dp) = schmidt(4, s, c);

            let (sp, cp) = (phi + h).sin_cos();
            let (sm, cm) = (phi - h).sin_cos();
            let (plus, _) = schmidt(4, sp, cp);
            let (minus, _) = schmidt(4, sm, cm);

            for n in 0..=4 {
                for m in 0..=n {
                    let i = index(n, m);
                    let numeric = (plus[i] - minus[i]) / (2.0 * h);
                    assert!(
                        (dp[i] - numeric).abs() < 1e-6,
                        "dP({n},{m}) at {lat_deg} deg: got {}, numerically {numeric}",
                        dp[i]
                    );
                }
            }
        }
    }
}
