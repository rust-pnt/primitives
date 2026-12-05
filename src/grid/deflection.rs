//! Deflections of the vertical, from a geoid grid.
//!
//! The geoid is an equipotential surface, so gravity is perpendicular to it at
//! all points. Where the geoid slopes, the plumb line leans, and the slope is
//! the lean:
//!
//! ```text
//! xi  = -(1/R) dN/dphi                north-south, radians
//! eta = -(1/(R cos phi)) dN/dlambda   east-west, radians
//! ```
//!
//! from Bruns' formula `N = T/gamma`. `R` is the local radius of curvature (not
//! a mean Earth radius; they differ by 0.3%).
//!
//! The step for the differences is a full grid cell. [`Grid::sample`] is
//! bilinear, so a shorter step makes the direction of gravity jump at each cell
//! boundary. The result resolves nothing shorter than the grid step.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::geodesy::wgs84::Curvature;
use crate::quantity::{Angle, AngleExt};

use crate::grid::Grid;

/// A deflection of the vertical, in radians.
///
/// `xi = Phi - phi`, astronomic latitude minus geodetic: positive where the
/// *upward* vertical leans north of the ellipsoid normal, and `eta` the same
/// about east. Two minus signs follow, and one must not cancel the other. The
/// first is in `xi = -(1/R) dN/dphi`. The second is in
/// `pnt_primitives::inertial::Nominal::gravity_ned`, where gravity points in the
/// opposite direction.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Deflection {
    /// North-south, `Phi - phi`, radians.
    pub xi: f64,
    /// East-west, radians, positive where the upward vertical leans east.
    pub eta: f64,
}

/// The deflection of the vertical that a geoid grid gives at one place. `None`
/// off the coverage, or where one of the four samples is missing.
pub fn from_geoid(geoid: &Grid, latitude_deg: f64, longitude_deg: f64) -> Option<Deflection> {
    // A full cell on each side. See the module docs.
    let dphi = geoid.dlat.abs();
    let dlambda = geoid.dlon.abs();
    if !(dphi > 0.0 && dlambda > 0.0) {
        return None;
    }

    let north = geoid.sample(latitude_deg + dphi, longitude_deg)?;
    let south = geoid.sample(latitude_deg - dphi, longitude_deg)?;
    let east = geoid.sample(latitude_deg, longitude_deg + dlambda)?;
    let west = geoid.sample(latitude_deg, longitude_deg - dlambda)?;

    let latitude = Angle::from_degrees(latitude_deg);
    let Curvature {
        meridian,
        prime_vertical,
    } = Curvature::at(latitude);

    // Ground metres per radian; the east-west term includes cos(phi).
    let per_radian_north = meridian;
    let per_radian_east = prime_vertical * latitude.as_radians().cos();
    if !(per_radian_east.is_finite() && per_radian_east.abs() > 0.0) {
        // At a pole east collapses and the derivative is undefined.
        return None;
    }

    let two_dphi = 2.0 * Angle::from_degrees(dphi).as_radians();
    let two_dlambda = 2.0 * Angle::from_degrees(dlambda).as_radians();

    // Central differences, then the negative slope. See [`Deflection`].
    let dn_dphi = (north - south) / two_dphi;
    let dn_dlambda = (east - west) / two_dlambda;

    Some(Deflection {
        xi: -dn_dphi / per_radian_north,
        eta: -dn_dlambda / per_radian_east,
    })
}

/// Deflection grids at the geoid's own resolution, as `(north, east)` in
/// radians. They share its extent, less one cell of margin at each edge.
pub fn grids_from_geoid(geoid: &Grid) -> crate::Result<(Grid, Grid)> {
    if geoid.rows < 3 || geoid.cols < 3 {
        return Err(crate::Error::Dimension(String::from(
            "a geoid grid needs at least three rows and columns to differentiate; \
             the border has no neighbour on one side",
        )));
    }

    let rows = geoid.rows - 2;
    let cols = geoid.cols - 2;
    let mut xi = Vec::with_capacity(rows * cols);
    let mut eta = Vec::with_capacity(rows * cols);

    for row in 1..geoid.rows - 1 {
        for col in 1..geoid.cols - 1 {
            let latitude = geoid.lat0 + geoid.dlat * row as f64;
            let longitude = geoid.lon0 + geoid.dlon * col as f64;
            match from_geoid(geoid, latitude, longitude) {
                Some(d) => {
                    xi.push(d.xi as f32);
                    eta.push(d.eta as f32);
                }
                // A missing geoid cell yields NaN.
                None => {
                    xi.push(f32::NAN);
                    eta.push(f32::NAN);
                }
            }
        }
    }

    let lat0 = geoid.lat0 + geoid.dlat;
    let lon0 = geoid.lon0 + geoid.dlon;
    // `surface` shows the difference between a derived deflection and a
    // measured one.
    let derived = format!("derived from a {} geoid", geoid.surface);

    Ok((
        Grid::new(
            lat0,
            lon0,
            geoid.dlat,
            geoid.dlon,
            rows,
            cols,
            xi,
            "radians",
            derived.clone(),
        )?,
        Grid::new(
            lat0, lon0, geoid.dlat, geoid.dlon, rows, cols, eta, "radians", derived,
        )?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn a_geoid_sloping_north_tilts_the_upward_vertical_south() {
        // One metre for each 0.01° of latitude, 1.11 km of ground.
        let dlat = 0.01;
        let grid = Grid::new(
            0.0,
            0.0,
            dlat,
            0.01,
            3,
            3,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            "metres",
            "geoid",
        )
        .unwrap();

        let d = from_geoid(&grid, dlat, 0.01).expect("the middle of the grid");

        assert!(
            d.xi < 0.0,
            "rising north tilts the upward vertical south, so xi is negative: {}",
            d.xi
        );

        // Two metres of rise across two rows. The meridian radius at the
        // equator is 6 335 439 m, so 0.02° is 2 211.9 m.
        let ground = Angle::from_degrees(2.0 * dlat).as_radians() * 6_335_439.0;
        let expected = -2.0 / ground;
        assert!(
            (d.xi - expected).abs() < 1e-9,
            "expected {expected}, got {}",
            d.xi
        );
        assert!(d.eta.abs() < 1e-12, "nothing slopes east: {}", d.eta);
    }

    /// A degree of longitude is 111 km at the equator and 56 km at 60° north.
    #[test]
    fn the_east_deflection_carries_the_cosine_of_the_latitude() {
        let build = |lat0: f64| {
            // Equal metric rise at both latitudes; steeper slope to the north.
            Grid::new(
                lat0,
                0.0,
                0.01,
                0.01,
                3,
                3,
                vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
                "metres",
                "geoid",
            )
            .unwrap()
        };

        let at_equator = from_geoid(&build(0.0), 0.01, 0.01).expect("middle");
        let at_high = from_geoid(&build(60.0), 60.01, 0.01).expect("middle");

        assert!(
            at_equator.eta < 0.0,
            "rising east tilts the upward vertical west: {}",
            at_equator.eta
        );

        // 1/cos(60°) is 2. The ratio is under 2 as the prime-vertical radius
        // grows with latitude.
        let ratio = at_high.eta / at_equator.eta;
        assert!(
            (ratio - 2.0).abs() < 0.02,
            "the deflection at 60° should be about twice the equator's, got {ratio}"
        );
    }

    #[test]
    fn a_flat_geoid_has_no_deflection() {
        let grid = Grid::new(0.0, 0.0, 0.01, 0.01, 3, 3, vec![42.0; 9], "metres", "geoid").unwrap();

        let d = from_geoid(&grid, 0.01, 0.01).expect("middle");
        assert_eq!(d.xi, 0.0);
        assert_eq!(d.eta, 0.0);
    }

    #[test]
    fn derived_grids_trim_the_border_and_name_their_provenance() {
        let grid = Grid::new(
            -1.0,
            10.0,
            0.5,
            0.5,
            5,
            7,
            (0..35).map(|i| i as f32).collect(),
            "metres",
            "EGM2008",
        )
        .unwrap();

        let (xi, eta) = grids_from_geoid(&grid).expect("five by seven is enough");
        assert_eq!((xi.rows, xi.cols), (3, 5), "one cell of margin each side");
        assert_eq!(xi.lat0, -0.5);
        assert_eq!(xi.lon0, 10.5);
        assert_eq!(xi.units, "radians");
        assert!(
            xi.surface.contains("derived") && xi.surface.contains("EGM2008"),
            "a consumer has to be able to tell: {}",
            xi.surface
        );
        assert_eq!(eta.units, "radians");
    }

    #[test]
    fn a_grid_with_no_interior_is_refused() {
        let grid = Grid::new(0.0, 0.0, 1.0, 1.0, 2, 2, vec![0.0; 4], "metres", "geoid").unwrap();
        assert!(grids_from_geoid(&grid).is_err());
    }
}
