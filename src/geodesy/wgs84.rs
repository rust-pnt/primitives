//! WGS-84, and movement on it.
//!
//! The geodetic frame is WGS-84: latitude and longitude in radians, altitude
//! above the ellipsoid. A radian spans a different distance at each latitude, so
//! offsetting a position by a local displacement is not plain arithmetic.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use crate::frame::Wgs84;
use crate::quantity::{Angle, AngleExt, Length, LengthExt};

/// The semi-major axis, in metres. A WGS-84 defining parameter.
pub const SEMI_MAJOR_AXIS: f64 = 6_378_137.0;

/// The flattening. A WGS-84 defining parameter, which the standard gives as
/// `1/f = 298.257223563`.
pub const FLATTENING: f64 = 1.0 / 298.257_223_563;

/// The first eccentricity squared, `e² = f(2 - f)`.
pub const ECCENTRICITY_SQUARED: f64 = FLATTENING * (2.0 - FLATTENING);

/// The normal gravity at the equator, on the ellipsoid. WGS-84, m/s².
const GAMMA_EQUATOR: f64 = 9.780_325_335_9;

/// Somigliana's constant, `(b·γp)/(a·γe) − 1`.
const SOMIGLIANA_K: f64 = 0.001_931_852_652_458;

/// `ω²a²b/GM`, for the free-air term.
const GRAVITY_M: f64 = 0.003_449_786_506_84;

/// The normal gravity, in metres per second squared, down.
///
/// Somigliana's formula on the ellipsoid, with the standard second-order
/// free-air correction for height. Positive along the D axis of a
/// north-east-down frame.
pub fn normal_gravity(latitude: Angle, altitude: Length) -> f64 {
    let sin_lat = (latitude.as_radians()).sin();
    let sin2 = sin_lat * sin_lat;

    let on_ellipsoid =
        GAMMA_EQUATOR * (1.0 + SOMIGLIANA_K * sin2) / (1.0 - ECCENTRICITY_SQUARED * sin2).sqrt();

    let h = altitude.as_metres();
    let a = SEMI_MAJOR_AXIS;
    let free_air = 1.0 - (2.0 / a) * (1.0 + FLATTENING + GRAVITY_M - 2.0 * FLATTENING * sin2) * h
        + 3.0 * h * h / (a * a);

    on_ellipsoid * free_air
}

/// The gradient of [`normal_gravity`], `(∂γ/∂latitude, ∂γ/∂height)`, in m/s² per
/// radian and m/s² per metre. The Schuler and vertical-channel terms of the
/// error dynamics use it.
pub fn normal_gravity_gradient(latitude: Angle, altitude: Length) -> (f64, f64) {
    let phi = latitude.as_radians();
    let (sin_lat, cos_lat) = (phi.sin(), phi.cos());
    let sin2 = sin_lat * sin_lat;
    // d(sin²φ)/dφ.
    let d_sin2 = 2.0 * sin_lat * cos_lat;

    let a = SEMI_MAJOR_AXIS;
    let h = altitude.as_metres();

    let w = 1.0 - ECCENTRICITY_SQUARED * sin2;
    let w_sqrt = w.sqrt();
    let on_ellipsoid = GAMMA_EQUATOR * (1.0 + SOMIGLIANA_K * sin2) / w_sqrt;
    // d(on_ellipsoid)/d(sin²φ) for γ_e = C(1 + k s)(1 - e² s)^(-1/2).
    let d_ellipsoid_d_sin2 = GAMMA_EQUATOR
        * (SOMIGLIANA_K * w + 0.5 * ECCENTRICITY_SQUARED * (1.0 + SOMIGLIANA_K * sin2))
        / (w * w_sqrt);
    let d_ellipsoid_d_phi = d_ellipsoid_d_sin2 * d_sin2;

    let bracket = 1.0 + FLATTENING + GRAVITY_M - 2.0 * FLATTENING * sin2;
    let free_air = 1.0 - (2.0 / a) * bracket * h + 3.0 * h * h / (a * a);
    let d_free_air_d_phi = (4.0 * FLATTENING * h / a) * d_sin2;
    let d_free_air_d_h = -(2.0 / a) * bracket + 6.0 * h / (a * a);

    let d_gamma_d_phi = d_ellipsoid_d_phi * free_air + on_ellipsoid * d_free_air_d_phi;
    let d_gamma_d_h = on_ellipsoid * d_free_air_d_h;
    (d_gamma_d_phi, d_gamma_d_h)
}

/// The two radii of curvature at a latitude: a displacement north and one east
/// convert to angle by different divisors. A spherical Earth is incorrect by 0.7%
/// at the equator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Curvature {
    /// The meridional radius, north-south.
    pub meridian: f64,
    /// The prime vertical radius, east-west, before the `cos(lat)` factor.
    pub prime_vertical: f64,
}

impl Curvature {
    /// At one geodetic latitude.
    pub fn at(latitude: Angle) -> Self {
        let sin_lat = (latitude.as_radians()).sin();
        // 1 - e²sin²φ, which is in the two radii.
        let w = 1.0 - ECCENTRICITY_SQUARED * sin_lat * sin_lat;
        let root_w = (w).sqrt();

        Self {
            meridian: SEMI_MAJOR_AXIS * (1.0 - ECCENTRICITY_SQUARED) / (w * root_w),
            prime_vertical: SEMI_MAJOR_AXIS / root_w,
        }
    }
}

/// A WGS-84 position from degrees and metres.
pub fn wgs84(latitude_deg: f64, longitude_deg: f64, altitude_m: f64) -> Wgs84 {
    Wgs84::builder()
        .latitude(Angle::from_degrees(latitude_deg))
        .expect("latitude within range")
        .longitude(Angle::from_degrees(longitude_deg))
        .altitude(Length::from_metres(altitude_m))
        .build()
}

/// Move `position` by a local north-east-down displacement in metres, first
/// order with the radii of curvature at the starting latitude. A mechanisation
/// uses it per step; it is correct at metre distances.
///
/// A step that crosses a pole folds the latitude back into range and flips the
/// longitude. NED is degenerate at the pole itself, where the first-order model
/// is poor; the fold keeps the position valid through a crossing.
pub fn move_ned(position: &Wgs84, north: f64, east: f64, down: f64) -> Wgs84 {
    let latitude = position.latitude();
    let curvature = Curvature::at(latitude);
    let h = position.altitude().as_metres();
    let cos_lat = latitude.as_radians().cos();

    let d_lat = north / (curvature.meridian + h);
    let d_lon = east / ((curvature.prime_vertical + h) * cos_lat);

    let (lat, lon) = fold_across_pole(
        latitude.as_radians() + d_lat,
        position.longitude().as_radians() + d_lon,
    );

    Wgs84::builder()
        .latitude(Angle::from_radians(lat))
        .expect("a pole-folded latitude is within range")
        .longitude(Angle::from_radians(lon))
        .altitude(Length::from_metres(h - down))
        .build()
}

/// Fold a latitude that a step pushed past a pole back into [-π/2, π/2],
/// flipping the longitude by π at each crossing. Latitude is a triangle wave of
/// period 2π; reducing to [-π, π] first leaves at most one fold, so a step of
/// any size lands in range.
fn fold_across_pole(latitude: f64, longitude: f64) -> (f64, f64) {
    use core::f64::consts::{FRAC_PI_2, PI, TAU};
    let reduced = latitude - TAU * (latitude / TAU).round();
    if reduced > FRAC_PI_2 {
        (PI - reduced, longitude + PI)
    } else if reduced < -FRAC_PI_2 {
        (-PI - reduced, longitude + PI)
    } else {
        (reduced, longitude)
    }
}

/// Metres per radian of latitude and of longitude at `position`: the Jacobian of
/// [`move_ned`], which converts a covariance between metres and radians. `None`
/// at the poles, where a metre east is an unbounded number of radians.
pub fn metres_per_radian(position: &Wgs84) -> Option<(f64, f64)> {
    let latitude = position.latitude();
    let curvature = Curvature::at(latitude);
    let h = position.altitude().as_metres();
    let cos_lat = latitude.as_radians().cos();

    if cos_lat.abs() < 1e-9 {
        return None;
    }

    Some((
        curvature.meridian + h,
        (curvature.prime_vertical + h) * cos_lat,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_across_the_pole_folds_into_a_valid_position() {
        // A metre south of the north pole, stepping two metres north crosses it.
        let near_pole = wgs84(89.99999, 10.0, 0.0);
        let crossed = move_ned(&near_pole, 2.0, 0.0, 0.0);

        let lat = crossed.latitude().as_degrees();
        assert!((-90.0..=90.0).contains(&lat), "latitude folded to {lat}");
        // Crossing the pole flips the longitude by 180 degrees.
        let lon = crossed.longitude().as_degrees();
        assert!(
            (lon - 190.0).abs() < 1e-3 || (lon + 170.0).abs() < 1e-3,
            "{lon}"
        );
    }

    #[test]
    fn a_diverged_step_of_many_radians_still_lands_in_range() {
        // A diverged filter can ask for a step of many radians in one go. The
        // fold brings it into range.
        let start = wgs84(-24.0, 10.0, 1000.0);
        for north in [-3.0e7, 1.2e8, -5.0e8] {
            let moved = move_ned(&start, north, 0.0, 0.0);
            let lat = moved.latitude().as_degrees();
            assert!((-90.0..=90.0).contains(&lat), "{north} m folded to {lat}°");
        }
    }

    #[test]
    fn the_gravity_gradient_matches_a_finite_difference() {
        for lat_deg in [-80.0, -30.0, 0.0, 45.0, 70.0] {
            for h in [0.0, 5_000.0, 30_000.0] {
                let lat = Angle::from_degrees(lat_deg);
                let (d_phi, d_h) = normal_gravity_gradient(lat, Length::from_metres(h));

                let e = 1e-6;
                let fd_phi = (normal_gravity(
                    Angle::from_radians(lat.as_radians() + e),
                    Length::from_metres(h),
                ) - normal_gravity(
                    Angle::from_radians(lat.as_radians() - e),
                    Length::from_metres(h),
                )) / (2.0 * e);
                let fd_h = (normal_gravity(lat, Length::from_metres(h + 1.0))
                    - normal_gravity(lat, Length::from_metres(h - 1.0)))
                    / 2.0;

                assert!(
                    (d_phi - fd_phi).abs() < 1e-6,
                    "∂γ/∂φ at {lat_deg}°,{h}m: {d_phi} vs {fd_phi}"
                );
                assert!(
                    (d_h - fd_h).abs() < 1e-12,
                    "∂γ/∂h at {lat_deg}°,{h}m: {d_h} vs {fd_h}"
                );
            }
        }
    }

    #[test]
    fn the_meridian_radius_grows_towards_the_poles() {
        let equator = Curvature::at(Angle::from_degrees(0.0));
        let pole = Curvature::at(Angle::from_degrees(90.0));

        assert!(
            equator.meridian < pole.meridian,
            "meridian radius should grow with latitude: {} vs {}",
            equator.meridian,
            pole.meridian
        );

        // Published values, to a metre.
        assert!(
            (equator.meridian - 6_335_439.0).abs() < 2.0,
            "{}",
            equator.meridian
        );
        assert!(
            (pole.meridian - 6_399_594.0).abs() < 2.0,
            "{}",
            pole.meridian
        );
    }

    /// From `a` at the equator to `a/√(1-e²)` at the pole.
    #[test]
    fn the_prime_vertical_radius_matches_published_values() {
        let equator = Curvature::at(Angle::from_degrees(0.0));
        assert!(
            (equator.prime_vertical - SEMI_MAJOR_AXIS).abs() < 1e-6,
            "at the equator the prime vertical radius is the semi-major axis"
        );

        let pole = Curvature::at(Angle::from_degrees(90.0));
        assert!(
            (pole.prime_vertical - 6_399_594.0).abs() < 2.0,
            "{}",
            pole.prime_vertical
        );
    }

    #[test]
    fn a_northward_metre_becomes_the_right_angle() {
        let perth = wgs84(-31.95, 115.86, 0.0);

        let moved = move_ned(&perth, 1_000.0, 0.0, 0.0);
        let d_lat_deg =
            (moved.latitude().as_radians() - perth.latitude().as_radians()).to_degrees();

        // A kilometre north at this latitude is close to 0.009 degrees.
        assert!(
            (d_lat_deg - 0.008_99).abs() < 1e-4,
            "1 km north gave {d_lat_deg} degrees"
        );
        assert_eq!(
            moved.longitude(),
            perth.longitude(),
            "north does not move longitude"
        );
    }

    #[test]
    fn an_eastward_metre_is_compressed_by_latitude() {
        let d = |degrees: f64| {
            let p = wgs84(degrees, 0.0, 0.0);
            move_ned(&p, 0.0, 1_000.0, 0.0).longitude().as_radians() - p.longitude().as_radians()
        };

        // At 60 degrees, cos = 0.5. Thus the same displacement east gives about
        // two times the longitude change.
        let ratio = d(60.0) / d(0.0);
        assert!((ratio - 2.0).abs() < 0.01, "ratio was {ratio}");
    }

    /// Down is positive down, and altitude is positive up.
    #[test]
    fn down_lowers_the_altitude() {
        let start = wgs84(0.0, 0.0, 10.0);

        let lowered = move_ned(&start, 0.0, 0.0, 3.0);
        assert!((lowered.altitude().as_metres() - 7.0).abs() < 1e-9);

        let raised = move_ned(&start, 0.0, 0.0, -3.0);
        assert!((raised.altitude().as_metres() - 13.0).abs() < 1e-9);
    }

    #[test]
    fn an_offset_and_its_inverse_cancel() {
        let start = wgs84(-31.95, 115.86, 24.5);

        let there = move_ned(&start, 12.0, -5.0, 3.0);
        let back = move_ned(&there, -12.0, 5.0, -3.0);

        // Not accurate: the return uses the curvature at the new position.
        let (m_per_rad_n, m_per_rad_e) = metres_per_radian(&start).unwrap();
        let err_n =
            (back.latitude().as_radians() - start.latitude().as_radians()).abs() * m_per_rad_n;
        let err_e =
            (back.longitude().as_radians() - start.longitude().as_radians()).abs() * m_per_rad_e;

        assert!(err_n < 1e-4, "north error {err_n} m");
        assert!(err_e < 1e-4, "east error {err_e} m");
        assert!((back.altitude().as_metres() - start.altitude().as_metres()).abs() < 1e-9);
    }

    /// An incorrect radius, a sphere or a sign error gives a first-order error.
    /// Only the change of curvature between the two points is second-order.
    #[test]
    fn the_round_trip_residual_is_second_order() {
        let start = wgs84(-31.95, 115.86, 0.0);
        let (m_per_rad_n, _) = metres_per_radian(&start).unwrap();

        let residual = |d: f64| {
            let there = move_ned(&start, d, 0.0, 0.0);
            let back = move_ned(&there, -d, 0.0, 0.0);
            (back.latitude().as_radians() - start.latitude().as_radians()).abs() * m_per_rad_n
        };

        // Compare the coefficient of d² at two scales.
        let small = residual(10.0) / 100.0;
        let large = residual(40.0) / 1600.0;

        assert!(small > 0.0, "there should be some residual to characterise");
        assert!(
            (large / small - 1.0).abs() < 0.05,
            "residual is not second order: coefficient went from {small:e} to {large:e}, \
             which suggests a wrong radius or a sign rather than curvature change"
        );
    }

    #[test]
    fn the_scale_factors_are_the_jacobian_of_the_offset() {
        let start = wgs84(45.0, 7.0, 100.0);
        let (m_per_rad_n, m_per_rad_e) = metres_per_radian(&start).unwrap();

        let moved = move_ned(&start, 2.0, 3.0, 0.0);
        let north = (moved.latitude().as_radians() - start.latitude().as_radians()) * m_per_rad_n;
        let east = (moved.longitude().as_radians() - start.longitude().as_radians()) * m_per_rad_e;

        assert!((north - 2.0).abs() < 1e-9, "recovered {north} m north");
        assert!((east - 3.0).abs() < 1e-9, "recovered {east} m east");
    }

    #[test]
    fn the_scale_factors_refuse_at_the_pole() {
        let pole = wgs84(90.0, 0.0, 0.0);
        assert!(metres_per_radian(&pole).is_none());

        let nearly = wgs84(89.999, 0.0, 0.0);
        assert!(metres_per_radian(&nearly).is_some());
    }
}

#[cfg(test)]
mod gravity {
    use super::*;

    /// The equator and pole values are defining WGS-84 constants, and thus the
    /// tolerance is tight. 45 degrees is a calculated check point.
    #[test]
    fn it_matches_the_published_values() {
        let at = |deg: f64| normal_gravity(Angle::from_degrees(deg), Length::from_metres(0.0));

        assert!((at(0.0) - 9.780_325_335_9).abs() < 1e-9, "{}", at(0.0));
        assert!((at(90.0) - 9.832_184_937_8).abs() < 1e-9, "{}", at(90.0));
        assert!((at(45.0) - 9.806_198).abs() < 1e-5, "{}", at(45.0));
    }

    #[test]
    fn the_hemispheres_agree() {
        let north = normal_gravity(Angle::from_degrees(41.3), Length::from_metres(0.0));
        let south = normal_gravity(Angle::from_degrees(-41.3), Length::from_metres(0.0));
        assert!((north - south).abs() < 1e-12);
    }

    /// About 0.3086 mGal per metre, the textbook free-air gradient.
    #[test]
    fn it_falls_off_with_height() {
        let sea = normal_gravity(Angle::from_degrees(45.0), Length::from_metres(0.0));
        let up = normal_gravity(Angle::from_degrees(45.0), Length::from_metres(1_000.0));

        let gradient = (sea - up) / 1_000.0;
        assert!(
            (gradient - 3.086e-6).abs() < 1e-8,
            "free-air gradient is {gradient:e} per metre"
        );
    }

    /// Half a percent between equator and pole.
    #[test]
    fn latitude_matters_more_than_an_accelerometer_bias() {
        let equator = normal_gravity(Angle::from_degrees(0.0), Length::from_metres(0.0));
        let pole = normal_gravity(Angle::from_degrees(90.0), Length::from_metres(0.0));
        assert!(pole - equator > 0.05, "{}", pole - equator);
    }
}
