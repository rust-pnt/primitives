//! Pressure into height: the International Standard Atmosphere, troposphere
//! only.
//!
//! The reference pressure is an argument in each function, and not the ISA
//! 1013.25 hPa. Near sea level a hectopascal is about 8.4 m. The lapse rate is
//! constant only from 5 km below the datum to the tropopause at 11 km
//! geopotential. [`height_from_pressure`] gives [`None`] off that range.
//!
//! The constants below are the ISA defining values. The code calculates the
//! exponent from them.

#[cfg(not(feature = "std"))]
use num_traits::Float;

/// The standard-day pressure at mean sea level, in pascals. A default datum.
pub const STANDARD_SEA_LEVEL_PRESSURE: f64 = 101_325.0;

/// The top of the troposphere in geopotential metres. Above this height the ISA
/// lapse rate is not constant.
pub const TROPOPAUSE_HEIGHT: f64 = 11_000.0;

/// The base of the lowest layer of the standard atmosphere, in geopotential
/// metres. A datum in hectopascals where the code must have pascals goes far
/// below this height, and the code declines it.
pub const LOWEST_MODELLED_HEIGHT: f64 = -5_000.0;

/// The ISA sea-level temperature, kelvin.
const SEA_LEVEL_TEMPERATURE: f64 = 288.15;

/// The ISA tropospheric lapse rate, K/m.
const LAPSE_RATE: f64 = 0.006_5;

/// The standard gravity, m/s². The ISA defining value, and not
/// [`crate::geodesy::wgs84::normal_gravity`].
use crate::constants::STANDARD_GRAVITY;

/// The molar mass of dry air, kg/mol.
const MOLAR_MASS_AIR: f64 = 0.028_964_4;

/// The universal gas constant, J/(mol·K): the value from the 1976 US Standard
/// Atmosphere, which reproduces the published tables. The CODATA value puts the
/// tropopause 15 cm away from them.
const GAS_CONSTANT: f64 = 8.314_32;

/// `T₀/L`, about 44 331 m: where the linear temperature profile reaches
/// absolute zero.
const SCALE_HEIGHT: f64 = SEA_LEVEL_TEMPERATURE / LAPSE_RATE;

/// `RL/(g₀M)`, about 0.190 263, calculated so the two directions of the
/// conversion cannot disagree.
const EXPONENT: f64 = GAS_CONSTANT * LAPSE_RATE / (STANDARD_GRAVITY * MOLAR_MASS_AIR);

/// The height above the datum where the pressure is `reference_pressure`, in
/// metres. [`None`] for a pressure or datum that is not greater than zero and
/// finite, and for a height off `LOWEST_MODELLED_HEIGHT ..= TROPOPAUSE_HEIGHT`.
pub fn height_from_pressure(pressure: f64, reference_pressure: f64) -> Option<f64> {
    if pressure <= 0.0 || !pressure.is_finite() {
        return None;
    }
    if reference_pressure <= 0.0 || !reference_pressure.is_finite() {
        return None;
    }

    let height = SCALE_HEIGHT * (1.0 - (pressure / reference_pressure).powf(EXPONENT));
    (LOWEST_MODELLED_HEIGHT..=TROPOPAUSE_HEIGHT)
        .contains(&height)
        .then_some(height)
}

/// `dh/dp` at this pressure, in m/Pa, negative because the atmosphere thins
/// with height. This function turns the `pascal^2` variance from
/// `measurement_barometer.yaml` into the metres squared that an `R` must have.
/// Near sea level this is 0.083 m/Pa.
///
/// [`None`] on the same inputs that [`height_from_pressure`] refuses, less the
/// height bounds: the derivative has a value off the modelled range.
pub fn metres_per_pascal(pressure: f64, reference_pressure: f64) -> Option<f64> {
    if pressure <= 0.0 || !pressure.is_finite() {
        return None;
    }
    if reference_pressure <= 0.0 || !reference_pressure.is_finite() {
        return None;
    }

    // The derivative of `h = S(1 − (p/p₀)^k)` is `−S·k·(p/p₀)^k / p`.
    Some(-SCALE_HEIGHT * EXPONENT * (pressure / reference_pressure).powf(EXPONENT) / pressure)
}

/// The pressure at `height` above the datum, in pascals: the inverse of
/// [`height_from_pressure`]. [`None`] for a datum that is not greater than zero
/// and finite. [`None`] also off the range that [`height_from_pressure`]
/// answers across, so a round trip in each direction is an identity.
pub fn pressure_at_height(height: f64, reference_pressure: f64) -> Option<f64> {
    if reference_pressure <= 0.0 || !reference_pressure.is_finite() {
        return None;
    }
    if !(LOWEST_MODELLED_HEIGHT..=TROPOPAUSE_HEIGHT).contains(&height) {
        return None;
    }

    Some(reference_pressure * (1.0 - height / SCALE_HEIGHT).powf(1.0 / EXPONENT))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const P0: f64 = STANDARD_SEA_LEVEL_PRESSURE;

    #[test]
    fn the_published_isa_pressures() {
        // 1976 US Standard Atmosphere.
        assert!((pressure_at_height(0.0, P0).unwrap() - 101_325.0).abs() < 1.0);
        assert!((pressure_at_height(5_000.0, P0).unwrap() - 54_019.9).abs() < 5.0);
        assert!((pressure_at_height(11_000.0, P0).unwrap() - 22_632.0).abs() < 15.0);
    }

    #[test]
    fn sea_level_pressure_is_the_datum() {
        assert!(height_from_pressure(P0, P0).unwrap().abs() < 1e-6);
    }

    #[test]
    fn out_of_range_inputs_are_declined() {
        assert!(height_from_pressure(-1.0, P0).is_none());
        assert!(height_from_pressure(f64::NAN, P0).is_none());
        assert!(pressure_at_height(20_000.0, P0).is_none());
        assert!(pressure_at_height(0.0, -1.0).is_none());
    }

    proptest! {
        #[test]
        fn height_and_pressure_round_trip(h in LOWEST_MODELLED_HEIGHT..=TROPOPAUSE_HEIGHT) {
            let p = pressure_at_height(h, P0).unwrap();
            let back = height_from_pressure(p, P0).unwrap();
            prop_assert!((back - h).abs() < 1e-6, "{h} -> {p} -> {back}");
        }

        #[test]
        fn the_derivative_matches_a_finite_difference(
            h in (LOWEST_MODELLED_HEIGHT + 100.0)..=(TROPOPAUSE_HEIGHT - 100.0)
        ) {
            let p = pressure_at_height(h, P0).unwrap();
            let step = 1.0;
            let numerical = (height_from_pressure(p + step, P0).unwrap()
                - height_from_pressure(p - step, P0).unwrap())
                / (2.0 * step);
            let analytic = metres_per_pascal(p, P0).unwrap();
            prop_assert!((numerical - analytic).abs() < 1e-4, "at {h} m: {numerical} vs {analytic}");
        }
    }
}
