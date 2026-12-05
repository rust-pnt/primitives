//! The transform from Earth-centred, Earth-fixed to a local north-east-down
//! frame.

use sguaba::math::RigidBodyTransform;

use crate::frame::{Ecef, Ned, Wgs84};

/// The rigid-body transform from [`Ecef`] to the north-east-down frame whose
/// origin is at `position`.
///
/// Apply it to an [`Ecef`] coordinate with `transform.inverse() * coordinate`,
/// and to a [`Ned`] coordinate back to [`Ecef`] with `transform * coordinate`.
pub fn ecef_to_ned(position: &Wgs84) -> RigidBodyTransform<Ecef, Ned> {
    // The `Ned` frame has its origin at `position`, as `ecef_to_ned_at` requires.
    RigidBodyTransform::<Ecef, Ned>::ecef_to_ned_at(position)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantity::{Angle, AngleExt, Length, LengthExt};
    use proptest::prelude::*;
    use sguaba::Coordinate;
    use sguaba::systems::NedComponents;

    fn wgs84(lat: f64, lon: f64, alt: f64) -> Wgs84 {
        Wgs84::builder()
            .latitude(Angle::from_degrees(lat))
            .unwrap()
            .longitude(Angle::from_degrees(lon))
            .altitude(Length::from_metres(alt))
            .build()
    }

    proptest! {
        #[test]
        fn a_ned_point_survives_a_round_trip_through_ecef(
            lat in -89.9f64..89.9,
            lon in -180.0f64..180.0,
            alt in -1_000.0f64..100_000.0,
            north in -1e6f64..1e6,
            east in -1e6f64..1e6,
            down in -1e6f64..1e6,
        ) {
            let base = wgs84(lat, lon, alt);
            let ned = Coordinate::<Ned>::build(NedComponents {
                north: Length::from_metres(north),
                east: Length::from_metres(east),
                down: Length::from_metres(down),
            });
            let expected = ned.to_cartesian();

            let ecef = ecef_to_ned(&base) * ned;
            let back = ecef_to_ned(&base).inverse() * ecef;
            let got = back.to_cartesian();

            for axis in 0..3 {
                prop_assert!(
                    (got[axis].as_metres() - expected[axis].as_metres()).abs() < 1e-6,
                    "axis {axis}: {} vs {}",
                    got[axis].as_metres(),
                    expected[axis].as_metres()
                );
            }
        }
    }

    /// A hundred metres of altitude is a hundred metres along one north-east-down
    /// axis, the down one, with nothing on the other two.
    #[test]
    fn altitude_becomes_a_single_down_axis() {
        let base = wgs84(45.0, 10.0, 0.0);
        let up = Coordinate::<Ecef>::from_wgs84(&wgs84(45.0, 10.0, 100.0));

        let ned = ecef_to_ned(&base).inverse() * up;
        let c = ned.to_cartesian();

        let magnitude =
            (c[0].as_metres().powi(2) + c[1].as_metres().powi(2) + c[2].as_metres().powi(2)).sqrt();
        assert!((magnitude - 100.0).abs() < 1e-3, "magnitude {magnitude}");

        let near_zero = (0..3)
            .filter(|&axis| c[axis].as_metres().abs() < 1e-3)
            .count();
        assert_eq!(near_zero, 2, "a vertical move lies on one axis: {c:?}");
    }
}
