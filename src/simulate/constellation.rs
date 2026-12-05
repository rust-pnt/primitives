//! Simulated GPS constellation and pseudoranges.
//!
//! A fixed, idealized Walker 24/6/2: six planes at 55° inclination, four
//! satellites each, circular orbits at 26 560 km.
//!
//! A pseudorange is the geometric range between two points in one ECEF frame at
//! the measurement epoch, plus the two clocks. Signal travel time and the Sagnac
//! correction are omitted together; `sv_pos` is the position at the range epoch,
//! so adding a Sagnac term would be wrong. No ionosphere, troposphere,
//! relativity, or multipath. Satellite clocks are fixed and shared across
//! receivers; only the pseudorange noise is seeded.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use alloc::vec::Vec;

use crate::constants::EARTH_RATE;
use crate::rng::Rng;
use crate::simulate::errors::SensorErrors;

use crate::frame::Wgs84;
use crate::geodesy::wgs84::{Curvature, ECCENTRICITY_SQUARED};
use crate::quantity::{AngleExt, Length, LengthExt, Velocity, VelocityExt};
use uom::si::f64::Time;
use uom::si::time::second;

use core::f64::consts::TAU;

/// The speed of light in vacuum, m/s, as IS-GPS-200 uses it.
pub use crate::constants::SPEED_OF_LIGHT;

/// Orbit radius (metres): GPS's nominal semi-major axis.
pub const ORBIT_RADIUS: f64 = 26_560_000.0;

/// Earth's gravitational constant, m³/s², from [`crate::gnss`].
///
/// The same number the receiver algorithm propagates with, deliberately: an
/// orbit generated against one `GM` and propagated against another does not
/// close, and the residual would look like a fault in whatever consumed it.
pub use crate::gnss::GM;

/// L1's centre frequency, hertz. IS-GPS-200: 1575.42 MHz.
pub const L1_FREQUENCY: f64 = 1_575.42e6;

/// Twenty-four, GPS's baseline.
pub const SLOTS: u16 = 24;

/// Orbital planes, and the Walker phasing factor: the 6 and the 2 of 24/6/2.
const PLANES: u16 = 6;
const PHASING: u16 = 2;

/// Orbit inclination, radians. GPS's nominal 55°.
const INCLINATION: f64 = 55.0 * (core::f64::consts::PI / 180.0);

/// The spread of satellite clock offsets, seconds. Fifty microseconds is
/// fifteen kilometres of range, in the millisecond IS-GPS-200 asks for.
const CLOCK_BIAS_SIGMA: f64 = 5.0e-5;

/// The spread of satellite clock drifts, in s/s: about a broadcast `af1`,
/// three millimetres a second of range.
const CLOCK_DRIFT_SIGMA: f64 = 1.0e-11;

/// Fixed across receivers.
const CLOCK_SEED: u64 = 0x0C10_C845;

/// Where a geodetic position is, in Earth-centred Earth-fixed metres, with `N`
/// the prime-vertical radius of curvature from [`Curvature`].
pub fn ecef(position: Wgs84) -> [f64; 3] {
    let (lat, lon) = (
        position.latitude().as_radians(),
        position.longitude().as_radians(),
    );
    let h = position.altitude().as_metres();
    let n = Curvature::at(position.latitude()).prime_vertical;

    [
        (n + h) * lat.cos() * lon.cos(),
        (n + h) * lat.cos() * lon.sin(),
        (n * (1.0 - ECCENTRICITY_SQUARED) + h) * lat.sin(),
    ]
}

/// The local vertical at a geodetic position, as an ECEF unit vector.
fn up(position: Wgs84) -> [f64; 3] {
    let (lat, lon) = (
        position.latitude().as_radians(),
        position.longitude().as_radians(),
    );
    [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
}

/// One satellite: a circular orbit and a clock with a small error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Satellite {
    /// What a receiver identifies it by.
    pub prn: i16,
    /// Right ascension of the ascending node at the epoch, radians.
    pub ascending_node: f64,
    /// Angle from the ascending node, in the orbital plane, at the epoch.
    pub argument_at_epoch: f64,
    /// Radians from the equator to the orbital plane.
    pub inclination: f64,
    /// Metres from the centre of the Earth.
    pub radius: f64,
    /// Radians a second around the orbit.
    pub mean_motion: f64,
    /// Clock offset from system time at the epoch, seconds.
    pub clock_bias: f64,
    /// How fast that offset changes, in s/s.
    pub clock_drift: f64,
}

impl Satellite {
    /// Where it is at a time, in ECEF metres. The frame rotation enters as a
    /// node longitude, and not as a matrix after it, as in IS-GPS-200's
    /// corrected longitude of the ascending node.
    pub fn position_at(&self, t: f64) -> [f64; 3] {
        let u = self.argument_at_epoch + self.mean_motion * t;
        let node = self.ascending_node - EARTH_RATE * t;
        let (sin_u, cos_u) = (u.sin(), u.cos());
        let (sin_n, cos_n) = (node.sin(), node.cos());
        let (sin_i, cos_i) = (self.inclination.sin(), self.inclination.cos());

        [
            self.radius * (cos_u * cos_n - sin_u * cos_i * sin_n),
            self.radius * (cos_u * sin_n + sin_u * cos_i * cos_n),
            self.radius * sin_u * sin_i,
        ]
    }

    /// How fast it moves at a time, in ECEF m/s. Not its
    /// inertial velocity: `ω × r` at this radius is 1.9 km/s against an orbital
    /// speed of 3.9.
    pub fn velocity_at(&self, t: f64) -> [f64; 3] {
        let u = self.argument_at_epoch + self.mean_motion * t;
        let node = self.ascending_node - EARTH_RATE * t;
        let (sin_u, cos_u) = (u.sin(), u.cos());
        let (sin_n, cos_n) = (node.sin(), node.cos());
        let (sin_i, cos_i) = (self.inclination.sin(), self.inclination.cos());
        let n = self.mean_motion;

        // d/dt of `position_at`, with du/dt = n and d(node)/dt = −EARTH_RATE.
        [
            self.radius
                * (-n * sin_u * cos_n + EARTH_RATE * cos_u * sin_n - n * cos_u * cos_i * sin_n
                    + EARTH_RATE * sin_u * cos_i * cos_n),
            self.radius
                * (-n * sin_u * sin_n - EARTH_RATE * cos_u * cos_n
                    + n * cos_u * cos_i * cos_n
                    + EARTH_RATE * sin_u * cos_i * sin_n),
            self.radius * n * cos_u * sin_i,
        ]
    }

    /// How far its clock is from system time at a time, in seconds.
    pub fn clock_bias_at(&self, t: f64) -> f64 {
        self.clock_bias + self.clock_drift * t
    }
}

/// The receiver's own clock, in metres of range and not in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReceiverClock {
    /// Offset from system time at the epoch.
    pub bias_m: Length,
    /// How fast that offset grows.
    pub drift_mps: Velocity,
}

impl Default for ReceiverClock {
    /// A receiver that has not steered its clock, on a good oscillator:
    /// thirty kilometres is a hundred microseconds, and thirty metres a second
    /// a tenth of a part in a million.
    fn default() -> Self {
        Self {
            bias_m: Length::from_metres(30_000.0),
            drift_mps: Velocity::from_metres_per_second(30.0),
        }
    }
}

impl ReceiverClock {
    /// The bias at a time.
    pub fn bias_at(&self, t: f64) -> Length {
        self.bias_m + self.drift_mps * Time::new::<second>(t)
    }
}

/// What a receiver saw of one satellite, in one epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observation {
    /// The satellite PRN.
    pub prn: i16,
    /// ECEF metres, at the epoch of the measurement.
    pub position: [f64; 3],
    /// ECEF m/s, at the epoch of the measurement.
    pub velocity: [f64; 3],
    /// The satellite's clock offset at the epoch, seconds.
    pub clock_bias: f64,
    /// In s/s.
    pub clock_drift: f64,
    /// Radians above the local horizon, the value the mask applies to.
    pub elevation: f64,
    /// The straight-line distance, metres. Not a measurement.
    pub geometric_range: f64,
    /// What the receiver reports, metres.
    pub pseudorange: f64,
}

/// The satellites, and what a receiver makes of them.
#[derive(Debug, Clone, PartialEq)]
pub struct Constellation {
    satellites: Vec<Satellite>,
}

impl Constellation {
    /// GPS's baseline constellation: Walker 24/6/2, inclined 55°. Slot `k` of
    /// plane `j` is PRN `4j + k + 1`, and the phasing factor spaces adjacent
    /// planes by `f · 360/t`, 30° here.
    pub fn gps() -> Self {
        let per_plane = SLOTS / PLANES;
        let mean_motion = (GM / (ORBIT_RADIUS * ORBIT_RADIUS * ORBIT_RADIUS)).sqrt();
        // Seeded in PRN order: each PRN gets the same clock whatever the count.
        let mut rng = Rng::new(CLOCK_SEED);

        let mut satellites = Vec::with_capacity(usize::from(SLOTS));
        for plane in 0..PLANES {
            for slot in 0..per_plane {
                satellites.push(Satellite {
                    prn: (plane * per_plane + slot + 1) as i16,
                    ascending_node: f64::from(plane) * TAU / f64::from(PLANES),
                    argument_at_epoch: f64::from(slot) * TAU / f64::from(per_plane)
                        + f64::from(PHASING) * f64::from(plane) * TAU / f64::from(SLOTS),
                    inclination: INCLINATION,
                    radius: ORBIT_RADIUS,
                    mean_motion,
                    clock_bias: rng.normal() * CLOCK_BIAS_SIGMA,
                    clock_drift: rng.normal() * CLOCK_DRIFT_SIGMA,
                });
            }
        }

        Self { satellites }
    }

    /// Keep only the named PRNs. This function drops a name with no slot.
    pub fn tracking(mut self, prns: &[i16]) -> Self {
        self.satellites.retain(|s| prns.contains(&s.prn));
        self
    }

    /// The satellites in the constellation.
    pub fn satellites(&self) -> &[Satellite] {
        &self.satellites
    }

    /// What a receiver at `from` measures at time `t`, as
    /// `ρ = r + c(δt_rx − δt_sv)` plus the receiver's noise. A satellite below
    /// `mask` is missing from the result, and not flagged.
    pub fn observe(
        &self,
        t: f64,
        from: Wgs84,
        clock: ReceiverClock,
        mask: f64,
        errors: &mut SensorErrors,
    ) -> Vec<Observation> {
        let receiver = ecef(from);
        let vertical = up(from);
        let bias = clock.bias_at(t).as_metres();

        let mut observed = Vec::new();
        for satellite in &self.satellites {
            let position = satellite.position_at(t);
            let line_of_sight = [
                position[0] - receiver[0],
                position[1] - receiver[1],
                position[2] - receiver[2],
            ];
            let range = (line_of_sight[0] * line_of_sight[0]
                + line_of_sight[1] * line_of_sight[1]
                + line_of_sight[2] * line_of_sight[2])
                .sqrt();

            let elevation = ((line_of_sight[0] * vertical[0]
                + line_of_sight[1] * vertical[1]
                + line_of_sight[2] * vertical[2])
                / range)
                .asin();
            if elevation < mask {
                continue;
            }

            let clock_bias = satellite.clock_bias_at(t);
            observed.push(Observation {
                prn: satellite.prn,
                position,
                velocity: satellite.velocity_at(t),
                clock_bias,
                clock_drift: satellite.clock_drift,
                elevation,
                geometric_range: range,
                pseudorange: range + bias - SPEED_OF_LIGHT * clock_bias
                    + errors.pseudorange_error(),
            });
        }
        observed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulate::errors::ErrorModel;
    use alloc::vec::Vec;

    use crate::geodesy::wgs84::{SEMI_MAJOR_AXIS, wgs84};
    use crate::quantity::Length;

    fn perfect() -> SensorErrors {
        SensorErrors::new(ErrorModel::PERFECT)
    }

    fn somewhere(latitude: f64, longitude: f64) -> Wgs84 {
        wgs84(latitude, longitude, 0.0)
    }

    /// The usual mask.
    const MASK: f64 = 10.0 * (core::f64::consts::PI / 180.0);

    /// Pins the radius and `GM` against each other.
    #[test]
    fn the_orbit_period_is_half_a_sidereal_day() {
        let period = TAU / Constellation::gps().satellites()[0].mean_motion;

        // A sidereal day is 86 164.09 s.
        let half_sidereal = 86_164.090_5 / 2.0;
        assert!(
            (period - half_sidereal).abs() < 60.0,
            "should orbit in {half_sidereal:.0} s, takes {period:.0} s"
        );
    }

    /// Checks the values the standard defines.
    #[test]
    fn the_ecef_conversion_matches_the_ellipsoid() {
        let equator = ecef(somewhere(0.0, 0.0));
        assert!((equator[0] - SEMI_MAJOR_AXIS).abs() < 1e-6, "{equator:?}");
        assert!(
            equator[1].abs() < 1e-6 && equator[2].abs() < 1e-6,
            "{equator:?}"
        );

        // A quarter turn east puts the same point on the +Y axis.
        let east = ecef(somewhere(0.0, 90.0));
        assert!((east[1] - SEMI_MAJOR_AXIS).abs() < 1e-6, "{east:?}");
        assert!(east[0].abs() < 1e-6, "{east:?}");

        // The pole is the semi-minor axis, a(1 − f), up the Z axis.
        let semi_minor = SEMI_MAJOR_AXIS * (1.0 - crate::geodesy::wgs84::FLATTENING);
        let pole = ecef(somewhere(90.0, 0.0));
        assert!((pole[2] - semi_minor).abs() < 1e-6, "{pole:?}");
        assert!(pole[0].abs() < 1e-6 && pole[1].abs() < 1e-6, "{pole:?}");
    }

    #[test]
    fn a_satellites_velocity_is_the_derivative_of_its_position() {
        let sky = Constellation::gps();
        let h = 1e-3;

        for satellite in sky.satellites().iter().take(4) {
            for &t in &[0.0, 137.0, 4_000.0] {
                let before = satellite.position_at(t - h);
                let after = satellite.position_at(t + h);
                let claimed = satellite.velocity_at(t);

                for axis in 0..3 {
                    let differentiated = (after[axis] - before[axis]) / (2.0 * h);
                    assert!(
                        (differentiated - claimed[axis]).abs() < 1e-3,
                        "prn {} t={t} axis {axis}: {differentiated} vs {}",
                        satellite.prn,
                        claimed[axis]
                    );
                }
            }
        }
    }

    /// `v_inertial = v_ecef + ω × r` has magnitude `√(GM/r)` by vis-viva with
    /// `r = a`, which pins the mean motion and the sign of the rotation term.
    #[test]
    fn the_reported_velocity_is_the_frames_and_not_inertial_space() {
        let sky = Constellation::gps();
        let orbital = (GM / ORBIT_RADIUS).sqrt();
        assert!((orbital - 3_874.0).abs() < 5.0, "{orbital}");

        for satellite in sky.satellites() {
            for &t in &[0.0, 900.0, 7_200.0] {
                let r = satellite.position_at(t);
                let v = satellite.velocity_at(t);
                // ω is [0, 0, EARTH_RATE], so ω × r is [−Ωy, Ωx, 0].
                let inertial = [v[0] - EARTH_RATE * r[1], v[1] + EARTH_RATE * r[0], v[2]];
                let speed = (inertial[0] * inertial[0]
                    + inertial[1] * inertial[1]
                    + inertial[2] * inertial[2])
                    .sqrt();
                assert!(
                    (speed - orbital).abs() < 1e-6,
                    "prn {} t={t}: inertial speed {speed} should be {orbital}",
                    satellite.prn
                );

                // ECEF speed is smaller: a prograde orbit moves with the Earth's spin.
                let reported = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                assert!(
                    orbital - reported > 500.0,
                    "prn {} t={t}: {reported} is too close to the inertial {orbital}",
                    satellite.prn
                );
            }
        }
    }

    /// The requirement that the Walker pattern satisfies.
    #[test]
    fn four_satellites_are_visible_from_anywhere() {
        let sky = Constellation::gps();
        let mut errors = perfect();

        for latitude in [-80.0, -41.3, -10.0, 0.0, 25.0, 55.0, 78.0] {
            for longitude in [-175.0, -60.0, 0.0, 74.0, 174.8] {
                // Half an orbit, finely sampled.
                for step in 0..12 {
                    let t = f64::from(step) * 1_800.0;
                    let visible = sky.observe(
                        t,
                        somewhere(latitude, longitude),
                        ReceiverClock::default(),
                        MASK,
                        &mut errors,
                    );
                    assert!(
                        visible.len() >= 4,
                        "only {} satellites at {latitude}°, {longitude}°, t={t}",
                        visible.len()
                    );
                }
            }
        }
    }

    /// PDOP below 6, the GPS Standard Positioning Service Performance
    /// Standard's availability criterion.
    #[test]
    fn the_geometry_is_good_enough_to_solve_from() {
        let sky = Constellation::gps();
        let mut errors = perfect();

        for latitude in [-80.0, -41.3, 0.0, 55.0] {
            for step in 0..8 {
                let t = f64::from(step) * 2_700.0;
                let at = somewhere(latitude, 174.8);
                let visible = sky.observe(t, at, ReceiverClock::default(), MASK, &mut errors);
                let pdop = pdop(&visible, at).expect("four satellites make a solvable geometry");
                assert!(pdop < 6.0, "PDOP is {pdop:.1} at {latitude}°, t={t}");
            }
        }
    }

    /// A pseudorange is the range plus the two clocks and nothing else.
    #[test]
    fn a_pseudorange_is_the_range_plus_the_clocks() {
        let sky = Constellation::gps();
        let clock = ReceiverClock {
            bias_m: Length::from_metres(12_345.0),
            drift_mps: Velocity::from_metres_per_second(7.0),
        };
        let t = 33.0;

        let visible = sky.observe(t, somewhere(-41.3, 174.8), clock, MASK, &mut perfect());
        assert!(!visible.is_empty());

        for observation in &visible {
            let expected = observation.geometric_range + clock.bias_at(t).as_metres()
                - SPEED_OF_LIGHT * observation.clock_bias;
            assert!(
                (observation.pseudorange - expected).abs() < 1e-6,
                "prn {}: {} should be {expected}",
                observation.prn,
                observation.pseudorange
            );
        }
    }

    #[test]
    fn the_receiver_clock_drifts() {
        let clock = ReceiverClock {
            bias_m: Length::from_metres(100.0),
            drift_mps: Velocity::from_metres_per_second(30.0),
        };
        assert!((clock.bias_at(0.0).as_metres() - 100.0).abs() < 1e-12);
        // Ten seconds at 30 m/s is 300 m.
        assert!((clock.bias_at(10.0).as_metres() - 400.0).abs() < 1e-9);
        assert!(((clock.bias_at(60.0) - clock.bias_at(0.0)).as_metres() - 1_800.0).abs() < 1e-9);
    }

    /// Distinct per-satellite clock biases.
    #[test]
    fn the_satellites_clocks_are_not_all_the_same() {
        let sky = Constellation::gps();
        let biases: Vec<f64> = sky.satellites().iter().map(|s| s.clock_bias).collect();

        // A microsecond is 300 m.
        assert!(
            biases.iter().filter(|b| b.abs() > 1e-6).count() >= 20,
            "{biases:?}"
        );
        assert!(biases.iter().any(|b| *b > 0.0) && biases.iter().any(|b| *b < 0.0));
        assert!(sky.satellites().iter().any(|s| s.clock_drift != 0.0));
    }

    /// And each receiver sees the same ones: the clocks belong to the sky.
    #[test]
    fn every_receiver_sees_the_same_constellation() {
        assert_eq!(Constellation::gps(), Constellation::gps());
    }

    /// Not reported at all, with no flag and no widened variance.
    #[test]
    fn a_satellite_below_the_mask_is_not_observed() {
        let sky = Constellation::gps();
        let at = somewhere(-41.3, 174.8);
        let mut errors = perfect();

        let horizon = sky.observe(0.0, at, ReceiverClock::default(), 0.0, &mut errors);
        let masked = sky.observe(0.0, at, ReceiverClock::default(), MASK, &mut errors);
        let steep = sky.observe(
            0.0,
            at,
            ReceiverClock::default(),
            45f64.to_radians(),
            &mut errors,
        );

        assert!(masked.len() < horizon.len(), "the mask should remove some");
        assert!(
            steep.len() < masked.len(),
            "a steeper one should remove more"
        );
        assert!(masked.iter().all(|o| o.elevation >= MASK));
        assert!(steep.iter().all(|o| o.elevation >= 45f64.to_radians()));
    }

    #[test]
    fn the_visible_set_changes_over_an_hour() {
        let sky = Constellation::gps();
        let at = somewhere(-41.3, 174.8);
        let mut errors = perfect();

        let mut prns = |t: f64| -> Vec<i16> {
            sky.observe(t, at, ReceiverClock::default(), MASK, &mut errors)
                .iter()
                .map(|o| o.prn)
                .collect()
        };

        let start = prns(0.0);
        let later = prns(3_600.0);
        assert_ne!(start, later, "an hour is a quarter of an orbit");
    }

    /// Noise is the device's, so two devices are different and one device
    /// repeats.
    #[test]
    fn the_pseudorange_noise_comes_from_the_seed() {
        let sky = Constellation::gps();
        let at = somewhere(-41.3, 174.8);

        let run = |seed: u64| -> Vec<f64> {
            let mut errors = SensorErrors::new(ErrorModel {
                seed,
                ..ErrorModel::default()
            });
            sky.observe(0.0, at, ReceiverClock::default(), MASK, &mut errors)
                .iter()
                .map(|o| o.pseudorange)
                .collect()
        };

        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
    }

    /// `√(trace of the position block of (GᵀG)⁻¹)`, or `None` if singular.
    fn pdop(observed: &[Observation], at: Wgs84) -> Option<f64> {
        if observed.len() < 4 {
            return None;
        }
        let receiver = ecef(at);

        // Normal equations, `GᵀG`, from the unit vectors to each satellite
        // with a 1 in the clock column.
        let mut normal = [[0.0f64; 4]; 4];
        for observation in observed {
            let d = [
                observation.position[0] - receiver[0],
                observation.position[1] - receiver[1],
                observation.position[2] - receiver[2],
            ];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let row = [d[0] / r, d[1] / r, d[2] / r, 1.0];
            for i in 0..4 {
                for j in 0..4 {
                    normal[i][j] += row[i] * row[j];
                }
            }
        }

        // Gauss-Jordan with partial pivoting, onto an identity.
        let mut inverse = [[0.0f64; 4]; 4];
        for (i, row) in inverse.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        for column in 0..4 {
            let pivot = (column..4).max_by(|&a, &b| {
                normal[a][column]
                    .abs()
                    .partial_cmp(&normal[b][column].abs())
                    .expect("finite")
            })?;
            if normal[pivot][column].abs() < 1e-12 {
                return None;
            }
            normal.swap(column, pivot);
            inverse.swap(column, pivot);

            let scale = normal[column][column];
            for k in 0..4 {
                normal[column][k] /= scale;
                inverse[column][k] /= scale;
            }
            for row in 0..4 {
                if row == column {
                    continue;
                }
                let factor = normal[row][column];
                for k in 0..4 {
                    normal[row][k] -= factor * normal[column][k];
                    inverse[row][k] -= factor * inverse[column][k];
                }
            }
        }

        Some((inverse[0][0] + inverse[1][1] + inverse[2][2]).sqrt())
    }
}
