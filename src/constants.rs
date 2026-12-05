//! Physical constants that more than one category needs.
//!
//! A constant that only one category uses stays with it. These are the ones
//! that two or more reach for.

/// Metres each second, exactly. The definition of the metre fixes it.
///
/// A clock state is a time, and a range is a length. This is the constant that
/// converts between them.
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;

/// Radians each second: the sidereal rotation rate of the Earth, from WGS84.
///
/// The mechanization turns the navigation frame with it, and the simulated
/// constellation turns the orbital planes with it. They must agree, or a
/// simulated pseudorange will not close in the filter.
pub const EARTH_RATE: f64 = 7.292_115_146_7e-5;

/// Standard gravity, m/s². Defined exactly by the CGPM.
///
/// The standard atmosphere rests on it, and so does a levelling that does not
/// yet know its own latitude. Neither is measuring the Earth at a place; both
/// want the agreed number.
pub const STANDARD_GRAVITY: f64 = 9.806_65;
