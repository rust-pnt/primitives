# pnt-primitives

Navigation and estimation math for PNT.

| | |
|---|---|
| `estimation` | Filters, smoothers, typed state layout, gating statistics |
| `inertial` | Strapdown mechanisation and Pinson error states |
| `geodesy` | Earth shape and reference frames |
| `gnss` | Satellite positions and clocks |
| `grid` | Gridded lat/long data with interpolation |
| `magnetic` | Spherical-harmonic geomagnetic field |
| `atmosphere` | Standard atmosphere for barometric height |
| `simulate` | Trajectories, constellations, sensor errors |
| `rng` | Deterministic RNG |
| `Angle` | Unit-typed angles, lengths, velocities, attitude |
| `constants` | Shared physical constants |

`no_std` with `--no-default-features --features libm`. `estimation` and
`constants` build with no features; the rest need `std` or `libm`.
