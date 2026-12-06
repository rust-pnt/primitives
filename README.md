# pnt-primitives

Navigation and estimation math for PNT.

## Ecosystem Map

```mermaid
%%{init: {'theme':'neutral'}}%%
graph TD
    atheris(atheris) --> pntos(pntos)
    atheris --> codecs(device codecs)
    pntos --> pntaspn(pnt-aspn)
    pntos --> aspn("aspn · aspn-lcm")
    pntaspn --> aspn
    pntaspn --> primitives(pnt-primitives)
    aspnmon(aspnmon) --> aspn

    classDef here stroke:#3b82f6,stroke-width:3px;
    class primitives here;
```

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
