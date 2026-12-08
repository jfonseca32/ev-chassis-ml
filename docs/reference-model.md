# Reference ladder beam geometry

The reference preset is a beam centerline idealization of the ladder frame in
[Nawale et al.](https://doi.org/10.1088/1742-6596/2601/1/012014). It uses the
[CAD script with cross-section inputs](https://github.com/purushottamnawale/cad-customization-of-ev-chassis/blob/main/Chassis%20with%20Cross%20Section%20Input.py)
for the longitudinal proportions, rail elevations, and five transverse
stations.

## Dimensions and coordinate mapping

Global coordinates are right-handed FLU in meters. The rear axle station
is the longitudinal origin. The vehicle centerline is at y = 0 and the
rear rail elevation is z = 0. Left is positive y. The front axle is 2.450 m
forward of the rear axle.

| Quantity | Reference value |
| --- | ---: |
| Outside rail width | 1.520 m |
| Rail centerline spacing | 1.434 m |
| Clear span between inner rail faces | 1.348 m |
| Rail tube outside width × height × wall | 86 × 129 × 7.6 mm |
| Cross-member tube outside width × height × wall | 55 × 82 × 5 mm |
| Rear and front overhangs from the assumed axles | 0.620 and 0.910 m |

The first two widths differ by one rail width. The outside width and clear
span differ by two rail widths. Beam cross-members run centerline to
centerline to share nodes with the rails, so their modeled length is
1.434 m for the reference frame.

The reconstruction interprets the script's longitudinal sketch coordinate as
forward and its profile height as up, converts the centimeter inputs to
meters, and subtracts 0.620 m from the longitudinal coordinate. The starts
of the two straight end portions serve as the axle stations for this model:
the rear at the end of the 0.620 m segment, and the front at the beginning
of the 0.910 m segment. The script's rail fractions sum to 0.9999, so the
front rail transition is put at exactly one wheelbase. The cross-member
station formulas retain the source fractions.

| Point | Global x (m) | Global z (m) |
| --- | ---: | ---: |
| Rear end | −0.620000 | 0.00 |
| Rear axle station | 0.000000 | 0.00 |
| Start of raised center rail | 0.261905 | 0.25 |
| End of raised center rail | 2.049670 | 0.25 |
| Front axle station | 2.450000 | −0.10 |
| Front end | 3.360000 | −0.10 |

The five cross-members are at x = −0.170000, 0.479955, 1.179920, 1.879885,
and 2.629755 m. Each connects the rail centerlines at their interpolated
heights. The solver model uses a symmetric constant-width rail pair,
piecewise straight centerlines instead of CAD fillets, and no solid joint
geometry. It omits additional CAD sweep/extrusion operations outside the
five cross-member group. The assumed end orientation, axle stations, and
centerline mapping have not been confirmed against a native CAD assembly or
a measured chassis. The node IDs `rear_left`, `rear_right`, `front_left`
and `front_right` name the axle locations directly. Loads and supports
can refer to those IDs, for example `frame.node(node_id="front_left")`.
Other nodes are numbered separately on each rail from rear to front,
starting at `left-0` and `right-0`. Inserting a station can change those
numbered IDs. The four axle IDs stay the same.

Rails are directed forward and cross-members from right to left. Beam
local z is the projection of global up onto the member's cross-section
plane, and local y follows by the right-hand rule. The
[solver adapter](pynite.md) maps that basis to PyNite's member orientation.

## Inspect the generated centerlines

The example defines nominal steel properties so it can run before the
material catalog is imported. You can pass any valid `Material` to `build_ladder`.
The reference material has no assigned grade or yield strength. Use a
material with a known yield strength for yield-based safety factors.

```python
from chassis.models.geometry import build_ladder
from chassis.models.materials import Material
from studies.ev_ladder_frame_bending_torsion import reference_ladder_geometry

geometry = reference_ladder_geometry()
material = Material(
    name="Nominal steel",
    youngs_modulus_pa=200e9,
    poissons_ratio=0.30,
    density_kg_m3=7_850.0,
)
frame = build_ladder(geometry=geometry, material=material)
for member in frame.members:
    start = frame.node(member.start_node_id).position_m
    end = frame.node(member.end_node_id).position_m
    print(member.member_id, start, end)
```

The default graph has 22 nodes and 25 members, including five
cross-members. Change geometry in typed Python with the preset's wheelbase
and width arguments, or with a custom `LadderGeometry` for different
sections, rail elevation stations, and transverse member layouts.

A beam member takes the cross-section object, for example `section=tube`
for a `RectangularTube`. Its dimensions describe the cross-section.
The beam's length comes from the distance between its two nodes. Read the
solver inputs from `member.section.properties`. Multiple members can share
the same tube section while having different lengths.
