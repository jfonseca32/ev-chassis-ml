# Reference bending and torsion simulations

Both studies share the [reference ladder geometry and material](../studies/reference_ladder.py).
Run them from the repository root.

```bash
uv run python -m studies.paper_reproduction
uv run python -m studies.dataset_baseline
```

The paper reproduction runs the published regional bending loads and the
paper's fixed-force torsion case. The dataset baseline reuses bending and
uses the fixed-torque torsion fixture. Both terminal runners enable the
solver's completion log, which reports the cases, model size, and elapsed
time. Bending and torsion each have a `Simulation` because they use different
supports. In a notebook, call `solve_linear(simulation)` with the same study
definitions to keep the full `LinearResult` in memory for inspection,
metrics, and plots.

This notebook example plots the local bending moment of one rail member
and labels the sample with the largest absolute moment.

```python
from matplotlib import pyplot as plt

from chassis.geometry import build_ladder
from chassis.metrics import PeakMoment, PeakVerticalDeflection
from chassis.plots import PlotMemberMoment
from chassis.solvers import solve_linear
from studies import REFERENCE_STEEL, reference_ladder_geometry
from studies.paper_reproduction import bending_simulation

model = build_ladder(geometry=reference_ladder_geometry(), material=REFERENCE_STEEL)
result = solve_linear(bending_simulation(model=model))
case = result.cases["static_bending"]
node_id, displacement_m = PeakVerticalDeflection(result=case).calculate()
print(node_id, displacement_m)
member_id = "left-rail-4"
peak = PeakMoment(result=case, member_id=member_id, component="My").calculate()

fig, ax = plt.subplots()
PlotMemberMoment(result=case, member_id=member_id, component="My", peak=peak).plot(
    ax=ax
)
```

## Loads and supports

The bending case maps the forces in Nawale et al. Section 6.1 to the first,
middle, and last of the five cross-members in rear-to-front order. It splits
each regional load equally between the two rail joints at that cross-member.
The result is 18,884.25 N downward, zero applied roll moment, and a pitch
moment set by the three chosen longitudinal positions. The paper identifies
the load regions but leaves the exact application points and restraint
degrees of freedom unspecified. [Nawale et al., Section 6](https://doi.org/10.1088/1742-6596/2601/1/012014)

| Region | Cross-member | Reference x (m) | Downward force (N) |
| --- | --- | ---: | ---: |
| Rear | `crossmember-0` | −0.170000 | 5,199.30 |
| Center | `crossmember-2` | 1.179920 | 10,349.55 |
| Front | `crossmember-4` | 2.629755 | 3,335.40 |

Bending holds all four axle nodes vertically. Both rear nodes are restrained
in X, and the left rear node is also restrained in Y. These additional
restraints prevent rigid-body motion while leaving nodal rotations free.

The fixed-torque torsion case clamps both rear axle nodes and applies upward
force at `front_left` and equal downward force at `front_right`. In FLU
this gives zero net force and a positive moment about X. The default
5,000 N·m is a project input. Each force is the requested torque divided by
the front axle centerline spacing, so changing the width preserves torque.
The paper comparison instead uses the 11,246 N per side shown in Figure 10.
That is about 16,127 N·m on the default ladder. Both approximations use the
same rear clamp. All cases omit extra member self-weight. [Nawale et al., Figure 10](https://doi.org/10.1088/1742-6596/2601/1/012014)

## Response definitions

- Bending deflection is the largest absolute global Z displacement among
  modeled nodes. The result keeps the node ID and signed displacement.
  An interior peak between nodes can be missed.
- Axle roll is `(u_z,left − u_z,right) / spacing` at each axle. The small-angle
  twist is front roll minus rear roll. Torsional stiffness divides applied
  torque by that twist and rejects angles at or below 1e-12 rad in magnitude.
  Pass the two node pairs and solved case to `TorsionalStiffness`.
  It recovers the pure nodal roll torque from the stored load case.
- Nominal stress combines axial and biaxial bending at the extreme fiber
  with surface torsional shear at the same sampled section. Circular tubes
  use the annular polar moment. Rectangular tubes use thin-wall shear flow
  based on the area enclosed by the wall midline. Nominal von Mises stress
  uses those two contributions and excludes transverse shear, warping,
  local buckling, and weld and joint stress concentrations. The peak
  reports its member ID and distance from that member's start.
- The governing yield check is the smallest material yield strength divided
  by the corresponding nominal equivalent stress. It can occur on a different
  member than the peak stress. If a member develops nonzero recovered stress
  and has no yield strength, the case-wide yield check is unavailable.
  `REFERENCE_STEEL` supplies no yield strength.
- Mass sums density × section area × centerline length over all members.
  Connection overlaps, welds, and unmodeled components are excluded.

## Baseline and comparison with Fusion 360

With the default geometry and nominal steel, the beam model gives a mass
of 272.29 kg, signed peak vertical bending displacement of +1.010 mm
(uplift), bending peak nominal stress of 26.92 MPa, and fixed-torque
torsion peak nominal stress of 52.10 MPa. Relative twist at 5,000 N·m is
0.006362 rad, for a stiffness of about 13,717 N·m/deg. The sampled stress
peaks agreed at 11, 41, and 81 regular samples per member for this model.
The verification tests check support equilibrium and elastic scaling.

Figure 8 shows about 0.19 mm of peak total displacement for the paper's
static case. The beam case gives about 1.21 mm of peak total **nodal**
displacement at the published regional loads. Figure 9 is captioned as
stress, but its legend reads displacement. Figures 11 and 12 show about
10 mm and 80 MPa for torsion. The figures do not identify which Table 7
variant they show. The support footprints and load patches are also
unknown, and the solid-model stress and our beam-section stress measure
different quantities. The comparison below matches the reported per-side
loads, rail dimensions and elastic moduli. Cross-member dimensions,
wheelbase, overall width, density, and Poisson's ratio use the reference
presets. [Nawale et al., Figures 8–12 and Table 7](https://doi.org/10.1088/1742-6596/2601/1/012014)

| Table 7 rail variant | Beam mass (kg) | Reported chassis mass (kg) | Beam peak nodal total displacement (mm) | Beam peak nominal stress (MPa) |
| --- | ---: | ---: | ---: | ---: |
| AISI 4130, 79 × 118 × 7.9 mm, 205 GPa | 261.13 | 344 | 25.96 | 171.55 |
| ASTM A36, 91 × 136 × 9.1 mm, 200 GPa | 322.51 | 470 | 17.39 | 161.78 |

These differences leave the beam model uncalibrated against the paper.
Use its response metrics to compare designs under the documented beam
fixtures. Reproduce the torsion comparison with the separate paper load case.

```python
from dataclasses import replace
from math import hypot

from chassis.geometry import build_ladder
from chassis.metrics import FrameMass, NominalStress
from chassis.sections import RectangularTube
from chassis.solvers import solve_linear
from studies import REFERENCE_STEEL, reference_ladder_geometry
from studies.paper_reproduction import torsion_simulation

variants = (
    ("AISI 4130", 0.079, 0.118, 0.0079, 205e9),
    ("ASTM A36", 0.091, 0.136, 0.0091, 200e9),
)
for name, width_m, height_m, thickness_m, youngs_modulus_pa in variants:
    geometry = replace(
        reference_ladder_geometry(),
        rail_section=RectangularTube(
            width_m=width_m, height_m=height_m, thickness_m=thickness_m
        ),
    )
    material = replace(
        REFERENCE_STEEL, youngs_modulus_pa=youngs_modulus_pa, shear_modulus_pa=None
    )
    model = build_ladder(geometry=geometry, material=material)
    simulation = replace(torsion_simulation(model=model), force_samples_per_member=41)
    solved = solve_linear(simulation)
    case = solved.cases["paper_torsion"]
    max_total_mm = 1e3 * max(
        hypot(*node.displacement_m) for node in case.nodes.values()
    )
    stress_mpa = NominalStress(result=case).calculate().peak.equivalent_pa / 1e6
    print(name, FrameMass(result=solved).calculate(), max_total_mm, stress_mpa)
```


## Dataset generation

The dataset-generation step will repeat the baseline workflow across many
designs and convert the solved results into a training table.
