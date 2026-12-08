# PyNite model notes

The project uses the `FEModel3D` class from `Pynite`. Use the typed
`chassis.solvers.solve_linear` adapter to analyze a `BeamModel`. The adapter
converts member section orientations to PyNite roll angles and returns
results keyed by the original node and member IDs.

```python
from chassis.models.geometry import build_ladder
from chassis.models.materials import Material
from studies.ev_ladder_frame_bending_torsion import reference_ladder_geometry
from chassis.models.loads import FIXED_DOFS, LoadCase, NodalLoad, Support
from chassis.models.simulation import Simulation
from chassis.solvers import solve_linear

material = Material(
    name="Nominal steel",
    youngs_modulus_pa=200e9,
    poissons_ratio=0.30,
    density_kg_m3=7_850.0,
)
frame = build_ladder(geometry=reference_ladder_geometry(), material=material)
simulation = Simulation(
    model=frame,
    supports=(
        Support(node_id="rear_left", restrained=FIXED_DOFS),
        Support(node_id="rear_right", restrained=FIXED_DOFS),
    ),
    cases=(
        LoadCase(
            name="demo",
            loads=(NodalLoad(node_id="front_left", force_n=(0, 0, -1_000)),),
        ),
    ),
)
result = solve_linear(simulation)
case = result.cases["demo"]
print(case.nodes["front_left"].displacement_m)
```

This example uses an illustrative clamped support setup. Define separate
analyses when support conditions differ.
Each case contains the loads to apply together. An analysis can solve
multiple independent cases with the same supports, returning results by
case name.
Look up nodal results with `case.nodes[node_id]` and the tuple of force
samples along a member with `case.members[member_id]`. Each sample's
`distance_from_start_m` is measured along that member's local x axis.
`NodalLoad` targets a node directly. Member point and line loads target
members, with global load components and distances measured along local x from the member start.
Set `LoadCase.gravity_m_s2` to include modeled member weight downward.
If explicit loads already account for that weight, set
`loads_include_member_weight=True` so an analysis cannot count it twice.

Member forces are sampled in local axes at evenly spaced positions and
at active member load boundaries. Increasing `Simulation.force_samples_per_member`
improves result resolution. The values use PyNite's signs and are discrete samples,
so a sampled maximum can undershoot an interior peak.

If a solve fails, `SolverError` (or its subclass `UnstableModelError`)
includes the original error and any diagnostics PyNite printed. The raw
diagnostic text is also available as `error.solver_output`.

## Coordinate frame and units

All project geometry, global loads, supports, and nodal results use the
right-handed **FLU** frame.

| Axis | Positive direction | Negative direction |
| --- | --- | --- |
| X | Forward | Rearward |
| Y | Left | Right |
| Z | Up | Down |

Positive moments and rotations follow the right-hand rule. A downward force
uses `direction="FZ"` with a negative magnitude. A leftward force uses
`direction="FY"` with a positive magnitude. Convert imported geometry and load
components to FLU before passing them to the model.

Use SI magnitudes at the solver boundary: m for coordinates and displacements,
`N` for forces, `N*m` for moments, Pa for moduli, and `kg/m**3` for material density.
Section properties use `m**2` for area and `m**4` for second moments of area and the
torsion constant. Nodal rotations are in radians. The member `rotation`
argument is an API exception and takes degrees. As input loaders are added,
use Pint to convert incoming quantities to the required units. Pass their
numeric magnitudes to PyNite.

## Building the model

| Call | How we use it |
| --- | --- |
| `FEModel3D()` | Create a model that owns the nodes, materials, sections, and members. |
| `add_node(name=..., X=..., Y=..., Z=...)` | Place a named node in global FLU coordinates. |
| `add_material(name=..., E=..., G=..., nu=..., rho=...)` | Define Young’s modulus, shear modulus, Poisson’s ratio, and density. |
| `add_section(name=..., A=..., Iy=..., Iz=..., J=...)` | Define area, the second moments of area about the member’s local axes, and its torsion constant. |
| `add_member(name=..., i_node=..., j_node=..., material_name=..., section_name=...)` | Connect two existing nodes and assign an existing material and section. The distance between the nodes sets the member length. |

A member’s local `x` axis points from its `i_node` to its `j_node`. PyNite
builds the other local axes from the member direction and applies any
`rotation` about local `x`. Supply `Iy` and `Iz` for the resulting local
`y` and `z` axes. Which one is larger depends on the section.

For the unrotated cantilever pointing along global +X, local `y` and `z`
align with global +Y and +Z. Tube width runs along local `y` and height runs
along local `z`. Vertical bending uses `Iy`, and lateral bending uses `Iz`.
Check section orientation when adding cross-members or inclined rails.

## Supports, loads, and results

1. Set supports with `def_support(node_name=..., support_DX=..., ...)`.
   `DX`, `DY`, and `DZ` are global translations. `RX`, `RY`, and `RZ` are
   rotations about the global axes. `True` restrains a degree of freedom.
   The benchmark root restrains all six. Choose chassis constraints to
   represent the mounting conditions of each analysis.
2. Add each nodal force or moment with
   `add_node_load(node_name=..., direction=..., P=..., case=...)`.
   The directions `FX`, `FY`, `FZ`, `MX`, `MY`, and `MZ` are global.
   `P` is PyNite's keyword for the signed component value in N or N·m.
3. Register each case internally with `add_load_combo(name=..., factors=...)`.
   The adapter registers each case with its own name and a factor of 1.0.
4. Run `model.analyze_linear()`. Read results by **case name**,
   for example `model.nodes["tip"].DZ["vertical"]` for vertical displacement
   and `model.nodes["root"].RxnFZ["vertical"]` for the vertical support reaction.

The [cantilever benchmark](../tests/verification/test_cantilever.py) checks
both bending directions against analytical deflections and support reactions.
The [linear adapter benchmarks](../tests/verification/test_linear_beams.py)
also verify axial loading, section roll, circular-tube torsion, simply
supported bending, independent load cases, and the instability error.

Further reference: [PyNite model API](https://pynite.readthedocs.io/en/stable/FEModel3D.html)
and [member axes and rotation](https://pynite.readthedocs.io/en/stable/member.html).
