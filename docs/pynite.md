# PyNite model notes

The project uses the `FEModel3D` class from `Pynite`.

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
3. Define named combinations with `add_load_combo(name=..., factors=...)`.
   For example, the combination `vertical` uses `{"vertical_load": 1.0}`.
   Combinations share a model’s supports. Use separate models for chassis
   load cases that require different supports.
4. Run `model.analyze_linear()`. Read results by **combination name**,
   for example `model.nodes["tip"].DZ["vertical"]` for vertical displacement
   and `model.nodes["root"].RxnFZ["vertical"]` for the vertical support reaction.

The [cantilever benchmark](../tests/verification/test_cantilever.py) checks
both bending directions against analytical deflections and support reactions.

Further reference: [PyNite model API](https://pynite.readthedocs.io/en/stable/FEModel3D.html)
and [member axes and rotation](https://pynite.readthedocs.io/en/stable/member.html).
