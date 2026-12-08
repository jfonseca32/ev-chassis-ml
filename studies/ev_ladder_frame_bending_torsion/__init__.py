"""Generate the course EV ladder-frame bending and torsion dataset.

Latin hypercube sampling varies wheelbase, frame width, and rectangular
tube dimensions. Each design uses a catalog material and two PyNite fixtures.
"""

from studies.ev_ladder_frame_bending_torsion.reference_ladder import (
    BENDING_REGION_LOADS_N,
    FRONT_AXLE,
    REAR_AXLE,
    reference_ladder_geometry,
)

__all__ = [
    "BENDING_REGION_LOADS_N",
    "FRONT_AXLE",
    "REAR_AXLE",
    "reference_ladder_geometry",
]
