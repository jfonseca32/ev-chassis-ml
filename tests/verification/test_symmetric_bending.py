"""Check exact one-rail bending against the course PyNite fixture."""

import numpy as np
from pandas import DataFrame

from notebooks._support.ladder_responses import direct_responses, symmetric_bending
from tests._materials import TEST_STEEL


def test_symmetric_bending_matches_pynite_across_rail_geometries() -> None:
    """Verify deflection and axial-plus-bending stress for two legal designs."""
    common = {
        "overall_width_m": 1.52,
        "rail_width_m": 0.086,
        "rail_height_m": 0.129,
        "rail_thickness_m": 0.0076,
        "crossmember_width_m": 0.055,
        "crossmember_height_m": 0.082,
        "crossmember_thickness_m": 0.005,
    }
    designs = [
        {**common, "wheelbase_m": 1.9},
        {**common, "wheelbase_m": 2.9, "rail_height_m": 0.175},
    ]
    frame = DataFrame(designs).assign(youngs_modulus_pa=TEST_STEEL.youngs_modulus_pa)
    reference = np.stack([direct_responses(d, TEST_STEEL)[:2] for d in designs])
    np.testing.assert_allclose(symmetric_bending(frame), reference, rtol=1e-9)
