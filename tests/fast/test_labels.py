"""Fast unit tests for shared label mapping between mm-ADL and simulation."""

from __future__ import annotations

import pytest

from mmwave_har.labels import (
    MM_ADL_ONLY_LABELS,
    MM_ADL_TO_SHARED,
    SHARED_LABELS,
    SHARED_LABEL_TO_ID,
    SIM_ONLY_LABELS,
    SIM_TO_SHARED,
    map_mm_adl_label,
    map_sim_scenario,
    shared_id_to_binary_fall,
)


@pytest.mark.fast
def test_shared_label_coverage() -> None:
    assert len(SHARED_LABELS) == 4
    assert set(SHARED_LABEL_TO_ID.keys()) == {"standing_walking", "sitting", "lying_down", "falls"}
    assert len(MM_ADL_TO_SHARED) == 14
    assert len(SIM_TO_SHARED) == 11


@pytest.mark.fast
def test_mm_adl_and_sim_mappings() -> None:
    assert map_mm_adl_label("Falling") == SHARED_LABEL_TO_ID["falls"]
    assert map_sim_scenario("falls") == SHARED_LABEL_TO_ID["falls"]

    assert map_mm_adl_label("Walking") == SHARED_LABEL_TO_ID["standing_walking"]
    assert map_sim_scenario("walking") == SHARED_LABEL_TO_ID["standing_walking"]
    assert map_sim_scenario("standing") == SHARED_LABEL_TO_ID["standing_walking"]

    assert map_mm_adl_label("Sit-Stationary") == SHARED_LABEL_TO_ID["sitting"]
    assert map_sim_scenario("sitting_slow") == SHARED_LABEL_TO_ID["sitting"]
    assert map_sim_scenario("sitting_fast") == SHARED_LABEL_TO_ID["sitting"]

    assert map_mm_adl_label("LayBed-Stationary") == SHARED_LABEL_TO_ID["lying_down"]
    assert map_sim_scenario("lying_down") == SHARED_LABEL_TO_ID["lying_down"]


@pytest.mark.fast
def test_one_side_only_classes_return_none() -> None:
    for lbl in MM_ADL_ONLY_LABELS:
        assert map_mm_adl_label(lbl) is None
    for scen in SIM_ONLY_LABELS:
        assert map_sim_scenario(scen) is None


@pytest.mark.fast
def test_binary_fall_mapping() -> None:
    assert shared_id_to_binary_fall(SHARED_LABEL_TO_ID["falls"]) == 1
    assert shared_id_to_binary_fall(SHARED_LABEL_TO_ID["standing_walking"]) == 0
    assert shared_id_to_binary_fall(SHARED_LABEL_TO_ID["sitting"]) == 0
    assert shared_id_to_binary_fall(SHARED_LABEL_TO_ID["lying_down"]) == 0
