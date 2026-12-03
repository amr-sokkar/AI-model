"""Shared label taxonomy aligning mm-ADL real recordings and simulation scenarios."""

from __future__ import annotations

SHARED_LABELS: tuple[str, ...] = (
    "standing_walking",
    "sitting",
    "lying_down",
    "falls",
)

SHARED_LABEL_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(SHARED_LABELS)}
ID_TO_SHARED_LABEL: dict[int, str] = {idx: name for idx, name in enumerate(SHARED_LABELS)}

# All 10 documented labels from mm-ADL metadata/label_taxonomy.csv, plus 4 rare/typo
# variants observed directly in recordings/**/frame_labels.csv:
#   - 'Transition-Sit-to-Laybed' (1 occurrence, casing typo of Transition-Sit-to-LayBed)
#   - 'LayFloor' (1 occurrence, alias of LayFloor-Stationary)
#   - 'Kneeling-Stationary' (6 occurrences) & 'Transition-Kneeling-to-Stand' (6 occurrences)
MM_ADL_TO_SHARED: dict[str, str | None] = {
    "Walking": "standing_walking",
    "Falling": "falls",
    "Sit-Stationary": "sitting",
    "Transition-Stand-to-Sit": "sitting",
    "Transition-Sit-to-Stand": "sitting",
    "LayBed-Stationary": "lying_down",
    "Transition-Sit-to-LayBed": "lying_down",
    "Transition-Sit-to-Laybed": "lying_down",
    "Transition-LayBed-to-Sit": "lying_down",
    # Present in mm-ADL only or rare undocumented segments excluded from 4-class splits:
    "LayFloor-Stationary": None,
    "LayFloor": None,
    "Transition-LayFloor-to-Stand": None,
    "Kneeling-Stationary": None,
    "Transition-Kneeling-to-Stand": None,
}

MM_ADL_ONLY_LABELS: tuple[str, ...] = (
    "LayFloor-Stationary",
    "LayFloor",
    "Transition-LayFloor-to-Stand",
    "Kneeling-Stationary",
    "Transition-Kneeling-to-Stand",
)

# All 11 scenario names from the read-only simulation (src/radarsim/motion/scenarios_extended.py).
SIM_TO_SHARED: dict[str, str | None] = {
    "standing": "standing_walking",
    "walking": "standing_walking",
    "sitting_slow": "sitting",
    "sitting_fast": "sitting",
    "lying_down": "lying_down",
    "falls": "falls",
    # Present in simulation only (hard negatives / multi-person / empty room):
    "empty_room": None,
    "bending": None,
    "kneeling": None,
    "two_people": None,
    "small_moving_object": None,
}

SIM_ONLY_LABELS: tuple[str, ...] = (
    "empty_room",
    "bending",
    "kneeling",
    "two_people",
    "small_moving_object",
)


def map_mm_adl_label(raw_label: str) -> int | None:
    """Map an mm-ADL raw label string to shared class ID, or None if mm-ADL-only."""
    if raw_label not in MM_ADL_TO_SHARED:
        raise KeyError(f"Unknown mm-ADL label: {raw_label!r}")
    shared = MM_ADL_TO_SHARED[raw_label]
    return None if shared is None else SHARED_LABEL_TO_ID[shared]


def map_sim_scenario(scenario: str) -> int | None:
    """Map a simulation scenario name to shared class ID, or None if sim-only."""
    if scenario not in SIM_TO_SHARED:
        raise KeyError(f"Unknown simulation scenario: {scenario!r}")
    shared = SIM_TO_SHARED[scenario]
    return None if shared is None else SHARED_LABEL_TO_ID[shared]


def shared_id_to_binary_fall(shared_id: int) -> int:
    """Map shared 4-class ID to binary fall target (1 = falls, 0 = non-fall ADL)."""
    if shared_id not in ID_TO_SHARED_LABEL:
        raise ValueError(f"Invalid shared class ID: {shared_id}")
    return 1 if ID_TO_SHARED_LABEL[shared_id] == "falls" else 0
