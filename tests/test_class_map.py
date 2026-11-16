from autoanatomy.engine.class_map import class_map
from autoanatomy.engine.registry import (
    TASK_DISPLAY_OFFSET,
    TASKS,
    get_task_classes,
    requires_license,
    task_modality,
)

EXPECTED_DENTAL_SEGMENTATOR = {
    1: "upper_skull",
    2: "mandible",
    3: "upper_teeth",
    4: "lower_teeth",
    5: "mandibular_canal",
}

EXPECTED_HEAD_MUSCLES = {
    1: "masseter_right",
    2: "masseter_left",
    3: "temporalis_right",
    4: "temporalis_left",
    5: "lateral_pterygoid_right",
    6: "lateral_pterygoid_left",
    7: "medial_pterygoid_right",
    8: "medial_pterygoid_left",
    9: "tongue",
    10: "digastric_right",
    11: "digastric_left",
}

EXPECTED_INDIVIDUAL_TEETH = {
    1: "tooth_11", 2: "tooth_12", 3: "tooth_13", 4: "tooth_14",
    5: "tooth_15", 6: "tooth_16", 7: "tooth_17", 8: "tooth_18",
    9: "tooth_21", 10: "tooth_22", 11: "tooth_23", 12: "tooth_24",
    13: "tooth_25", 14: "tooth_26", 15: "tooth_27", 16: "tooth_28",
    17: "tooth_31", 18: "tooth_32", 19: "tooth_33", 20: "tooth_34",
    21: "tooth_35", 22: "tooth_36", 23: "tooth_37", 24: "tooth_38",
    25: "tooth_41", 26: "tooth_42", 27: "tooth_43", 28: "tooth_44",
    29: "tooth_45", 30: "tooth_46", 31: "tooth_47", 32: "tooth_48",
}

def test_dental_segmentator_matches_upstream():
    assert class_map["dental_segmentator"] == EXPECTED_DENTAL_SEGMENTATOR


def test_head_muscles_matches_upstream():
    assert class_map["head_muscles"] == EXPECTED_HEAD_MUSCLES


def test_individual_teeth_matches_upstream():
    assert class_map["individual_teeth"] == EXPECTED_INDIVIDUAL_TEETH


def test_selectable_tasks():
    assert TASKS == ["dental_segmentator", "individual_teeth", "head_muscles"]


def test_head_muscles_is_the_only_muscle_task():
    # Auto3DSeg and headneck_muscles were removed in 0.5.0: head_muscles
    # (TotalSegmentator task 777) is the single muscle task.
    assert "auto3dseg_muscles" not in class_map
    assert "headneck_muscles" not in class_map
    assert [t for t in TASKS if "muscle" in t] == ["head_muscles"]


def test_muscle_default_structures_are_masseter_temporalis_medial_pterygoid():
    from autoanatomy.engine.registry import MUSCLE_DEFAULT_STRUCTURES, default_structures
    assert MUSCLE_DEFAULT_STRUCTURES == [
        "masseter_right", "masseter_left", "temporalis_right", "temporalis_left",
        "medial_pterygoid_right", "medial_pterygoid_left",
    ]
    assert set(MUSCLE_DEFAULT_STRUCTURES) <= set(class_map["head_muscles"].values())
    assert default_structures("head_muscles") == MUSCLE_DEFAULT_STRUCTURES
    assert default_structures("dental_segmentator") is None


def test_no_task_requires_a_license():
    for task in TASKS:
        assert requires_license(task) is False


def test_all_tasks_are_ct():
    for task in TASKS:
        assert task_modality(task) == "CT"


def test_get_task_classes_returns_expected_counts():
    assert len(get_task_classes("dental_segmentator")) == 5
    assert len(get_task_classes("head_muscles")) == 11
    assert len(get_task_classes("individual_teeth")) == 32


def test_total_class_map_kept_for_crop_infrastructure():
    # engine/api.py's generic crop-generation step reads class_map["total"]
    # for any task whose branch sets crop != None -- this must stay intact
    # even though no selectable task currently uses it.
    assert class_map["total"][91] == "skull"


def test_task_display_offset_covers_every_task_with_no_overlap():
    assert set(TASK_DISPLAY_OFFSET) == set(TASKS)

    # Every task's offset + native label ID range must be disjoint from every
    # other task's, or combining multiple tasks in the results table/overlay
    # (tui/screens/results.py) would collide two unrelated structures onto the
    # same display ID and color (see tui/widgets/slice_viewer.py LABEL_COLORS).
    used_display_ids = set()
    for task in TASKS:
        offset = TASK_DISPLAY_OFFSET[task]
        for label_id in class_map[task]:
            display_id = offset + label_id
            assert display_id not in used_display_ids, (
                f"{task}'s label {label_id} collides with another task at display id {display_id}"
            )
            used_display_ids.add(display_id)


def test_structure_names_unique_across_tasks():
    # tui/screens/run_progress.py merges per-structure result dicts across
    # every selected task keyed by structure *name* -- this only works safely
    # if no two tasks share a name.
    seen = set()
    for task in TASKS:
        for name in class_map[task].values():
            assert name not in seen, f"{name!r} appears in more than one task's class map"
            seen.add(name)
