import argparse
from unittest import mock

import pytest

from autoanatomy.cli.main import cmd_segment


def _args(**overrides):
    ns = argparse.Namespace(
        input="scan.nii.gz",
        output="out",
        task=["dental_segmentator"],
        structures=None,
        ml=False,
        device="cpu",
        quiet=False,
        verbose=False,
        statistics=False,
        remove_small_blobs=False,
        resample_threads=1,
        saving_threads=6,
        resampling_order=3,
        parallel_tasks=False,
        max_parallel_tasks=None,
        low_memory=False,
        mirroring=None,
        muscle_refine=True,
        muscle_meshes=True,
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


@pytest.fixture
def segment_calls():
    calls = []

    def fake_segment(**kwargs):
        calls.append(kwargs)

    with mock.patch("autoanatomy.engine.api.segment", side_effect=fake_segment), \
         mock.patch("autoanatomy.engine.api.validate_device_type_api", return_value=None), \
         mock.patch("shutil.disk_usage", return_value=(0, 0, 100 * 1e9)):
        yield calls


def test_single_task_is_unchanged_from_pre_multitask_behavior(segment_calls):
    rc = cmd_segment(_args())
    assert rc == 0
    assert len(segment_calls) == 1
    assert segment_calls[0]["task"] == "dental_segmentator"
    assert segment_calls[0]["roi_subset"] is None
    assert str(segment_calls[0]["output"]) == "out"


def test_single_task_ml_keeps_literal_output_path(segment_calls):
    rc = cmd_segment(_args(ml=True, output="out.nii.gz"))
    assert rc == 0
    assert len(segment_calls) == 1
    assert str(segment_calls[0]["output"]) == "out.nii.gz"


def test_multi_task_runs_both_with_no_structures_filter(segment_calls):
    rc = cmd_segment(_args(task=["dental_segmentator", "head_muscles"]))
    assert rc == 0
    assert len(segment_calls) == 2
    assert {c["task"] for c in segment_calls} == {"dental_segmentator", "head_muscles"}
    by_task = {c["task"]: c["roi_subset"] for c in segment_calls}
    assert by_task["dental_segmentator"] is None
    # head_muscles defaults to masseter, temporalis and medial pterygoid.
    assert by_task["head_muscles"] == [
        "masseter_right", "masseter_left", "temporalis_right", "temporalis_left",
        "medial_pterygoid_right", "medial_pterygoid_left",
    ]
    assert all(str(c["output"]) == "out" for c in segment_calls)


def test_multi_task_ml_suffixes_output_per_task(segment_calls):
    rc = cmd_segment(_args(task=["dental_segmentator", "head_muscles"], ml=True, output="out.nii.gz"))
    assert rc == 0
    outs = sorted(str(c["output"]) for c in segment_calls)
    assert outs == ["out_dental_segmentator.nii.gz", "out_head_muscles.nii.gz"]


def test_multi_task_structures_split_per_task(segment_calls):
    rc = cmd_segment(_args(
        task=["dental_segmentator", "head_muscles"],
        structures="mandible,masseter_left,tongue",
    ))
    assert rc == 0
    by_task = {c["task"]: c["roi_subset"] for c in segment_calls}
    assert by_task["dental_segmentator"] == ["mandible"]
    assert sorted(by_task["head_muscles"]) == ["masseter_left", "tongue"]


def test_multi_task_structures_matching_only_one_task_skips_the_other(segment_calls):
    rc = cmd_segment(_args(task=["dental_segmentator", "head_muscles"], structures="mandible"))
    assert rc == 0
    assert len(segment_calls) == 1
    assert segment_calls[0]["task"] == "dental_segmentator"
    assert segment_calls[0]["roi_subset"] == ["mandible"]


def test_unknown_structure_name_is_an_error(segment_calls):
    rc = cmd_segment(_args(
        task=["dental_segmentator", "head_muscles"],
        structures="mandible,not_a_real_structure",
    ))
    assert rc == 1
    assert segment_calls == []


def test_structures_matching_no_selected_task_is_an_error(segment_calls):
    rc = cmd_segment(_args(task=["dental_segmentator"], structures="masseter_left"))
    assert rc == 1
    assert segment_calls == []


def test_repeated_task_on_cli_is_deduped(segment_calls):
    rc = cmd_segment(_args(task=["head_muscles", "head_muscles"]))
    assert rc == 0
    assert len(segment_calls) == 1


def test_muscle_refine_flags_reach_segment(segment_calls):
    rc = cmd_segment(_args(task=["head_muscles"], muscle_refine=False, muscle_meshes=False))
    assert rc == 0
    assert segment_calls[0]["refine_muscles"] is False
    assert segment_calls[0]["muscle_meshes"] is False


def test_muscle_flags_default_on_in_the_parser():
    from autoanatomy.cli.main import build_parser
    args = build_parser().parse_args(["segment", "-i", "s.nii.gz", "-o", "out", "-ta", "head_muscles"])
    assert args.muscle_refine is True and args.muscle_meshes is True
    args = build_parser().parse_args(["segment", "-i", "s.nii.gz", "-o", "out", "--no-muscle-refine", "--no-muscle-meshes"])
    assert args.muscle_refine is False and args.muscle_meshes is False
