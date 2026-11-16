import argparse
import shutil
import sys
from pathlib import Path

from autoanatomy.engine.registry import (
    TASKS, TASK_SECTIONS, ROADMAP_TASKS, default_structures, format_classes_table, get_task_classes,
)

# See autoanatomy/tui/screens/run_progress.py for why this guard exists:
# nnU-Net's background export workers can hang/crash on a disk-full write in
# a way that's hard to catch cleanly, so refuse to start below this threshold.
MIN_FREE_DISK_GB = 5


def resampling_order(value):
    ivalue = int(value)
    if not 0 <= ivalue <= 5:
        raise argparse.ArgumentTypeError("resampling order must be between 0 and 5")
    return ivalue


def _ml_output_path(output, task, multi_task):
    """A single task keeps the exact literal path given (zero behavior change
    for existing single-task scripts). With more than one task, suffix the
    filename per task so the second task's --ml run can't silently overwrite
    the first's multilabel file. Mirrors tui/screens/run_progress.py."""
    if not multi_task:
        return output
    return output.with_name(f"{output.stem.removesuffix('.nii')}_{task}.nii.gz")


def cmd_segment(args):
    # Imported lazily: this pulls in torch/nnunetv2, which is slow and
    # unnecessary for --list-structures / check / download-weights.
    from autoanatomy.engine.api import segment, validate_device_type_api, release_task_memory

    try:
        validate_device_type_api(args.device)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    output = Path(args.output)
    _, _, free_bytes = shutil.disk_usage(str(output.anchor or "/"))
    free_gb = free_bytes / 1e9
    if free_gb < MIN_FREE_DISK_GB:
        print(
            f"error: only {free_gb:.1f} GB free on {output.anchor!r}. "
            f"Need at least {MIN_FREE_DISK_GB} GB of scratch space for a full-resolution run.",
            file=sys.stderr,
        )
        return 1

    tasks = list(dict.fromkeys(args.task))  # de-dupe, preserve order

    # {task: roi_subset_or_None}, only for tasks that will actually run.
    run_plan = {}
    if args.structures:
        requested = [s.strip() for s in args.structures.split(",") if s.strip()]
        unclaimed = set(requested)
        for task in tasks:
            valid = set(get_task_classes(task).values())
            matched = [s for s in requested if s in valid]
            unclaimed -= set(matched)
            if matched:
                run_plan[task] = matched
            else:
                print(f"skipping {task}: none of the requested --structures belong to it", file=sys.stderr)
        if unclaimed:
            print(
                f"error: unknown structure(s) for the selected task(s): {', '.join(sorted(unclaimed))}",
                file=sys.stderr,
            )
            return 1
        if not run_plan:
            print("error: no selected task has any of the requested --structures", file=sys.stderr)
            return 1
    else:
        run_plan = {task: default_structures(task) for task in tasks}

    multi_task = len(run_plan) > 1

    def _task_kwargs(task, roi_subset):
        return dict(
            input=Path(args.input),
            output=_ml_output_path(output, task, multi_task) if args.ml else output,
            task=task,
            ml=args.ml,
            device=args.device,
            quiet=args.quiet,
            verbose=args.verbose,
            statistics=args.statistics,
            remove_small_blobs=args.remove_small_blobs,
            nr_thr_resamp=args.resample_threads,
            nr_thr_saving=args.saving_threads,
            resampling_order=args.resampling_order,
            roi_subset=roi_subset,
            low_memory=args.low_memory,
            mirroring=args.mirroring,
            refine_muscles=args.muscle_refine,
            muscle_meshes=args.muscle_meshes,
        )

    if args.parallel_tasks and multi_task:
        from autoanatomy.engine.parallel_runner import run_tasks_concurrently

        if args.device not in ("cpu",) and not str(args.device).startswith("cpu"):
            print(
                f"warning: running {len(run_plan)} tasks in parallel on device={args.device!r} -- "
                "each task loads its own model into GPU memory at the same time, which can run out "
                "of VRAM depending on your GPU. Use --device cpu if that happens.",
                file=sys.stderr,
            )

        def _on_done(task_name, output_text, error):
            if output_text:
                print(f"=== {task_name} ===", file=sys.stderr if error else sys.stdout)
                print(output_text, end="", file=sys.stderr if error else sys.stdout)
            if error:
                print(f"error running {task_name}: {error}", file=sys.stderr)

        try:
            run_tasks_concurrently(
                [_task_kwargs(task, roi_subset) for task, roi_subset in run_plan.items()],
                on_task_done=_on_done,
                max_workers=args.max_parallel_tasks,
            )
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    else:
        for task, roi_subset in run_plan.items():
            segment(**_task_kwargs(task, roi_subset))
            release_task_memory(quiet=args.quiet)
    return 0


def cmd_list_structures(args):
    section = None
    for i, task in enumerate(TASKS):
        if i > 0:
            print()
        if TASK_SECTIONS[task] != section:
            section = TASK_SECTIONS[task]
            print(section)
        print(format_classes_table(task))
    print()
    print("Planned for later phases (not yet segmentable in this build):")
    for t in ROADMAP_TASKS:
        print(f"  - {t}")
    return 0


def cmd_check(args):
    print("AutoAnatomy system check")
    print("-" * 40)

    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if cuda_ok else "none"
        print(f"torch:          {torch.__version__}")
        print(f"CUDA available: {cuda_ok}")
        print(f"GPU:            {device_name}")
    except ImportError:
        print("torch:          NOT INSTALLED")

    import shutil
    from autoanatomy.engine.config import get_totalseg_dir, get_weights_dir
    from autoanatomy.engine.registry import TASK_WEIGHT_IDS
    from autoanatomy.engine.weights import weights_are_cached

    home_dir = get_totalseg_dir()
    weights_dir = get_weights_dir()
    print(f"home dir:       {home_dir}")
    print(f"weights dir:    {weights_dir}")

    cached = {
        task: all(weights_are_cached(tid) for tid in task_ids)
        for task, task_ids in TASK_WEIGHT_IDS.items()
    }
    print("weights cached: " + "  ".join(f"{task}={cached[task]}" for task in TASKS))

    total, used, free = shutil.disk_usage(home_dir.anchor or "/")
    print(f"disk free:      {free / 1e9:.1f} GB / {total / 1e9:.1f} GB")
    return 0


def cmd_download_weights(args):
    from autoanatomy.engine.weights import download_pretrained_weights
    from autoanatomy.engine.registry import TASK_WEIGHT_IDS

    for task in TASKS:
        for task_id in TASK_WEIGHT_IDS[task]:
            print(f"Downloading {task} model (task {task_id})...")
            download_pretrained_weights(task_id)
    print("Done.")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="autoanatomy",
        description="Segment craniofacial structures and head muscles in a CT scan.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_seg = sub.add_parser(
        "segment",
        help="Run segmentation on a CT scan",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Examples:\n"
                     "  autoanatomy segment -i t.nii.gz -o out\\ -ta dental_segmentator\n"
                     "  autoanatomy segment -i t.nii.gz -o out\\ -ta dental_segmentator head_muscles\n"
                     "  autoanatomy segment -i t.nii.gz -o out\\ -ta head_muscles "
                     "--structures masseter_right,masseter_left\n\n"
                     "head_muscles is the muscle task: its masks are smoothed on the scan's own grid\n"
                     "and each structure is also saved as <name>.stl.",
    )
    p_seg.add_argument("-i", "--input", required=True, help="CT NIfTI file or DICOM folder")
    p_seg.add_argument("-o", "--output", required=True, help="Output directory (or file path if --ml)")
    p_seg.add_argument("-ta", "--task", nargs="+", default=["dental_segmentator"], choices=TASKS,
                        help="One or more segmentation tasks to run, space-separated (default: "
                             "dental_segmentator). Run 'autoanatomy list-structures' to see every "
                             "task and the structures it produces.")
    p_seg.add_argument("--structures", metavar="NAME[,NAME...]",
                        help="Only save these structures (comma-separated names, matched against whichever "
                             "selected task(s) they belong to). Default: all structures for every selected task, "
                             "except head_muscles, which saves masseter, temporalis and medial pterygoid "
                             "(left and right); name others here, e.g. lateral_pterygoid_right or tongue.")
    p_seg.add_argument("--ml", action="store_true", help="Write a single multilabel NIfTI instead of one file per structure")
    p_seg.add_argument("--device", default="gpu", help="gpu | cpu | mps | gpu:X (default: gpu)")
    p_seg.add_argument("--parallel-tasks", action="store_true",
                        help="With more than one -ta task, run up to --max-parallel-tasks of them at once "
                             "(each in its own process) instead of strictly one after another. Faster when you "
                             "have CPU/RAM (or VRAM) headroom to spare, since each concurrent task's model is "
                             "loaded into memory at the same time.")
    p_seg.add_argument("--max-parallel-tasks", type=int, default=None, metavar="N",
                        help="With --parallel-tasks, cap how many tasks run at once (default: 2). Each one "
                             "loads its own full copy of the model + scan into memory, so raise this only if "
                             "you have the RAM/VRAM to spare -- an uncapped run is what causes out-of-memory "
                             "crashes with several tasks selected.")
    p_seg.add_argument("-q", "--quiet", action="store_true")
    p_seg.add_argument("-v", "--verbose", action="store_true")

    p_seg.add_argument("--statistics", action="store_true",
                        help="Compute per-structure volume/intensity stats and write statistics.json next to the output")
    p_seg.add_argument("--remove-small-blobs", nargs="?", const=200.0, default=False, type=float, metavar="MM3",
                        help="Postprocessing cleanup: drop disconnected blobs smaller than MM3 (default 200mm^3 if given with no value)")
    p_seg.add_argument("--resample-threads", type=int, default=1, metavar="N",
                        help="Threads used for image resampling (default: 1)")
    p_seg.add_argument("--saving-threads", type=int, default=6, metavar="N",
                        help="Threads used for writing output files (default: 6)")
    p_seg.add_argument("--resampling-order", type=resampling_order, default=3, metavar="0-5",
                        help="Interpolation order for resampling -- higher is smoother but slower (default: 3)")
    p_seg.add_argument("--low-memory", action="store_true",
                        help="Run prediction and export one case at a time in this same process instead of "
                             "handing the predicted array off to a background multiprocessing pool, and skip "
                             "nnU-Net's own pinned-memory preprocessing pipeline. Slower (no overlap between "
                             "GPU prediction and CPU-side export), but avoids two real failure modes: sending a "
                             "large array to a worker process means pickling a full copy of it first, which can "
                             "raise MemoryError on its own for a high-resolution volume even when the "
                             "prediction itself succeeded; and pinned-memory allocation for the background "
                             "preprocessing loader can raise a CUDA out-of-memory error even when there's VRAM "
                             "free for the model itself.")
    p_seg.add_argument("--muscle-refine", action=argparse.BooleanOptionalAction, default=True,
                        help="head_muscles only: smooth the model's 0.75 x 0.75 x 1.0 mm masks on the scan's "
                             "own grid (removes stair-stepping, trims bone-edge voxels, keeps the largest "
                             "piece per muscle). Default: on. --no-muscle-refine saves the raw model labels.")
    p_seg.add_argument("--muscle-meshes", action=argparse.BooleanOptionalAction, default=True,
                        help="head_muscles only, with --muscle-refine: also write one smoothed STL mesh per "
                             "structure (<name>.stl, LPS millimetres) next to the masks. Default: on.")
    p_seg.add_argument("--mirroring", action=argparse.BooleanOptionalAction, default=None,
                        help="Override this task's default mirroring test-time augmentation setting "
                             "(--mirroring forces it on, --no-mirroring forces it off). Mirroring runs "
                             "up to 8 extra flipped forward passes per tile for slightly cleaner "
                             "boundaries, at a real cost -- roughly 8x slower on CPU. dental_segmentator "
                             "defaults to off in this build for that reason. Default: use each task's own "
                             "recommended setting.")
    p_seg.set_defaults(func=cmd_segment)

    p_list = sub.add_parser("list-structures", help="List the structures this build can segment")
    p_list.set_defaults(func=cmd_list_structures)

    p_check = sub.add_parser("check", help="Report GPU/CUDA, weight cache, and disk status")
    p_check.set_defaults(func=cmd_check)

    p_dl = sub.add_parser("download-weights", help="Download all task models and the shared crop model")
    p_dl.set_defaults(func=cmd_download_weights)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
