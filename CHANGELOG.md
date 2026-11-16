# Changelog

## 0.5.0

- `head_muscles` (TotalSegmentator task 777) is now the only muscle task.
  Remove the `auto3dseg_muscles` task, its MONAI dependency, checkpoint
  download and home-screen section, and remove the `headneck_muscles` task
  (the one task that needed a commercial license).
- Add a refinement and export step after `head_muscles`
  (`engine/muscle_export.py`): masks are smoothed on the scan's own grid
  instead of being left stair-stepped at the model's 0.75x0.75x1.0mm,
  bone-edge voxels are trimmed, the largest piece per muscle is kept, and
  each structure is also written as a windowed-sinc-smoothed `<name>.stl`.
  Label ids, file names and the multilabel label table are unchanged.
  `muscle_export_qc.json` records volumes and Hounsfield-range fractions.
- A `head_muscles` run saves masseter, temporalis and medial pterygoid (left
  and right) by default; other structures are opt-in via `--structures` or
  the structure checkboxes. The Python API still returns every structure
  when `roi_subset` is `None`.
- New CLI options `--muscle-refine/--no-muscle-refine` and
  `--muscle-meshes/--no-muscle-meshes`; matching `refine_muscles` and
  `muscle_meshes` arguments on `segment()` and checkboxes in the TUI.
- The home screen's muscle entry is now **Muscle segmentation** (`m`) and
  opens the configuration screen with `head_muscles` only. The results
  screen reports how many muscle meshes were saved.
- New dependencies: `vtk`, `scipy`. Removed: `monai`.

The refinement was checked by eye on one contrast head-and-neck CT. This
release does not claim a measured accuracy result against labelled muscles.

## 0.4.0

- Add the `individual_teeth` task: the 32 permanent teeth as separate masks,
  named by FDI number (`tooth_11` ... `tooth_48`). `dental_segmentator` and
  its lumped `upper_teeth`/`lower_teeth` output are unchanged.
- Built on the ToothSeg nnU-Net checkpoints (MIC-DKFZ, Apache-2.0, trained on
  the ToothFairy2 dataset). A semantic model and a border-core instance model
  are combined: instances are decoded by connected components and each is
  labelled by its majority semantic class. Only the individual-tooth output
  was taken from ToothSeg.
- Run both models with sequential in-process export, because full-volume
  resampling to 0.2/0.3 mm can otherwise kill the export worker.
- The checkpoints (about 920 MB) download from Zenodo on first use.
- Merge the 0.3.0 release line (Auto3DSeg muscles, femur semi-auto) with the
  local main branch.

This release does not claim an independently measured accuracy result for
`individual_teeth`; it was smoke-tested end to end but not validated against
labelled dental scans.

## 0.3.0

- Add a dedicated **Auto3DSeg** home-screen section and muscle workflow.
- Add the `auto3dseg_muscles` CLI/Python task for **masseter, temporalis and
  medial pterygoid**, with both sides combined in each muscle mask.
- Run the released MONAI Whole Head Segmentation 0.5 mm v1.0.1 checkpoint
  at its saved approximately 0.46 mm target spacing. Preserve its intensity
  normalization, spacing tolerance, Gaussian sliding-window overlap and
  two-component muscle cleanup, and restore the original scan geometry.
- Support selected structures, binary or multilabel NIfTI export, statistics,
  GPU/CPU devices, optional mirroring, and live completed-tile progress.
- Verify downloaded archives/checkpoints and load tensor weights without
  evaluating checkpoint configuration expressions.
- Include the terminal GUI stylesheet in installed packages.

The checkpoint is downloaded from its publisher on first use. This release
does not claim an independently measured improvement in muscle accuracy.
