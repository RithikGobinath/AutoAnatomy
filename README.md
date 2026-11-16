# AutoAnatomy

Craniofacial CT segmentation — jaw, teeth, skull, mandibular canal and
chewing muscles — with a terminal GUI, built around a real nnU-Net inference
engine.

> **Status: under construction.** The segmentation engine is real (real
> downloaded nnU-Net weights, real GPU/CPU inference, real DICOM/NIfTI I/O).
> The product surface around it — batch runs, 3D mesh export for tasks other
> than the muscles, additional craniofacial tasks — is scaffolded but not all
> wired up yet. Those are
> marked `[Phase 2]` wherever they show up in the TUI.

## What it segments today

**`dental_segmentator`** (5 classes, 0.43x0.31x0.43mm native spacing) — the
default task, tuned for boundary accuracy: a finer 0.25 sliding-window step
size and the smoothest resampling path. Mirroring test-time augmentation is
available but off by default (roughly 8x slower for a small Dice gain) —
toggle with `--mirroring`/`--no-mirroring` or the TUI's Advanced Settings.
Validated on both conventional CT and CBCT (Dot et al., J Dentistry 2024):

| Label | Structure |
|-------|-----------|
| 1 | upper_skull |
| 2 | mandible |
| 3 | upper_teeth |
| 4 | lower_teeth |
| 5 | mandibular_canal |

**`head_muscles`** (11 classes, 0.75x0.75x1.0mm) — the muscle task, and the
only one: TotalSegmentator's head_muscles model (nnU-Net task 777, no license
needed). It predicts masseter, temporalis, medial and lateral pterygoid
(left and right separately), tongue and digastric.

By default a run saves **masseter, temporalis and medial pterygoid**, left and
right. Name any other structure with `--structures` (or tick it in the TUI) to
save it too.

## Muscle segmentation

The home screen has a **Muscle segmentation** section (`m`). It runs
`head_muscles`, then a refinement and export step on the scan's own grid
([`engine/muscle_export.py`](autoanatomy/engine/muscle_export.py)):

1. **Smooth upsampling.** The model works at 0.75x0.75x1.0mm, so its labels
   are stair-stepped on a finer scan. Each mask is blurred and re-thresholded
   on the scan grid, small gaps are closed, voxels on the bone edge are
   dropped and the largest connected piece is kept.
2. **Mesh.** The surface is smoothed with a windowed-sinc filter and written
   as `<structure>.stl` (LPS millimetres, so it loads aligned in 3D Slicer).
3. **Masks from the mesh.** The smoothed surface is voxelised back into the
   mask, so the NIfTI and the STL describe the same shape. A voxel claimed by
   two muscles goes to the one that is stronger there.

Label ids, file names, the multilabel label table and `statistics.json` are
unchanged. `muscle_export_qc.json` is written next to the masks with each
structure's volume and the share of its voxels in the muscle (20–120 HU), fat
and bone ranges.

```bash
autoanatomy segment -i scan.nii.gz -o out/ -ta head_muscles
autoanatomy segment -i scan.nii.gz -o muscles.nii.gz -ta head_muscles --ml
autoanatomy segment -i scan.nii.gz -o out/ -ta head_muscles --structures masseter_right,masseter_left,tongue
autoanatomy segment -i scan.nii.gz -o out/ -ta head_muscles --no-muscle-meshes   # masks only
autoanatomy segment -i scan.nii.gz -o out/ -ta head_muscles --no-muscle-refine   # raw model labels
```

The refinement has been checked by eye on one contrast head-and-neck CT
(masseter, temporalis and the pterygoids); it has not been scored against
hand-drawn reference masks. Thin sheets under about 1 mm, such as the upper
edge of temporalis, are below what CT resolves and are not recovered.

## Quick start

```bash
# 1. Set up an isolated environment, install deps, download real model weights
./scripts/setup_env.sh        # or scripts\setup_env.ps1 on Windows

# 2. Launch the terminal GUI
.venv/bin/autoanatomy-gui      # or .venv\Scripts\autoanatomy-gui.exe on Windows

# ...or drive it headlessly
.venv/bin/autoanatomy segment -i scan.nii.gz -o out/ --device gpu
.venv/bin/autoanatomy list-structures
.venv/bin/autoanatomy check
```

First run downloads the model checkpoint(s) for whichever task(s) you select
from GitHub releases / Zenodo.

## How it works

1. **DentalSegmentator inference.** The real nnU-Net model (`nnUNetTrainer`,
   task 112) runs directly on the full input scan at its native
   0.43x0.31x0.43mm spacing — no cropping, 0.25 sliding-window step size,
   mirroring TTA available via `--mirroring` (off by default).
2. **Postprocess + export.** Masks are resampled back to the original scan
   geometry (via nnU-Net's own probability-based resampling, not a manual
   nearest-neighbor pass) and written out as NIfTI (per-structure or
   multilabel).
3. **Muscles only.** `head_muscles` masks then go through the refinement and
   STL export described above.

See [`autoanatomy/engine/api.py`](autoanatomy/engine/api.py) for the full
pipeline.

## Project layout

```
autoanatomy/
  engine/   nnU-Net segmentation engine
  cli/      headless CLI (`autoanatomy`)
  tui/      Textual terminal GUI (`autoanatomy-gui`)
scripts/    environment setup
tests/      pytest suite (class map correctness + real inference smoke test)
```

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party
attribution.
