"""engine/muscle_export.py on synthetic volumes -- no model weights needed."""
import json

import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("vtk")

from autoanatomy.engine import muscle_export
from autoanatomy.engine.nifti_ext_header import load_multilabel_nifti

SPACING = (0.5, 0.5, 0.5)
LABELS = {1: "masseter_right", 7: "medial_pterygoid_right"}


def _phantom():
    """Two touching soft-tissue ellipsoids in fat next to a bone slab, plus the
    blocky labels a 1.5 mm model would give after nearest-neighbour upsampling."""
    shape = (72, 72, 72)
    x, y, z = np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, SPACING)], indexing="ij")
    a = ((x - 14) / 7) ** 2 + ((y - 18) / 9) ** 2 + ((z - 18) / 10) ** 2 <= 1
    b = ((x - 25) / 6) ** 2 + ((y - 18) / 7) ** 2 + ((z - 18) / 8) ** 2 <= 1
    b &= ~a
    ct = np.full(shape, -80.0, np.float32)
    ct[a | b] = 60.0
    ct[:, :6, :] = 900.0                      # bone slab touching nothing
    seg = np.zeros(shape, np.uint8)
    seg[a] = 1
    seg[b] = 7
    coarse = seg[::3, ::3, ::3]               # 1.5 mm "model grid"
    blocky = np.repeat(np.repeat(np.repeat(coarse, 3, 0), 3, 1), 3, 2)[:shape[0], :shape[1], :shape[2]]
    affine = np.diag([-SPACING[0], SPACING[1], SPACING[2], 1.0])
    return nib.Nifti1Image(ct, affine), nib.Nifti1Image(blocky, affine), seg


def _dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def test_refine_keeps_volume_ids_and_moves_closer_to_the_true_shape():
    ct, blocky, truth = _phantom()
    refined, meshes, qc = muscle_export.refine_head_muscles(ct, blocky, LABELS, quiet=True)

    assert set(np.unique(refined)) == {0, 1, 7}
    blocky_data = np.asanyarray(blocky.dataobj)
    for label_id, name in LABELS.items():
        got, want = (refined == label_id).sum(), (truth == label_id).sum()
        assert abs(got - want) / want < 0.12, name
        assert qc[name]["components"] == 1
        assert qc[name]["frac_muscle_hu"] > 0.8
        # the stair-stepped input is further from the smooth true shape than the refined mask
        assert _dice(refined == label_id, truth == label_id) > _dice(blocky_data == label_id, truth == label_id)
        assert _dice(refined == label_id, truth == label_id) > 0.9
        vertices, faces = meshes[name]
        assert len(faces) > 100 and vertices.shape[1] == 3


def test_meshes_are_in_lps_world_coordinates():
    ct, blocky, _ = _phantom()
    refined, meshes, _ = muscle_export.refine_head_muscles(ct, blocky, {1: "masseter_right"}, quiet=True)
    vertices, _ = meshes["masseter_right"]
    idx = np.argwhere(refined == 1)
    ras = nib.affines.apply_affine(ct.affine, idx)
    lps = ras * np.array([-1, -1, 1])
    assert np.allclose(vertices.mean(0), lps.mean(0), atol=0.5)


def test_empty_structure_is_reported_not_fatal():
    ct, blocky, _ = _phantom()
    refined, meshes, qc = muscle_export.refine_head_muscles(ct, blocky, {1: "masseter_right", 3: "temporalis_right"}, quiet=True)
    assert qc["temporalis_right"] == {"empty": True}
    assert "temporalis_right" not in meshes
    assert (refined == 3).sum() == 0


def test_grid_mismatch_is_rejected():
    ct, blocky, _ = _phantom()
    small = nib.Nifti1Image(np.zeros((8, 8, 8), np.uint8), ct.affine)
    with pytest.raises(ValueError):
        muscle_export.refine_head_muscles(ct, small, LABELS, quiet=True)


@pytest.mark.parametrize("ml", [False, True])
def test_refine_and_export_writes_autoanatomy_style_outputs(tmp_path, ml):
    ct, blocky, _ = _phantom()
    output = tmp_path / "out" / "muscles.nii.gz" if ml else tmp_path / "out"
    img, qc = muscle_export.refine_and_export(ct, blocky, LABELS, output=output, ml=ml, quiet=True)
    out_dir = tmp_path / "out"

    assert img.shape == ct.shape and np.allclose(img.affine, ct.affine)
    _, label_map = load_multilabel_nifti(img)
    assert label_map == LABELS

    if ml:
        saved, saved_map = load_multilabel_nifti(output)
        assert saved_map == LABELS
        assert np.array_equal(np.asanyarray(saved.dataobj), np.asanyarray(img.dataobj))
    else:
        for label_id, name in LABELS.items():
            mask = nib.load(out_dir / f"{name}.nii.gz")
            data = np.asanyarray(mask.dataobj)
            assert data.dtype == np.uint8 and set(np.unique(data)) <= {0, 1}
            assert np.array_equal(data > 0, np.asanyarray(img.dataobj) == label_id)

    for name in LABELS.values():
        raw = (out_dir / f"{name}.stl").read_bytes()
        n_tri = int(np.frombuffer(raw[80:84], "<u4")[0])
        assert n_tri == qc[name]["triangles"] > 100
        assert len(raw) == 84 + 50 * n_tri
    report = json.loads((out_dir / muscle_export.QC_FILENAME).read_text())
    assert set(report["structures"]) == set(LABELS.values())


def test_meshes_and_saving_can_be_switched_off(tmp_path):
    ct, blocky, _ = _phantom()
    muscle_export.refine_and_export(ct, blocky, LABELS, output=tmp_path / "a", meshes=False, quiet=True)
    assert not list((tmp_path / "a").glob("*.stl"))
    assert (tmp_path / "a" / "masseter_right.nii.gz").exists()
    muscle_export.refine_and_export(ct, blocky, LABELS, output=tmp_path / "b", skip_saving=True, quiet=True)
    assert not (tmp_path / "b").exists()


def test_no_voxel_belongs_to_two_structures():
    ct, blocky, _ = _phantom()
    _, _, qc = muscle_export.refine_head_muscles(ct, blocky, LABELS, quiet=True)
    refined, _, _ = muscle_export.refine_head_muscles(ct, blocky, LABELS, quiet=True)
    total = sum((refined == k).sum() for k in LABELS)
    assert total == (refined > 0).sum()
    assert all(q["overlap_voxels_given_up"] >= 0 for q in qc.values())


def _fake_predictor(seg_img, ct_img, calls):
    """Stand-in for nnUNet_predict_image: writes the raw per-structure masks the
    way the real exporter does, then returns (multilabel, ct, stats)."""
    def fake(file_in, file_out, task_id, **kwargs):
        calls.append(kwargs)
        if file_out is not None and not kwargs.get("skip_saving"):
            data = np.asanyarray(seg_img.dataobj)
            if kwargs.get("multilabel_image"):
                file_out.parent.mkdir(parents=True, exist_ok=True)
                nib.save(seg_img, file_out)
            else:
                file_out.mkdir(parents=True, exist_ok=True)
                for label_id, name in LABELS.items():
                    nib.save(nib.Nifti1Image((data == label_id).astype(np.uint8), seg_img.affine), file_out / f"{name}.nii.gz")
        return seg_img, ct_img, None
    return fake


@pytest.mark.parametrize("refine", [True, False])
def test_segment_head_muscles_runs_the_refinement_step(tmp_path, monkeypatch, refine):
    from autoanatomy.engine import api, nnunet_runner

    ct, blocky, _ = _phantom()
    calls = []
    monkeypatch.setattr(api, "download_pretrained_weights", lambda task_id: None)
    monkeypatch.setattr(api, "increase_prediction_counter", lambda: None)
    monkeypatch.setattr(nnunet_runner, "nnUNet_predict_image", _fake_predictor(blocky, ct, calls))

    out = tmp_path / "out"
    result = api.segment(ct, out, task="head_muscles", roi_subset=list(LABELS.values()), device="cpu",
                         quiet=True, refine_muscles=refine)

    assert len(calls) == 1
    raw = np.asanyarray(blocky.dataobj)
    saved = np.asanyarray(nib.load(out / "masseter_right.nii.gz").dataobj) > 0
    if refine:
        assert (out / "masseter_right.stl").exists() and (out / "medial_pterygoid_right.stl").exists()
        assert (out / muscle_export.QC_FILENAME).exists()
        assert not np.array_equal(saved, raw == 1)                       # the raw file was replaced
        assert np.array_equal(saved, np.asanyarray(result.dataobj) == 1)  # by what segment() returned
    else:
        assert not list(out.glob("*.stl"))
        assert np.array_equal(saved, raw == 1)


def test_segment_head_muscles_can_skip_meshes(tmp_path, monkeypatch):
    from autoanatomy.engine import api, nnunet_runner

    ct, blocky, _ = _phantom()
    monkeypatch.setattr(api, "download_pretrained_weights", lambda task_id: None)
    monkeypatch.setattr(api, "increase_prediction_counter", lambda: None)
    monkeypatch.setattr(nnunet_runner, "nnUNet_predict_image", _fake_predictor(blocky, ct, []))
    out = tmp_path / "muscles.nii.gz"
    api.segment(ct, out, ml=True, task="head_muscles", roi_subset=list(LABELS.values()), device="cpu",
                quiet=True, muscle_meshes=False)
    assert not list(tmp_path.glob("*.stl"))
    _, label_map = load_multilabel_nifti(out)
    assert label_map == LABELS
