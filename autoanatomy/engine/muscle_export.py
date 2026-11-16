"""Smooth refinement and STL export for the ``head_muscles`` task.

The head_muscles model (TotalSegmentator task 777) predicts at
0.75 x 0.75 x 1.0 mm. Copied back onto a finer scan grid, its labels are
stair-stepped. This module runs after that prediction, on the scan's own grid:

1. per structure: blur the label and re-threshold it (removes the steps),
   close small gaps, drop voxels that sit on the bone edge, keep the largest
   connected piece;
2. smooth the resulting surface with a windowed-sinc filter (the filter
   3D Slicer uses for its surface smoothing) and write it as ``<name>.stl``;
3. voxelise the smoothed surface back into the mask, so the NIfTI masks and
   the meshes describe the same shape. A voxel claimed by two structures goes
   to the one whose pre-smoothing field is stronger there.

Label ids, file names and the multilabel label table are unchanged, so every
downstream consumer of head_muscles output keeps working.

Nothing here needs torch or model weights.
"""
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from autoanatomy.engine.nifti_ext_header import add_label_map_to_nifti

# head_muscles prediction spacing in mm (see api.py, task 777).
MODEL_SPACING_MM = (0.75, 0.75, 1.0)

PARAMS = dict(
    label_blur_mm=tuple(0.6 * s for s in MODEL_SPACING_MM),  # 0.6 model voxels
    crop_margin_mm=10.0,
    ct_smooth_mm=0.5,
    bone_hu=300.0, bone_trim_hu=250.0, bone_trim_mm=1.5,
    close_mm=1.2,
    field_sigma_mm=0.45,
    sinc_passband=0.01, sinc_iterations=60,
    qc_smooth_vox=1.5, qc_fat_hu=-20.0, qc_bone_hu=200.0, qc_muscle_hu=(20.0, 120.0),
)

QC_FILENAME = "muscle_export_qc.json"


def _vtk():
    try:
        from vtkmodules.util import numpy_support
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData
        from vtkmodules.vtkFiltersCore import vtkWindowedSincPolyDataFilter
        from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil
    except ImportError as e:  # pragma: no cover - exercised only without vtk installed
        raise ImportError(
            "head_muscles refinement and STL export need the 'vtk' package (pip install vtk). "
            "Pass refine_muscles=False / --no-muscle-refine to save the raw model labels instead."
        ) from e
    return dict(ns=numpy_support, vtkPoints=vtkPoints, vtkCellArray=vtkCellArray, vtkImageData=vtkImageData,
                vtkPolyData=vtkPolyData, vtkWindowedSincPolyDataFilter=vtkWindowedSincPolyDataFilter,
                vtkImageStencilToImage=vtkImageStencilToImage, vtkPolyDataToImageStencil=vtkPolyDataToImageStencil)


def _ball(radius_mm, zoom):
    r = np.maximum(np.ceil(radius_mm / zoom).astype(int), 1)
    g = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    return (g[0] * zoom[0]) ** 2 + (g[1] * zoom[1]) ** 2 + (g[2] * zoom[2]) ** 2 <= radius_mm ** 2 + 1e-6


def _largest(mask):
    from scipy import ndimage as ndi
    cc, n = ndi.label(mask)
    if n <= 1:
        return mask
    return cc == (np.argmax(ndi.sum(mask, cc, range(1, n + 1))) + 1)


def _to_polydata(field, zoom, v):
    from skimage import measure
    verts, faces, _, _ = measure.marching_cubes(field, 0.5, spacing=tuple(float(z) for z in zoom))
    pts = v["vtkPoints"](); pts.SetData(v["ns"].numpy_to_vtk(verts.astype(np.float64), deep=True))
    cells = v["vtkCellArray"]()
    cells.SetData(3, v["ns"].numpy_to_vtk(np.ascontiguousarray(faces, dtype=np.int64).ravel(), deep=True))
    pd = v["vtkPolyData"](); pd.SetPoints(pts); pd.SetPolys(cells)
    return pd


def _sinc_smooth(pd, v):
    s = v["vtkWindowedSincPolyDataFilter"](); s.SetInputData(pd)
    s.SetNumberOfIterations(PARAMS["sinc_iterations"]); s.SetPassBand(PARAMS["sinc_passband"])
    s.BoundarySmoothingOff(); s.FeatureEdgeSmoothingOff(); s.NonManifoldSmoothingOn(); s.NormalizeCoordinatesOn()
    s.Update()
    return s.GetOutput()


def _stencil(pd, shape, zoom, v):
    img = v["vtkImageData"](); img.SetDimensions(*shape); img.SetSpacing(*zoom); img.SetOrigin(0, 0, 0)
    st = v["vtkPolyDataToImageStencil"](); st.SetInputData(pd)
    st.SetOutputSpacing(*zoom); st.SetOutputOrigin(0, 0, 0); st.SetOutputWholeExtent(img.GetExtent()); st.Update()
    si = v["vtkImageStencilToImage"](); si.SetInputConnection(st.GetOutputPort())
    si.SetInsideValue(1); si.SetOutsideValue(0); si.SetOutputScalarTypeToUnsignedChar(); si.Update()
    return v["ns"].vtk_to_numpy(si.GetOutput().GetPointData().GetScalars()).reshape(shape, order="F") > 0


def mesh_to_world_lps(pd, zoom, index_offset, affine, v=None):
    """Vertices (N,3) in LPS millimetres and faces (M,3) for a mesh built in crop-index space.

    LPS is the convention 3D Slicer assumes when it loads an STL, so the mesh
    lands on the scan without a transform.
    """
    v = v or _vtk()
    verts = v["ns"].vtk_to_numpy(pd.GetPoints().GetData())
    faces = v["ns"].vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    world = nib.affines.apply_affine(affine, verts / np.asarray(zoom) + np.asarray(index_offset))
    world[:, :2] *= -1
    return world, faces


def write_stl(path, vertices, faces):
    """Write a binary STL with outward-facing triangles. Returns the triangle count."""
    tri = vertices[faces]
    if np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() < 0:
        tri = tri[:, ::-1]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = n; rec["v"] = tri
    with open(path, "wb") as fh:
        fh.write(b"AutoAnatomy head_muscles mesh (LPS, mm)".ljust(80, b"\0"))
        fh.write(np.uint32(len(tri)).tobytes())
        fh.write(rec.tobytes())
    return len(tri)


def refine_head_muscles(ct_img, seg_img, label_map, quiet=False):
    """Refine every structure in ``label_map`` ({label id: name}).

    ``seg_img`` is the multilabel head_muscles result on the same grid as
    ``ct_img``. Returns ``(refined uint8 array, meshes, qc)`` where ``meshes``
    maps a structure name to ``(vertices_lps_mm, faces)`` and ``qc`` maps it to
    volumes and Hounsfield-range fractions.
    """
    from scipy import ndimage as ndi

    if ct_img.shape[:3] != seg_img.shape[:3]:
        raise ValueError("refine_head_muscles needs the segmentation on the scan's own grid.")
    v = _vtk()
    zoom = np.array(ct_img.header.get_zooms()[:3], dtype=float)
    vox_mm3 = float(zoom.prod())
    seg = np.asanyarray(seg_img.dataobj).astype(np.uint8)
    ct_data = ct_img.dataobj
    final = np.zeros(seg.shape, np.uint8)
    best = np.zeros(seg.shape, np.float16)
    meshes, qc, crops = {}, {}, {}

    for label_id, name in label_map.items():
        raw = seg == label_id
        if not raw.any():
            qc[name] = dict(empty=True)
            continue
        idx = np.where(raw)
        margin = np.round(PARAMS["crop_margin_mm"] / zoom).astype(int)
        lo = np.array([max(0, idx[i].min() - margin[i]) for i in range(3)])
        hi = np.array([min(seg.shape[i], idx[i].max() + margin[i] + 1) for i in range(3)])
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        ct = np.asarray(ct_data[sl]).astype(np.float32)

        seed = ndi.gaussian_filter(raw[sl].astype(np.float32), np.array(PARAMS["label_blur_mm"]) / zoom) > 0.5
        if not seed.any():   # a structure thinner than the blur: keep the model's own voxels
            seed = raw[sl]
        sm = ndi.gaussian_filter(ct, PARAMS["ct_smooth_mm"] / zoom)
        bone = _largest(sm > PARAMS["bone_hu"])
        mask = ndi.binary_fill_holes(ndi.binary_closing(seed, _ball(PARAMS["close_mm"], zoom)))
        if bone.any():
            near_bone = ndi.distance_transform_edt(~bone, sampling=zoom) < PARAMS["bone_trim_mm"]
            mask &= ~((sm > PARAMS["bone_trim_hu"]) & near_bone)
        field = ndi.gaussian_filter(mask.astype(np.float32), PARAMS["field_sigma_mm"] / zoom)
        keep = _largest(field > 0.5)
        if not keep.any():
            keep, field = seed, seed.astype(np.float32)
        field = np.pad(np.where(keep, field, 0), 2)

        pd = _sinc_smooth(_to_polydata(field, zoom, v), v)
        refined = _stencil(pd, field.shape, zoom, v)[2:-2, 2:-2, 2:-2]
        score = np.maximum(field[2:-2, 2:-2, 2:-2], 0.01).astype(np.float16)
        win = refined & (score > best[sl])
        final[sl][win] = label_id
        best[sl][win] = score[win]
        meshes[name] = mesh_to_world_lps(pd, zoom, lo - 2, ct_img.affine, v)
        crops[name] = (label_id, sl, ct)
        qc[name] = dict(model_volume_mm3=float(raw.sum() * vox_mm3),
                        overlap_voxels_given_up=int((refined & ~win).sum()))
        if not quiet:
            print(f"  refined {name}")

    for name, (label_id, sl, ct) in crops.items():
        mask = final[sl] == label_id
        q = ndi.gaussian_filter(ct, PARAMS["qc_smooth_vox"])[mask]
        lo_hu, hi_hu = PARAMS["qc_muscle_hu"]
        qc[name].update(
            volume_mm3=float(mask.sum() * vox_mm3),
            components=int(ndi.label(mask)[1]),
            frac_muscle_hu=round(float(((q > lo_hu) & (q < hi_hu)).mean()), 3) if q.size else 0.0,
            frac_fat_hu=round(float((q < PARAMS["qc_fat_hu"]).mean()), 3) if q.size else 0.0,
            frac_bone_hu=round(float((q > PARAMS["qc_bone_hu"]).mean()), 3) if q.size else 0.0,
        )
    return final, meshes, qc


def refine_and_export(ct_img, seg_img, label_map, output=None, ml=False, meshes=True,
                      skip_saving=False, quiet=False):
    """Refine a head_muscles result and (re)write its outputs.

    Rewrites what the standard exporter wrote -- ``<name>.nii.gz`` per
    structure, or the single multilabel file when ``ml`` -- and adds
    ``<name>.stl`` per structure and ``muscle_export_qc.json`` next to them.
    Returns ``(multilabel Nifti1Image, qc dict)``.
    """
    if not quiet:
        print("Refining muscle masks...")
    final, mesh_data, qc = refine_head_muscles(ct_img, seg_img, label_map, quiet=quiet)

    header = ct_img.header.copy()
    header.set_data_dtype(np.uint8)
    header.extensions.clear()
    img_out = add_label_map_to_nifti(nib.Nifti1Image(final, ct_img.affine, header), label_map)

    if output is not None and not skip_saving:
        output = Path(output)
        out_dir = output.parent if ml else output
        out_dir.mkdir(exist_ok=True, parents=True)
        if ml:
            nib.save(img_out, output)
        else:
            plain = ct_img.header.copy()
            plain.set_data_dtype(np.uint8)
            plain.extensions.clear()
            for label_id, name in label_map.items():
                nib.save(nib.Nifti1Image((final == label_id).astype(np.uint8), ct_img.affine, plain),
                         str(out_dir / f"{name}.nii.gz"))
        if meshes:
            for name, (vertices, faces) in mesh_data.items():
                qc[name]["triangles"] = write_stl(out_dir / f"{name}.stl", vertices, faces)
                qc[name]["mesh_file"] = f"{name}.stl"
            if not quiet:
                print(f"  wrote {len(mesh_data)} STL mesh(es) to {out_dir}")
        with open(out_dir / QC_FILENAME, "w") as f:
            json.dump(dict(task="head_muscles", params=PARAMS, structures=qc), f, indent=2)
    return img_out, qc
