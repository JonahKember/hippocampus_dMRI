"""Numerical regression tests of the manuscript workflow."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation

from hippocampus_dMRI.workflow import run
from hippocampus_dMRI.gradient import classify_regions, fit_gradient


def check_phantom(root, affine):
    # Constant diffusion tensor in scanner space. The directional kurtosis at
    # each voxel is independent of direction, so its mean is known exactly.
    shape = (4, 5, 6)
    rotation = Rotation.from_euler("xyz", [26, 39, 17], degrees=True).as_matrix()
    tensor = rotation @ np.diag([0.00135, 0.00070, 0.00040]) @ rotation.T
    normals = np.random.default_rng(193).normal(size=(120, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    directions = np.vstack((np.zeros((4, 3)), normals))
    bvals = np.repeat([0, 1500, 3000], [4, 60, 60])
    adc = np.einsum("ij,jk,ik->i", directions, tensor, directions)
    known_mk = np.linspace(0.38, 0.78, np.prod(shape)).reshape(shape)
    signal = (1000 * np.exp(-bvals * adc + (bvals * adc)**2 * known_mk[..., None] / 6)).astype("float32")

    dwi = root / "signal.nii.gz"
    mask = root / "mask.nii.gz"
    surf = root / "plane.surf.gii"
    nib.save(nib.Nifti1Image(signal, affine), dwi)
    roi = np.ones(shape, dtype="uint8")
    roi[0, 0, 0] = 0
    nib.save(nib.Nifti1Image(roi, affine), mask)
    vertices = np.array([[0, 0, 0], [5, 0, 5], [0, 5, 0]], dtype="float32")
    triangles = np.array([[0, 1, 2]], dtype="int32")
    nib.save(nib.gifti.GiftiImage(darrays=[
        nib.gifti.GiftiDataArray(vertices, intent="pointset"),
        nib.gifti.GiftiDataArray(triangles, intent="triangle"),
    ]), surf)
    np.savetxt(root / "grad.bval", bvals[None, :])
    axes = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    fsl = directions @ axes
    if np.linalg.det(axes) > 0:
        fsl[:, 0] *= -1
    np.savetxt(root / "grad.bvec", fsl.T)

    output = run(dwi, root / "grad.bval", root / "grad.bvec", mask, surf, root / "maps")
    def read(name):
        return nib.load(output / (name + ".nii.gz")).get_fdata()

    use = roi.astype(bool)
    plane_normal = np.array([-1, 0, 1]) / np.sqrt(2)
    normal = plane_normal @ tensor @ plane_normal
    tangent = (np.trace(tensor) - normal) / 2
    np.testing.assert_allclose(read("DKT_MK")[use], known_mk[use], atol=1e-5, rtol=0)
    np.testing.assert_allclose(read("diffusion_normal")[use], normal, atol=1e-8, rtol=0)
    np.testing.assert_allclose(read("diffusion_tangential")[use], tangent, atol=1e-8, rtol=0)
    np.testing.assert_allclose(read("diffusion_log_ratio")[use], np.log(tangent / normal),
                               atol=1e-6, rtol=0)
    high = read("axon_mask")
    low = read("dendrite_mask")
    np.testing.assert_array_equal(high + low, roi)
    assert not np.any(high * low)
    assert known_mk[high.astype(bool)].mean() > known_mk[low.astype(bool)].mean()
    assert json.loads((output / "regions.json").read_text())["excluded_roi_voxels"] == 0


class RegionWorkflowTest(unittest.TestCase):
    def test_exclusions_and_reversed_gradient(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shape = (4, 5, 6)
            keys = ("mask_refined", "DKT_MK", "diffusion_normal", "diffusion_tangential",
                    "diffusion_log_ratio", "spatial_gradient", "axon_mask", "dendrite_mask")
            paths = {key: root / (key + ".nii.gz") for key in keys}

            def save(key, values):
                nib.save(nib.Nifti1Image(values.astype("float32"), np.eye(4)), paths[key])

            roi = np.ones(shape)
            roi.flat[0] = 0
            normal = np.ones(shape)
            normal.flat[1] = 0
            mk = np.linspace(.2, 1, roi.size).reshape(shape)
            mk.flat[2] = np.nan
            save("mask_refined", roi)
            save("diffusion_normal", normal)
            save("diffusion_tangential", 1 + 0.1 * mk)
            save("DKT_MK", mk)
            fit_gradient(paths)
            qc = classify_regions(paths)
            self.assertEqual(qc["excluded_roi_voxels"], 2)
            high = nib.load(paths["axon_mask"]).get_fdata()
            low = nib.load(paths["dendrite_mask"]).get_fdata()
            valid = roi.copy()
            valid.flat[1:3] = 0
            np.testing.assert_array_equal(high + low, valid)
            score = nib.load(paths["spatial_gradient"]).get_fdata()
            save("spatial_gradient", 1 - score)
            classify_regions(paths)
            np.testing.assert_array_equal(high, nib.load(paths["axon_mask"]).get_fdata())

    def test_rotated_tensor_and_partition(self):
        with TemporaryDirectory() as root:
            check_phantom(Path(root), np.eye(4))

    def test_oblique_left_handed_voxel_grid(self):
        with TemporaryDirectory() as root:
            affine = np.eye(4)
            affine[:3, :3] = Rotation.from_euler("yz", [35, 16], degrees=True).as_matrix() @ np.diag([-1., 2., 1.5])
            check_phantom(Path(root), affine)


if __name__ == "__main__":
    unittest.main()
