import numpy as np
import nibabel as nib


def get_mask_info(mask_path):

    nii = nib.load(mask_path)
    data = nii.get_fdata()

    indices = np.column_stack(np.where(data > 0))
    coords  = nib.affines.apply_affine(nii.affine, indices)
    flat    = data[data > 0]

    return data, flat, indices, coords

def get_mask_data(mask_path):
    return get_mask_info(mask_path)[0]

def get_mask_data_flat(mask_path):
    return get_mask_info(mask_path)[1]

def get_mask_voxel_indices(mask_path):
    return get_mask_info(mask_path)[2]

def get_mask_voxel_coords(mask_path):
    return get_mask_info(mask_path)[3]

def fsl_to_scanner_axes(affine):
    """Return the matrix mapping FSL gradient columns to scanner RAS+."""
    axes = affine[:3, :3] / nib.affines.voxel_sizes(affine)
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4, rtol=0):
        raise ValueError("A sheared grid has ambiguous b-vector axes; supply an orthogonal DWI grid.")
    if np.linalg.det(axes) > 0:
        axes[:, 0] *= -1
    return axes
