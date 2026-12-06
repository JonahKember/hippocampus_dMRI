import subprocess
import numpy as np
import nibabel as nib
from . import io_utils, volume_utils, surface_utils

from scipy.spatial import cKDTree
from dipy.core.gradients import gradient_table
from dipy.data import get_sphere
from dipy.reconst import dki, dki_micro


def fit_diffusion_tensors(config):

    for hemi in ['L', 'R']:
        fit_tensors(io_utils.get_paths(config, hemi))


def fit_tensors(paths):
    """Jointly estimate the diffusion and kurtosis tensors using DIPY WLS."""
    ref = nib.load(paths['dwi_upsampled'])
    roi = nib.load(paths['mask_refined'])
    if roi.shape != ref.shape[:3] or not np.allclose(roi.affine, ref.affine, rtol=0, atol=1e-4):
        raise ValueError("DWI and mask must be on the same spatial grid.")
    weights = np.loadtxt(paths['bvals'])
    directions = np.loadtxt(paths['bvecs']).T.copy()
    # FSL b-vectors are relative to the image axes, with x reversed for a
    # positive determinant. Fit in scanner RAS+ to share the surface's frame.
    axes = volume_utils.fsl_to_scanner_axes(ref.affine)
    gtab = gradient_table(weights, bvecs=directions @ axes.T)
    if not gtab.b0s_mask.any() or np.linalg.matrix_rank(dki.design_matrix(gtab)) < 22:
        raise ValueError("DKI requires b=0 and a full-rank multishell gradient scheme.")
    fit = dki.DiffusionKurtosisModel(gtab, fit_method="WLS").fit(
        ref.get_fdata(dtype=np.float32), mask=roi.get_fdata() > 0)

    def save(key, values):
        nib.save(nib.Nifti1Image(values.astype('float32'), ref.affine), paths[key])

    # Keep existing intermediate file conventions for downstream callers.
    tensor = fit.quadratic_form
    save('DT_tensor', tensor[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
    save('DT_eigenvals', fit.evals)
    save('DT_eigenvecs', fit.evecs.swapaxes(-2, -1).reshape(*roi.shape, 9))
    kurtosis = fit.kt.copy()
    kurtosis[..., [6, 7]] = kurtosis[..., [7, 6]]
    save('DKT_tensor', kurtosis)
    save('DKT_params', fit.model_params)
    for key, values in [('DT_fa', fit.fa), ('DT_adc', fit.md), ('DT_ad', fit.ad),
                        ('DT_rd', fit.rd), ('DKT_MK', fit.mk()), ('DKT_AK', fit.ak()),
                        ('DKT_RK', fit.rk()), ('DKT_KFA', fit.kfa)]:
        save(key, values)


def fit_mrtrix_tensors(paths):
    """Fit both tensors with MRtrix, then convert the fitted arrays for DIPY."""
    subprocess.run(['dwi2tensor', paths['dwi_upsampled'], paths['DT_tensor'],
                    '-dkt', paths['DKT_tensor'], '-fslgrad', paths['bvecs'],
                    paths['bvals'], '-force'], check=True)
    subprocess.run(['tensor2metric', paths['DT_tensor'],
                    '-fa', paths['DT_fa'], '-adc', paths['DT_adc'],
                    '-ad', paths['DT_ad'], '-rd', paths['DT_rd'],
                    '-value', paths['DT_eigenvals'], '-vector', paths['DT_eigenvecs'],
                    '-num', '1,2,3', '-modulate', 'none', '-force'], check=True)

    ref = nib.load(paths['DT_eigenvals'])
    values = ref.get_fdata()
    vectors = nib.load(paths['DT_eigenvecs']).get_fdata()
    kurtosis = nib.load(paths['DKT_tensor']).get_fdata()
    # MRtrix stores successive eigenvectors. DIPY flattens a matrix whose
    # columns are eigenvectors. The two formats also exchange W1333 and W2223.
    columns = vectors.reshape(*values.shape[:-1], 3, 3).swapaxes(-2, -1)
    kurtosis[..., [6, 7]] = kurtosis[..., [7, 6]]
    params = np.concatenate((values, columns.reshape(vectors.shape), kurtosis), axis=-1)
    nib.save(nib.Nifti1Image(params.astype('float32'), ref.affine), paths['DKT_params'])
    for key, metric in [('MK', dki.mean_kurtosis), ('AK', dki.axial_kurtosis),
                        ('RK', dki.radial_kurtosis), ('KFA', dki.kurtosis_fractional_anisotropy)]:
        result = metric(params.reshape(-1, 27)).reshape(ref.shape[:3])
        nib.save(nib.Nifti1Image(result.astype('float32'), ref.affine), paths['DKT_' + key])


def fit_neurite_volume_fraction(config):

    for hemi in ['L','R']:

        paths = io_utils.get_paths(config, hemi)

        mask_path   = paths['mask_refined']
        params_path = paths['DKT_params']
        nvf_path    = paths['neurite_volume_fraction']

        mask_nii      = nib.load(mask_path)
        voxel_indices = volume_utils.get_mask_voxel_indices(mask_path)
        params        = nib.load(params_path).get_fdata()

        awf = np.zeros_like(mask_nii.get_fdata())
        for voxel_idx in voxel_indices:

            x, y, z = voxel_idx
            voxel_params = params[x,y,z,:]
            awf[x, y, z] = dki_micro.axonal_water_fraction(voxel_params)

        # Write to NIFTI.
        awf_nii = nib.Nifti2Image(
            awf,
            affine=mask_nii.affine,
            header=mask_nii.header
        )
        nib.save(awf_nii, nvf_path)



def get_voxel_directional_diffusion(config):

    for hemi in ['L', 'R']:
        project_diffusion(io_utils.get_paths(config, hemi))


def project_diffusion(paths):
    """Project diffusion onto the nearest inner-surface normal and tangent plane."""
    surface = nib.load(paths['inner_refined'])
    coords = surface_utils.get_vertex_coords(surface)
    normals = surface_utils.get_vertex_normals(surface_utils.get_vertex_faces(surface), coords)
    ref = nib.load(paths['mask_refined'])
    mask = ref.get_fdata() > 0
    xyz = nib.affines.apply_affine(ref.affine, np.argwhere(mask))
    _, nearest = cKDTree(coords).query(xyz)
    values = nib.load(paths['DT_eigenvals']).get_fdata()[mask]
    rows = nib.load(paths['DT_eigenvecs']).get_fdata()[mask].reshape(-1, 3, 3)
    projections = np.einsum('vij,vj->vi', rows, normals[nearest])
    normal = (values * projections**2).sum(axis=1)
    tangential = (values.sum(axis=1) - normal) / 2
    for name, data in [('normal', normal), ('tangential', tangential)]:
        out = np.zeros(ref.shape, dtype='float32')
        out[mask] = data
        nib.save(nib.Nifti1Image(out, ref.affine), paths['diffusion_' + name])


def fit_sphere_kurtosis(config, sphere_name='symmetric362'):

    for hemi in ['L','R']:

        paths = io_utils.get_paths(config, hemi)

        params_path          = paths['DKT_params']
        kurtosis_sphere_path = paths['kurtosis_sphere']


        params_nii = nib.load(params_path)
        params = params_nii.get_fdata()

        # Get directions.
        sphere = get_sphere(name=sphere_name)
        n_dirs = len(sphere.theta)

        # Flatten voxels, calculate directional kurtosis, reshape.
        X, Y, Z, P = params.shape

        params_flat   = params.reshape(-1, P)
        kurtosis_flat = dki.apparent_kurtosis_coef(params_flat, sphere)
        kurtosis_vox  = kurtosis_flat.reshape(X, Y, Z, n_dirs)

        # Write directional kurtosis to NIFTI.
        kurtosis_nii = nib.Nifti1Image(
            kurtosis_vox,
            affine=params_nii.affine,
            header=params_nii.header
        )
        nib.save(kurtosis_nii, kurtosis_sphere_path)



def fit_sphere_diffusion(config, sphere_name='symmetric362'):

    # Get directions of sphere.
    sphere = get_sphere(name=sphere_name)
    theta = sphere.theta
    phi = sphere.phi

    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    sphere_dirs = np.stack([x, y, z], axis=1)
    n_dirs = sphere_dirs.shape[0]


    for hemi in ['L','R']:

        paths = io_utils.get_paths(config, hemi)

        mask_path        = paths['mask_refined']
        eigenvals_path   = paths['DT_eigenvals']
        eigenvecs_path   = paths['DT_eigenvecs']
        diff_sphere_path = paths['diffusion_sphere']

        # Load eigenvalues/vectors of the diffusion tensor.
        eigenvals = nib.load(eigenvals_path).get_fdata()
        eigenvecs = nib.load(eigenvecs_path).get_fdata()

        # Get diffusion tensor eigenvectors/eigenvalues.
        nx, ny, nz = eigenvals.shape[:3]
        vox_diffusion = np.zeros((nx, ny, nz, n_dirs))

        for x in range(nx):
            for y in range(ny):
                for z in range(nz):

                    vox_eigenvecs = eigenvecs[x,y,z,:].reshape(3,3).T
                    vox_eigenvals = eigenvals[x,y,z,:]

                    # DIPY order: Dxx, Dxy, Dyy, Dxz, Dyz, Dzz
                    # https://docs.dipy.org/dev/examples_built/reconstruction/reconst_dti.html

                    D = vox_eigenvecs @ np.diag(vox_eigenvals) @ vox_eigenvecs.T
                    dt_params = np.array([
                        D[0,0],
                        D[0,1],
                        D[1,1],
                        D[0,2],
                        D[1,2],
                        D[2,2]
                    ])

                    vox_diffusion[x,y,z,:] = dki.directional_diffusion(dt_params, sphere_dirs)

        mask = nib.load(mask_path)
        nii = nib.Nifti1Image(
            vox_diffusion,
            affine=mask.affine,
            header=mask.header
        )
        nib.save(nii, diff_sphere_path)