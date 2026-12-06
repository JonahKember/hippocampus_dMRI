"""Single-hemisphere workflow for preprocessed diffusion data and aligned anatomy."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from .fitting import fit_tensors, project_diffusion
from .gradient import classify_regions, fit_gradient
from .noddi import fit_amico


def run(dwi, bvals, bvecs, mask, surface, output, noddi=False):
    ref = nib.load(mask)
    source = nib.load(dwi)
    if (len(ref.shape) != 3 or len(source.shape) != 4 or source.shape[:3] != ref.shape
            or not np.allclose(source.affine, ref.affine, rtol=0, atol=1e-4)):
        raise ValueError("DWI and mask must have matching spatial dimensions and affines.")
    weights = np.loadtxt(bvals)
    vectors = np.loadtxt(bvecs)
    if weights.shape != (source.shape[-1],) or vectors.shape != (3, source.shape[-1]):
        raise ValueError("Expected one b-value and one FSL b-vector column per DWI volume.")
    if not np.isfinite(weights).all() or not np.isfinite(vectors).all() or np.any(weights < 0):
        raise ValueError("Gradients must be finite and b-values nonnegative.")
    roi = ref.get_fdata()
    if not np.isin(roi, (0, 1)).all() or roi.sum() <= 30:
        raise ValueError("Supply a binary single-hemisphere mask with >30 voxels.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / 'maps'
        folder.mkdir()
        paths = dict(dwi_upsampled=str(dwi), bvals=str(bvals), bvecs=str(bvecs),
                     mask_refined=str(mask), inner_refined=str(surface))
        names = ('DT_tensor DKT_tensor DT_fa DT_adc DT_ad DT_rd DT_eigenvals DT_eigenvecs '
                 'DKT_params DKT_MK DKT_AK DKT_RK DKT_KFA diffusion_normal diffusion_tangential '
                 'diffusion_log_ratio spatial_gradient axon_mask dendrite_mask noddi_NDI noddi_ODI')
        for name in names.split():
            paths[name] = str(folder / f'{name}.nii.gz')
        fit_tensors(paths)
        project_diffusion(paths)
        fit_gradient(paths)
        qc = classify_regions(paths)
        (folder / 'regions.json').write_text(json.dumps(qc, indent=2) + '\n')
        if noddi:
            fit_amico(paths)
            ndi = nib.load(paths['noddi_NDI']).get_fdata()
            odi = nib.load(paths['noddi_ODI']).get_fdata()
            with (folder / 'regional_means.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['region', 'mask_voxels', 'finite_voxels', 'mean_NDI', 'mean_ODI'])
                for name in ('axon_mask', 'dendrite_mask', 'mask_refined'):
                    region = nib.load(paths[name]).get_fdata() > 0
                    use = region & np.isfinite(ndi) & np.isfinite(odi)
                    if not use.any():
                        raise ValueError(f'No finite NODDI observations for {name}')
                    writer.writerow([name, region.sum(), use.sum(), ndi[use].mean(), odi[use].mean()])
        folder.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dwi', 'bvals', 'bvecs', 'mask', 'surface', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--noddi', action='store_true', help='Also fit NODDI via kwneuro/AMICO.')
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
