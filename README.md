# Hippocampal diffusion MRI

Generate two putative neurite-enriched regions within one hippocampus from a preprocessed multishell DWI, a hippocampal mask, and its aligned inner surface. Run each hemisphere independently. The command fits diffusion and kurtosis tensors, computes surface-relative diffusivity, estimates the joint diffusion gradient, and segments the gradient. An optional AMICO fit produces regional NDI and ODI estimates.

## Installation and input

From this checkout, install the Python package in a virtual environment with `python -m pip install .`. Use `python -m pip install '.[noddi]'` for the optional AMICO fit. Python 3.12 is suitable for both.

Provide a motion- and distortion-corrected DWI, matching FSL b-values and rotated b-vectors, a binary single-hemisphere hippocampal NIfTI mask on the DWI grid, and a GIFTI inner surface whose vertices are in the same scanner RAS+ millimetres. The DWI needs b=0 and at least two nonzero shells with enough independent directions for kurtosis fitting. A cropped hippocampal DWI keeps memory use manageable. Prepare the segmentation, registration, and analysis grid upstream and inspect the surface/mask alignment. The manuscript used 1.5 mm acquired voxels and a 0.5 mm processing grid.

```sh
hippocampus-regions --dwi dwi.nii.gz --bvals dwi.bval --bvecs dwi.bvec \
  --mask hemi-L_mask.nii.gz --surface hemi-L_inner.surf.gii \
  --output results/hemi-L --noddi
```

Choose a new results directory for each hemisphere. Results appear together after a successful run. The notebook shows the same workflow in Python.

## Calculations and outputs

* **Tensor fitting.** DIPY jointly estimates the diffusion and kurtosis tensors by weighted least squares in each hippocampal mask. FSL b-vectors are converted to scanner RAS+ before fitting so that the tensor and surface normals share a coordinate system. Mean kurtosis is computed directly from the DIPY fit. `DKT_params` uses DIPY's parameter layout. For readers using the separate raw tensor files, `DT_tensor`, `DKT_tensor` and the eigenvector image retain their existing MRtrix-compatible layout.
* **Directional diffusion.** For each masked voxel the closest inner-surface vertex supplies a unit normal n. The code computes normal diffusivity as nᵀDn, tangential diffusivity as (trace(D) − nᵀDn)/2, and the natural log of their ratio (tangential over normal).
* **Gradient.** The two features are mean kurtosis and the log-ratio. Valid voxels have finite kurtosis and finite, positive directional diffusivities. The features are standardized within a hemisphere. A one-component spectral embedding uses 30 nearest neighbors and seed 0. The gradient is oriented toward increasing mean kurtosis and rescaled to [0, 1]. Excluded voxels inside the mask are NaN.
* **Regions.** A two-component Gaussian mixture is fit to the gradient alone (10 initializations, seed 0). The component with higher mean kurtosis is labeled putatively axon-enriched, the other putatively dendrite-enriched. `axon_mask.nii.gz` and `dendrite_mask.nii.gz` are mutually exclusive binary masks. `regions.json` gives each component's voxel count, mean kurtosis, and the number of excluded mask voxels. The anatomical labels express an interpretation of the diffusion contrast.
* **Optional NODDI.** The release uses kwneuro 1.0.0 with AMICO and sets intrinsic parallel diffusivity to 0.00110 mm²/s. It saves standard unmodulated NDI and ODI. `regional_means.csv` reports both means and finite-voxel counts for each region and the input hippocampal mask. AMICO can take longer on first use while building its kernel cache. The older Python function `noddi.fit_noddi` remains available for callers of the dmipy implementation.
* **Optional tissue segmentation.** The preparation helper `preprocessing.create_tissue_segmentation` requests three DIPY HMRF foreground classes plus background and resamples discrete labels by nearest neighbor. Inspect tissue assignments before using them for a neighboring-tissue analysis.

## Verification

From an installed checkout, run `python -m unittest discover -s tests -v`. The integration test generates a rotated diffusion tensor and a known range of mean kurtoses, runs the DIPY workflow on right-handed and oblique left-handed grids, and checks the recovered diffusion values and the partition of the valid mask.

The public command implements the region-extraction method described in the manuscript. The paper also reports cohort analyses of anatomical depth discrimination, spatial nulls, neighboring tissue, and age groups. Those analyses are outside the scope of this command. The estimator, gradient sign, component naming, and NODDI map choice above specify the defaults used by this implementation.

### Preparing inputs with the original Python helpers

For users with a preprocessed DWI already globally aligned to the T1w anatomy, the repository also contains the original hemisphere cropping and local rigid-registration helpers. Supply the original config fields (`output`, `subject`, `dwi`, `bvals`, `bvecs`, and `hipp_crop_T1_{L,R}`, `hipp_volume_{L,R}`, `hipp_midthickness_{L,R}`, `hipp_inner_{L,R}`, `hipp_outer_{L,R}`). Use a fresh working directory. These helpers additionally require MRtrix `mrgrid` and ANTs (`antsRegistrationSyNQuick.sh`, `antsApplyTransforms`, and `ConvertTransformFile`) on PATH. Supply the ANTs bin directory via ANTs' usual `ANTSPATH` variable if needed.

```python
from hippocampus_dMRI import io_utils, preprocessing, registration
from hippocampus_dMRI.workflow import run

preprocessing.upsample_DWI(config)
preprocessing.create_mask(config)
preprocessing.create_layer_mask(config)
preprocessing.create_distance_volume(config)
registration.refine_mask(config)
for hemi in ("L", "R"):
    paths = io_utils.get_paths(config, hemi)
    run(paths["dwi_upsampled"], paths["bvals"], paths["bvecs"],
        paths["mask_refined"], paths["inner_refined"], f"results/hemi-{hemi}", noddi=True)
```

The synthetic regression test starts with aligned inputs. Inspect the alignment of the hippocampal mask and surface against the diffusion reference before extracting regions.
