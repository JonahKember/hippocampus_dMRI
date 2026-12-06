import nibabel as nib
import numpy as np
from sklearn.manifold import SpectralEmbedding
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import io_utils


def _aligned(path, reference):
    image = nib.load(path)
    if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-4):
        raise ValueError(f"Image grid differs from the hippocampal mask: {path}")
    return image.get_fdata()


def fit_gradient(paths):
    ref = nib.load(paths['mask_refined'])
    roi = np.rint(ref.get_fdata()) > 0
    normal = _aligned(paths['diffusion_normal'], ref)
    tangent = _aligned(paths['diffusion_tangential'], ref)
    mk = _aligned(paths['DKT_MK'], ref)
    valid = roi & np.isfinite(normal) & np.isfinite(tangent) & np.isfinite(mk) & (tangent > 0) & (normal > 0)
    ratio = np.full(ref.shape, np.nan)
    ratio[valid] = np.log(tangent[valid]) - np.log(normal[valid])
    features = np.column_stack((ratio[valid], mk[valid]))
    if len(features) <= 30 or len(np.unique(features, axis=0)) < 2:
        raise ValueError("The 30-neighbor embedding needs >30 valid voxels and distinct feature vectors.")
    scaled = StandardScaler().fit_transform(features)
    model = SpectralEmbedding(n_components=1, affinity='nearest_neighbors', n_neighbors=30, random_state=0)
    scores = model.fit_transform(scaled)
    # Choose a repeatable sign convention across hemispheres.
    if np.dot(scores[:, 0] - scores.mean(), scaled[:, 1]) < 0:
        scores *= -1
    out = np.zeros(ref.shape, dtype='float32')
    out[roi] = np.nan
    out[valid] = MinMaxScaler().fit_transform(scores)[:, 0]
    nib.save(nib.Nifti1Image(ratio.astype('float32'), ref.affine), paths['diffusion_log_ratio'])
    nib.save(nib.Nifti1Image(out, ref.affine), paths['spatial_gradient'])


def classify_regions(paths):
    """Assign voxel labels by a two-component GMM on one hemisphere's gradient."""
    ref = nib.load(paths['mask_refined'])
    roi = np.rint(ref.get_fdata()) > 0
    gradient = _aligned(paths['spatial_gradient'], ref)
    mk = _aligned(paths['DKT_MK'], ref)
    valid = roi & np.isfinite(gradient) & np.isfinite(mk)
    scores = gradient[valid, None]
    if np.unique(scores).size < 2:
        raise ValueError("Need two distinct finite gradient scores to fit the mixture.")
    model = GaussianMixture(n_components=2, n_init=10, random_state=0)
    labels = model.fit_predict(scores)
    counts = np.bincount(labels, minlength=2)
    if not model.converged_ or counts.min() == 0:
        raise ValueError("The mixture did not converge to two occupied components.")
    means = np.bincount(labels, weights=mk[valid], minlength=2) / counts
    if np.isclose(*means):
        raise ValueError("Component mean kurtoses are indistinguishable; cannot assign anatomical labels.")
    axon = int(np.argmax(means))
    result = {}
    for name, label in [('axon_mask', axon), ('dendrite_mask', 1 - axon)]:
        mask = np.zeros(ref.shape, dtype='uint8')
        mask[valid] = labels == label
        nib.save(nib.Nifti1Image(mask, ref.affine), paths[name])
        result[name] = {'voxels': int(counts[label]), 'mean_kurtosis': float(means[label])}
    result['excluded_roi_voxels'] = int((roi & ~valid).sum())
    return result


def get_spatial_gradient(config):
    for hemi in ['L', 'R']:
        fit_gradient(io_utils.get_paths(config, hemi))


def get_region_masks(config):
    for hemi in ['L', 'R']:
        classify_regions(io_utils.get_paths(config, hemi))
