"""Store RGB samples on the internal channel axis, never on spatial axes."""

import numpy as np
import xarray as xr
from multiview_stitcher import msi_utils, spatial_image_utils

from . import _utils

RGB_CHANNEL = 'napari_stitcher_rgb_channel'
AXES_KEY = 'napari_stitcher_axes'
COMPONENT_BITS = 'napari_stitcher_component_bits'


def channel_name(msim):
    sim = msi_utils.get_sim_from_msim(msim)
    if RGB_CHANNEL in sim.attrs:
        return sim.attrs[RGB_CHANNEL]
    return str(sim.coords['c'].values[0])


def is_rgb(msim):
    return RGB_CHANNEL in msi_utils.get_sim_from_msim(msim).attrs


def mark_rgb(msim, channel):
    for key in msi_utils.get_sorted_scale_keys(msim):
        msim[key]['image'].attrs[RGB_CHANNEL] = channel
    return msim


def contrast_limits(dtype):
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return [info.min, info.max]
    return [0., 1.]


def image_contrast_limits(msim):
    sim = msi_utils.get_sim_from_msim(msim)
    bits = sim.attrs.get(COMPONENT_BITS)
    if bits is not None and np.issubdtype(sim.dtype, np.unsignedinteger):
        return [0, (1 << bits) - 1]
    return contrast_limits(sim.dtype)


def registration_image(msim):
    """Derive luminance lazily; retain transforms on every resolution level."""
    if not is_rgb(msim):
        return msim
    channel = channel_name(msim)
    sims = []
    for key in msi_utils.get_sorted_scale_keys(msim):
        sim = msi_utils.get_sim_from_msim(msim, scale=key)
        weights = xr.DataArray(
            np.array([0.2126, 0.7152, 0.0722], dtype='float32'),
            dims=['c'], coords={'c': ['R', 'G', 'B']})
        scalar = (sim.sel(c=['R', 'G', 'B']).astype('float32')
                  * weights).sum('c').expand_dims(c=[channel])
        scalar = scalar.transpose(*sim.dims)
        scalar.attrs = {
            k: v for k, v in sim.attrs.items() if k != RGB_CHANNEL}
        sims.append(scalar)
    return msi_utils.get_msim_from_sims(sims)


def layer_tuple(msim, name, transform_key=None, multiscale=True):
    """Return a true RGB(A) layer, with sample-last lazy arrays."""
    sim = msi_utils.get_sim_from_msim(msim)
    sdims = spatial_image_utils.get_spatial_dims_from_sim(sim)
    arrays = []
    for key in msi_utils.get_sorted_scale_keys(msim):
        image = msi_utils.get_sim_from_msim(msim, scale=key)
        if image.sizes['t'] == 1:
            image = image.isel(t=0, drop=True)
        dims = [d for d in image.dims if d != 'c'] + ['c']
        arrays.append(image.transpose(*dims).data.rechunk({-1: -1}))
    spacing = spatial_image_utils.get_spacing_from_sim(sim)
    origin = spatial_image_utils.get_origin_from_sim(sim)
    kwargs = {
        'name': name, 'rgb': True, 'multiscale': multiscale,
        'scale': [spacing[d] for d in sdims],
        'translate': [origin[d] for d in sdims],
        'contrast_limits': image_contrast_limits(msim),
        'axis_labels': tuple(d for d in dims if d != 'c'),
        'units': _utils.get_sim_units(sim, [d for d in dims if d != 'c']),
        'gamma': 1., 'blending': 'translucent',
        'metadata': {
            RGB_CHANNEL: channel_name(msim),
            AXES_KEY: ''.join(d.upper() if d != 'c' else 'S' for d in dims),
        },
    }
    if transform_key is not None:
        affine = msi_utils.get_transform_from_msim(msim, transform_key)
        if 't' in affine.dims:
            affine = affine.isel(t=0)
        kwargs['affine'] = np.asarray(affine)
    return (arrays if multiscale else arrays[0], kwargs, 'image')
