"""
This module is an example of a barebones writer plugin for napari.

It implements the Writer specification.
see: https://napari.org/stable/plugins/guides.html?#writers

Replace code below according to your needs.
"""
from __future__ import annotations

import numpy as np
import xarray as xr
import dask.array as da
import tifffile

import warnings
from typing import TYPE_CHECKING, Any, List, Sequence, Tuple, Union

from multiview_stitcher import spatial_image_utils, io
from . import _rgb

if TYPE_CHECKING:
    DataType = Union[Any, Sequence[Any]]
    FullLayerData = Tuple[DataType, dict, str]


def write_single_image(path: str, data: Any, meta: dict) -> List[str]:
    """Writes a single image layer"""

    if meta.get('rgb', False):
        return _write_rgb(path, [(data, meta, 'image')])
    # implement your writer logic here ...

    # return path to any file(s) that were successfully written
    return [path]


def write_multiple(path: str, data: List[FullLayerData]) -> List[str]:
    """
    Writes zarr backed dask arrays containing fused images.
    Ignores transform_keys.
    FullLayerData: 3-tuple with (data, meta, layer_type)
    """

    # implement your writer logic here ...

    if not path.endswith('.tif'):
        raise ValueError('Only .tif file saving is supported.')

    if any(layer[1].get('rgb', False) for layer in data):
        if not all(layer[1].get('rgb', False) for layer in data):
            raise ValueError('Save RGB and scalar image layers separately.')
        return _write_rgb(path, data)

    sims = [d[0][0] for d in data]

    spacings = [spatial_image_utils.get_spacing_from_sim(sim, asarray=True) for sim in sims]
    origins = [spatial_image_utils.get_origin_from_sim(sim, asarray=True) for sim in sims]
    shapes = [spatial_image_utils.get_shape_from_sim(sim, asarray=True) for sim in sims]

    for isim in range(len(data)):
        if not np.allclose(spacings[isim], spacings[0]) or \
           not np.allclose(origins[isim], origins[0]) or \
           not np.allclose(shapes[isim], shapes[0]):
            raise ValueError('Image saving: Data of all layers must occupy the same space.')

    # suppress pandas future warning occuring within xarray.concat
    with warnings.catch_warnings():
        warnings.simplefilter(action='ignore', category=FutureWarning)
        sim_to_write = xr.concat([sim for sim in sims], dim='c')

    io.save_sim_as_tif(path, sim_to_write)

    # return path to any file(s) that were successfully written
    return [path]


def _write_rgb(path, layers):
    if not path.endswith(('.tif', '.tiff')):
        raise ValueError('RGB image saving supports .tif and .tiff files.')
    arrays = [
        da.asarray(data[0] if meta.get('multiscale', False) else data)
        for data, meta, _ in layers]
    reference = layers[0][1]
    axes = reference.get('metadata', {}).get(
        _rgb.AXES_KEY, 'TZYXS'[-arrays[0].ndim:])
    for array, (_, meta, _) in zip(arrays, layers):
        if (array.shape != arrays[0].shape or array.dtype != arrays[0].dtype
                or not np.allclose(meta['scale'], reference['scale'])
                or not np.allclose(meta['translate'], reference['translate'])):
            raise ValueError('RGB layers must have matching shapes, types and grids.')
        if array.shape[-1] not in (3, 4):
            raise ValueError('RGB images require three or four pixel samples.')
    data = arrays[0] if len(arrays) == 1 else da.stack(arrays)
    if len(arrays) > 1:
        if 'C' in axes:
            raise ValueError('Cannot stack RGB layers that already have a C axis.')
        axes = 'C' + axes

    def tiles():
        # Stream TIFF tiles instead of materializing a complete mosaic plane.
        for index in np.ndindex(data.shape[:-3]):
            for y in range(0, data.shape[-3], 256):
                for x in range(0, data.shape[-2], 256):
                    tile = np.asarray(data[index + (
                        slice(y, y + 256), slice(x, x + 256), slice(None))])
                    yield np.pad(tile, (
                        (0, 256 - tile.shape[0]),
                        (0, 256 - tile.shape[1]), (0, 0)))

    scale = reference['scale']
    metadata = {
        'axes': axes,
        'PhysicalSizeX': float(scale[-1]),
        'PhysicalSizeY': float(scale[-2]),
        'PhysicalSizeXUnit': '\u00b5m',
        'PhysicalSizeYUnit': '\u00b5m',
    }
    if 'Z' in axes:
        metadata.update(
            PhysicalSizeZ=float(scale[-3]), PhysicalSizeZUnit='\u00b5m')
    tifffile.imwrite(
        path, data=tiles(), shape=data.shape, dtype=data.dtype,
        tile=(256, 256), photometric='rgb', ome=True,
        bigtiff=data.nbytes >= 2**32 - 2**25,
        metadata=metadata,
    )
    return [path]
