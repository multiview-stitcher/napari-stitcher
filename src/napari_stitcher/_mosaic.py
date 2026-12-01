"""One lazy display graph backed by independent, editable source tiles."""

from dataclasses import dataclass, field

import dask.array as da
from dask.base import tokenize
import numpy as np
import xarray as xr
from multiview_stitcher import fusion, msi_utils, spatial_image_utils
from multiview_stitcher.io import METADATA_TRANSFORM_KEY

from . import _czi, _rgb, _utils

MOSAIC_KEY = 'napari_stitcher_mosaic'


@dataclass
class Mosaic:
    tiles: dict[str, xr.DataTree]
    name: str
    preview_source: tuple[str, int] | None = None
    _native_geometry: str = field(init=False, default='')
    _native_levels: dict | None = field(init=False, default=None)

    def __post_init__(self):
        if self.preview_source is not None:
            self._native_geometry = self._geometry()

    def _geometry(self):
        metadata = []
        for name, msim in self.tiles.items():
            sim = msi_utils.get_sim_from_msim(msim)
            metadata.append((
                name, sim.data.name, sim.dims, sim.shape,
                [sim.coords[d].values for d in sim.dims],
                msi_utils.get_transform_from_msim(
                    msim, METADATA_TRANSFORM_KEY).values))
        return tokenize(metadata)

    @property
    def channels(self):
        return list(dict.fromkeys(
            _rgb.channel_name(m) for m in self.tiles.values()))

    def display_tiles(self, transform_key):
        """Use original positions for timepoints not yet registered."""
        if transform_key == METADATA_TRANSFORM_KEY:
            return self.tiles
        tiles = {}
        for name, msim in self.tiles.items():
            transform = msi_utils.get_transform_from_msim(msim, transform_key)
            missing = transform.isnull().all(['x_in', 'x_out'])
            invalid = ~np.isfinite(transform).all(['x_in', 'x_out']) & ~missing
            if bool(invalid.any()):
                raise ValueError(f'Invalid tile transform for {name!r}.')
            if bool(missing.any()):
                original = msi_utils.get_transform_from_msim(
                    msim, METADATA_TRANSFORM_KEY)
                msim = msim.copy(deep=False)
                msi_utils.set_affine_transform(
                    msim, transform.where(~missing, original),
                    transform_key=transform_key)
            tiles[name] = msim
        return tiles

    def layer_tuple(self, transform_key=METADATA_TRANSFORM_KEY):
        tiles = self.display_tiles(transform_key)
        sims = [msi_utils.get_sim_from_msim(m) for m in tiles.values()]
        spacing = spatial_image_utils.get_spacing_from_sim(sims[0])
        rgb = _rgb.is_rgb(next(iter(self.tiles.values())))
        if any(_rgb.is_rgb(m) != rgb for m in self.tiles.values()):
            raise ValueError('A mosaic cannot mix scalar and RGB tiles.')
        arrays = []
        factor = 1
        finest_properties = None
        native_levels = {}
        while True:
            properties = fusion.process_output_stack_properties(
                sims,
                output_spacing={d: s * factor for d, s in spacing.items()},
                transform_key=transform_key)
            if any(not np.isfinite(size) or size <= 0
                   for size in properties['shape'].values()):
                raise ValueError('Mosaic preview has invalid spatial bounds.')
            if finest_properties is None:
                finest_properties = properties
                if (self.preview_source is not None
                        and transform_key == METADATA_TRANSFORM_KEY
                        and self._geometry() == self._native_geometry):
                    if self._native_levels is None:
                        self._native_levels = _czi.read_preview_levels(
                            *self.preview_source, self.tiles, properties)
                    native_levels = self._native_levels
            if factor in native_levels:
                data = native_levels[factor]
            elif (native_levels and max(native_levels) > 1
                  and factor > max(native_levels)):
                last = max(native_levels)
                step = factor // last
                image = native_levels[last]
                nonspatial = image.ndim - len(spacing) - int(rgb)
                slices = [slice(None)] * nonspatial
                slices += [slice(None, None, step) for _ in spacing]
                slices += [slice(None)] if rgb else []
                data = image[tuple(slices)]
            else:
                data = self._fuse_level(tiles, properties, transform_key, rgb)
            arrays.append(data)
            spatial_shape = (data.shape[-len(spacing) - 1:-1] if rgb
                             else data.shape[-len(spacing):])
            if max(spatial_shape) <= 256:
                break
            remaining = [level for level in native_levels if level > factor]
            factor = min(remaining) if remaining else factor * 2
        sdims = spatial_image_utils.get_spatial_dims_from_sim(sims[0])
        return arrays, {
            'name': self.name, 'rgb': rgb, 'multiscale': True,
            'scale': [spacing[d] for d in sdims],
            'translate': [finest_properties['origin'][d] for d in sdims],
            'contrast_limits': _rgb.image_contrast_limits(
                next(iter(tiles.values()))),
            'axis_labels': (
                (('channel',) if len(self.channels) > 1 else ())
                + (('time',) if sims[0].sizes['t'] > 1 else ())
                + tuple(sdims)),
            'gamma': 1., 'blending': 'translucent',
            'units': _utils.get_sim_units(
                sims[0],
                (['c'] if len(self.channels) > 1 else [])
                + (['t'] if sims[0].sizes['t'] > 1 else []) + sdims),
            'metadata': {
                MOSAIC_KEY: self,
                _rgb.AXES_KEY: (
                    ('C' if len(self.channels) > 1 else '')
                    + ('T' if sims[0].sizes['t'] > 1 else '')
                    + ''.join(d.upper() for d in sdims)
                    + ('S' if rgb else '')),
            },
        }, 'image'

    def _fuse_level(self, tiles, properties, transform_key, rgb):
        channel_arrays = []
        for channel in self.channels:
            images = [msi_utils.get_sim_from_msim(m) for m in tiles.values()
                      if _rgb.channel_name(m) == channel]
            image = fusion.fuse(
                images=images, transform_key=transform_key,
                output_stack_properties=properties,
                output_chunksize=256,
                fusion_func=fusion.simple_average_fusion)
            if image.sizes['t'] == 1:
                image = image.isel(t=0, drop=True)
            if rgb:
                dims = [d for d in image.dims if d != 'c'] + ['c']
                data = image.transpose(*dims).data.rechunk({-1: -1})
            else:
                data = image.isel(c=0, drop=True).data
            channel_arrays.append(data)
        return (channel_arrays[0] if len(channel_arrays) == 1
                else da.stack(channel_arrays, axis=0))
