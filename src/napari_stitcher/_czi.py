"""Lazy CZI tiles with separate acquisition channels and pixel samples."""

from collections import defaultdict
from dataclasses import dataclass
import logging
from uuid import uuid4

import dask.array as da
import numpy as np
import xarray as xr
from dask import delayed
from multiview_stitcher import czi_utils, msi_utils, spatial_image_utils

from . import _rgb, _utils
from ._cache import PIXELS

logger = logging.getLogger(__name__)
CACHE_TOKEN = 'napari_stitcher_czi_cache_token'


def _decode_zstd1(data, dtype, shape):
    from multiview_stitcher.czifile_patch import imagecodecs

    if imagecodecs is None:
        raise ImportError('Reading ZSTD1 CZI tiles requires imagecodecs.')
    if data[:1] == b'\x01':
        header_size, byte_planes = 1, False
    elif len(data) >= 3 and data[:2] == b'\x03\x01':
        header_size, byte_planes = 3, bool(data[2] & 1)
    else:
        raise ValueError('Invalid CZI ZSTD1 compression header.')
    dtype = np.dtype(dtype).base
    decoded = imagecodecs.zstd_decode(data[header_size:])
    expected_size = int(np.prod(shape)) * dtype.itemsize
    if len(decoded) != expected_size:
        raise ValueError(
            f'CZI ZSTD1 decoded byte count {len(decoded)} '
            f'does not match expected {expected_size}.')
    if byte_planes:
        if dtype.kind != 'u' or dtype.itemsize != 2:
            raise ValueError(
                'CZI ZSTD1 byte preprocessing requires '
                'unsigned 16-bit pixels.')
        packed = np.frombuffer(decoded, dtype='uint8')
        unpacked = np.empty(packed.size, dtype='uint8')
        half = packed.size // 2
        # ZSTD1 stores all low bytes followed by all high bytes.
        unpacked[::2] = packed[:half]
        unpacked[1::2] = packed[half:]
        decoded = unpacked
    image = np.frombuffer(decoded, dtype=dtype).reshape(shape)
    if shape[-1] == 3:
        image = image[..., ::-1]
    elif shape[-1] == 4:
        image = image[..., [2, 1, 0, 3]]
    return image


def _read_subblock(path, index, token=None, native=False):
    czi = czi_utils.open_czi(path)
    directory = (czi.subblock_directory if native
                 else czi.filtered_subblock_directory)
    entry = directory[index]

    def load():
        if entry.compression == 6:
            return _decode_zstd1(
                entry.data_segment().data(raw=True),
                entry.dtype, entry.stored_shape)
        return entry.data_segment().data(resize=False, order=1)

    if token is None:
        return load()
    position = getattr(entry, 'file_position', None)
    if position is None:
        position = (entry.axes, entry.shape, tuple(
            (d.dimension, d.start, d.size) for d in entry.dimension_entries))
    return PIXELS.get((token, 'subblock', position), load)


def _read_plane(path, index, slices=None, token=None):
    entry = czi_utils.open_czi(path).filtered_subblock_directory[index]
    image = _read_subblock(path, index, token)
    if entry.stored_shape != entry.shape:
        from scipy.ndimage import zoom

        image = zoom(
            image,
            zoom=[size / stored for size, stored
                  in zip(entry.shape, entry.stored_shape)],
            order=1)
    return image if slices is None else image[slices]


def _channel_names(path):
    metadata = czi_utils.open_czi(path).metadata(raw=False)
    entries = metadata['ImageDocument']['Metadata']['Information'][
        'Image']['Dimensions']['Channels']['Channel']
    if isinstance(entries, dict):
        entries = [entries]
    channels = []
    for index, entry in enumerate(entries):
        name = entry.get('Name')
        if not name:
            name = entry.get('Id') or f'Channel {index}'
            logger.warning(
                'CZI channel %d in %s has no Name; using %r.',
                index, path, name)
        channels.append(name)
    if len(set(channels)) != len(channels):
        channels = [
            f'{name} [{index}]' for index, name in enumerate(channels)]
    return channels


def read_tiles(path, scene_index=0):
    czi = czi_utils.open_czi(path)
    spacing = czi_utils.get_spacing_from_czi(path)
    channels = _channel_names(path)
    image_metadata = czi.metadata(raw=False)[
        'ImageDocument']['Metadata']['Information']['Image']
    component_bits = image_metadata.get('ComponentBitCount')
    if component_bits is not None:
        component_bits = int(component_bits)
    planes = defaultdict(list)
    sample_count = None
    token = uuid4().hex
    for index, entry in enumerate(czi.filtered_subblock_directory):
        if entry.stored_shape != entry.shape:
            continue
        positions = {d.dimension: d.start for d in entry.dimension_entries}
        if positions.get('S', 0) != scene_index:
            continue
        if 'M' not in positions:
            raise ValueError('CZI stitching requires mosaic tile indices (M).')
        samples = entry.shape[-1]
        if samples not in (1, 3, 4):
            raise ValueError(f'Unsupported CZI pixel sample count: {samples}.')
        if sample_count is not None and samples != sample_count:
            raise ValueError('Mixed CZI pixel types are not supported.')
        sample_count = samples
        slices, dims, shape, coords = [], [], [], {}
        for axis, size in zip(entry.axes, entry.shape):
            if axis == '0':
                if samples == 1:
                    slices.append(0)
                    continue
                dim = 'sample'
                coord = list('RGBA'[:samples])
            elif axis in 'TCZYX':
                dim = axis.lower()
                start = positions.get(axis, 0)
                coord = np.arange(start, start + size)
                if axis in 'ZYX':
                    coord = coord * spacing[dim]
            else:
                if size != 1:
                    raise ValueError(
                        f'Unsupported non-singleton CZI axis {axis!r}.')
                slices.append(0)
                continue
            slices.append(slice(None))
            dims.append(dim)
            shape.append(size)
            coords[dim] = coord
        data = da.from_delayed(
            delayed(_read_plane)(path, index, tuple(slices), token),
            shape=tuple(shape), dtype=np.dtype(entry.dtype).base)
        image = xr.DataArray(data, dims=dims, coords=coords)
        if 'c' not in image.dims:
            image = image.expand_dims(c=[0])
        planes[positions['M']].append(image)
    if not planes:
        raise ValueError(f'CZI scene {scene_index} contains no mosaic tiles.')

    tiles = {}
    for tile_index, tile_planes in sorted(planes.items()):
        tile = xr.combine_by_coords(
            [plane.rename(None) for plane in tile_planes],
            combine_attrs='drop')
        if tile.sizes.get('z') == 1:
            tile = tile.isel(z=0, drop=True)
        for channel_index in tile.coords['c'].values:
            if not 0 <= channel_index < len(channels):
                raise ValueError('CZI channel indices do not match metadata.')
            channel = str(channels[int(channel_index)])
            image = tile.sel(c=channel_index, drop=True)
            rgb = 'sample' in image.dims
            if rgb:
                image = image.rename(sample='c')
            sdims = [d for d in image.dims if d in ('z', 'y', 'x')]
            sim = spatial_image_utils.get_sim_from_array(
                image.data, dims=image.dims,
                scale={d: spacing[d] for d in sdims},
                translation={d: float(image.coords[d][0]) for d in sdims},
                c_coords=list(image.coords['c'].values) if rgb else [channel],
                t_coords=(image.coords['t'].values
                          if 't' in image.dims else None),
            )
            if component_bits is not None:
                if not 0 < component_bits <= sim.dtype.itemsize * 8:
                    raise ValueError('Invalid CZI component bit count.')
                sim.attrs[_rgb.COMPONENT_BITS] = component_bits
            msim = msi_utils.get_msim_from_sim(sim, scale_factors=[])
            _utils.set_msim_units(msim, {d: 'micrometer' for d in sdims})
            msim.attrs[CACHE_TOKEN] = token
            if rgb:
                _rgb.mark_rgb(msim, channel)
            tiles[f'tile_{tile_index:03d} :: {channel}'] = msim
    return tiles


@dataclass(frozen=True)
class _PreviewBlock:
    index: int
    axes: str
    start: tuple
    shape: tuple


def _read_preview_chunk(path, read_token, blocks, level, block_info=None):
    info = block_info[None]
    bounds = tuple(tuple(bounds) for bounds in info['array-location'])
    key = (read_token, 'preview', level, bounds)
    average = level == 1

    def load():
        output = np.zeros(info['chunk-shape'], dtype=info['dtype'])
        if average:
            total = np.zeros(
                output.shape, dtype=np.result_type(output.dtype, np.float32))
            count = np.zeros(output.shape, dtype='uint32')
        for block in blocks:
            lo = [max(a, c) for (a, _), c in zip(bounds, block.start)]
            hi = [min(b, c + n) for (_, b), c, n
                  in zip(bounds, block.start, block.shape)]
            if any(a >= b for a, b in zip(lo, hi)):
                continue
            data = _read_subblock(path, block.index, read_token, native=True)
            slices = tuple(slice(None) if d in 'TCZYX0' else 0
                           for d in block.axes)
            data = data[slices]
            axes = ''.join(d for d in block.axes if d in 'TCZYX0')
            data = data.transpose([axes.index(d) for d in 'TCZYX0'
                                   if d in axes]).reshape(block.shape)
            source = tuple(slice(a - c, b - c)
                           for a, b, c in zip(lo, hi, block.start))
            target = tuple(slice(a - c, b - c)
                           for a, b, (c, _) in zip(lo, hi, bounds))
            pixels = data[source]
            if average:
                valid = ~np.isnan(pixels)
                total[target] += np.where(valid, pixels, 0)
                count[target] += valid
            else:
                output[target] = pixels
        if average:
            np.divide(total, count, out=total, where=count > 0)
            output[:] = total
        return output

    return PIXELS.get(key, load)


def _covers_preview(blocks, shape):
    """Reject incomplete overview planes instead of displaying missing data."""
    for channel in range(shape[1]):
        for time in range(shape[0]):
            for z in range(shape[2]):
                rectangles = [
                    (max(0, b.start[3]), min(shape[3], b.start[3] + b.shape[3]),
                     max(0, b.start[4]), min(shape[4], b.start[4] + b.shape[4]))
                    for b in blocks
                    if all(start <= pos < start + size
                           for pos, start, size in zip(
                               (time, channel, z), b.start, b.shape))]
                edges = sorted({0, shape[3]} | {
                    y for r in rectangles for y in r[:2]})
                for y0, y1 in zip(edges, edges[1:]):
                    if y0 == y1:
                        continue
                    intervals = sorted((x0, x1) for a, b, x0, x1 in rectangles
                                       if a <= y0 and b >= y1)
                    end = 0
                    for x0, x1 in intervals:
                        if x0 > end:
                            return False
                        end = max(end, x1)
                    if end < shape[4]:
                        return False
    return True


def read_preview_levels(path, scene_index, tiles, properties):
    """Read stored mosaic overviews without expanding them to logical size."""
    czi = czi_utils.open_czi(path)
    if not hasattr(czi, 'subblock_directory'):
        return {}
    sims = [msi_utils.get_sim_from_msim(m) for m in tiles.values()]
    first = sims[0]
    channels = list(dict.fromkeys(_rgb.channel_name(m) for m in tiles.values()))
    channel_names = _channel_names(path)
    times = list(first.coords['t'].values)
    rgb = _rgb.is_rgb(next(iter(tiles.values())))
    samples = first.sizes['c'] if rgb else 1
    spatial_dims = spatial_image_utils.get_spatial_dims_from_sim(first)
    levels, rejected = defaultdict(list), set()
    for index, entry in enumerate(czi.subblock_directory):
        positions = {d.dimension: d.start for d in entry.dimension_entries}
        if positions.get('S', 0) != scene_index:
            continue
        sizes = dict(zip(entry.axes, entry.shape))
        stored = dict(zip(entry.axes, entry.stored_shape))
        factor = max(round(sizes[d] / stored[d]) for d in 'YX')
        if factor < 1:
            continue
        if factor == 1 and ('M' not in positions
                            or entry.shape != entry.stored_shape):
            continue
        if (any(abs(sizes[d] - factor * stored[d]) >= factor for d in 'YX')
                or any(sizes[d] != stored[d] for d in entry.axes
                       if d not in 'YX')):
            rejected.add(factor)
            continue
        channel = positions.get('C', 0)
        time = positions.get('T', 0)
        if (not 0 <= channel < len(channel_names)
                or channel_names[channel] not in channels or time not in times):
            rejected.add(factor)
            continue
        start = [times.index(time), channels.index(channel_names[channel])]
        valid = (stored['0'] == samples
                 and np.dtype(entry.dtype).base == first.dtype)
        for dim in 'zyx':
            if dim not in spatial_dims:
                start.append(0)
                valid &= stored.get(dim.upper(), 1) == 1
                continue
            step = factor if dim in 'yx' else 1
            offset = ((positions.get(dim.upper(), 0)
                       * properties['spacing'].get(dim, 1)
                       - properties['origin'].get(dim, 0))
                      / (properties['spacing'].get(dim, 1) * step))
            start.append(round(offset))
            valid &= abs(offset - round(offset)) < 1e-5
        shape = tuple(stored.get(d, 1) for d in 'TCZYX0')
        valid &= all(size == 1 for d, size in sizes.items()
                     if d not in 'TCZYX0')
        if not valid:
            rejected.add(factor)
            continue
        levels[factor].append(_PreviewBlock(
            index, entry.axes, tuple(start) + (0,), shape))

    arrays = {}
    token = next(iter(tiles.values())).attrs[CACHE_TOKEN]
    for factor in sorted(set(levels) | rejected):
        blocks = levels[factor]
        shape = (len(times), len(channels),
                 properties['shape'].get('z', 1),
                 *[int(np.ceil(properties['shape'][d] / factor))
                   for d in ('y', 'x')], samples)
        if (factor in rejected
                or (factor > 1 and not _covers_preview(blocks, shape))):
            logger.warning(
                'Skipping incomplete or unaligned CZI preview level %s; '
                'using source tiles for this resolution.', factor)
            continue
        chunks = da.core.normalize_chunks(
            (1, 1, 1, 256, 256, samples), shape=shape, dtype=first.dtype)
        data = da.map_blocks(
            _read_preview_chunk, path=path, read_token=token,
            blocks=tuple(blocks), level=factor,
            chunks=chunks, dtype=first.dtype,
            meta=np.empty((0,) * 6, dtype=first.dtype))
        # Canonical storage is TCZYXS; display uses [C][T][Z]YX[S].
        data = data.transpose(1, 0, 2, 3, 4, 5)
        keep = (len(channels) > 1, len(times) > 1, 'z' in spatial_dims,
                True, True, rgb)
        arrays[factor] = data[
            tuple(slice(None) if use else 0 for use in keep)]
    return arrays
