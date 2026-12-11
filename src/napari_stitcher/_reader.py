"""
This module is an example of a barebones numpy reader plugin for napari.

It implements the Reader specification, but your plugin may choose to
implement multiple readers or even other plugin contributions. see:
https://napari.org/stable/plugins/guides.html?#readers
"""

from multiview_stitcher import msi_utils, ngff_utils
import zarr
from multiview_stitcher.io import (
    read_mosaic_into_sims,
    get_number_of_scenes_in_mosaic,
    METADATA_TRANSFORM_KEY,
)

from pathlib import Path

from napari_stitcher import viewer_utils, _czi, _mosaic, _rgb, _utils


def napari_get_reader(path):
    """A basic implementation of a Reader contribution.

    Parameters
    ----------
    path : str or list of str
        Path to file, or list of paths.

    Returns
    -------
    function or None
        If the path is a recognized format, return a function that accepts the
        same path or list of paths, and returns a list of layer data tuples.
    """
    if isinstance(path, list):
        # reader plugins may be handed single path, or a list of paths.
        # if it is a list, it is assumed to be an image stack...
        # so we are only going to look at the first file.
        path = path[0]

    # if we know we cannot read the file, we immediately return None.
    # otherwise we return the *function* that can read ``path``.
    if path.endswith(".czi"):
        return read_mosaic
    elif (Path(path).is_dir() and path.rstrip("\\/").endswith(".ome.zarr")
          and _rgb.RGB_CHANNEL in zarr.open_group(path, mode='r').attrs):
        return read_rgb_ome_zarr
    else:
        return None


def read_rgb_ome_zarr(path):
    """Reopen Stitcher RGB exports without splitting their pixel samples."""
    paths = [path] if isinstance(path, str) else path
    layers = []
    for path in paths:
        attrs = zarr.open_group(path, mode='r').attrs
        msim = ngff_utils.read_msim_from_ome_zarr(path, array_backend='dask')
        order = attrs['napari_stitcher_sample_order']
        if order not in [list('RGB'), list('RGBA')]:
            raise ValueError(f'Unsupported RGB sample order: {order!r}.')
        sim = msi_utils.get_sim_from_msim(msim)
        if sim.sizes['c'] != len(order):
            raise ValueError('RGB sample count does not match stored sample order.')
        msim = msim.map_over_datasets(lambda ds: ds.assign_coords(c=order))
        units = {
            axis['name']: axis['unit']
            for axis in attrs['multiscales'][0]['axes'] if 'unit' in axis}
        _utils.set_msim_units(msim, units)
        if _rgb.COMPONENT_BITS in attrs:
            for key in msi_utils.get_sorted_scale_keys(msim):
                msim[key]['image'].attrs[_rgb.COMPONENT_BITS] = (
                    attrs[_rgb.COMPONENT_BITS])
        _rgb.mark_rgb(msim, attrs[_rgb.RGB_CHANNEL])
        data, kwargs, kind = _rgb.layer_tuple(msim, attrs[_rgb.RGB_CHANNEL])
        if _rgb.COMPONENT_BITS not in attrs and 'omero' in attrs:
            windows = [ch['window'] for ch in attrs['omero']['channels']]
            kwargs['contrast_limits'] = [
                min(w['start'] for w in windows),
                max(w['end'] for w in windows)]
        layers.append((data, kwargs, kind))
    return layers

def read_mosaic(path, scene_index=None, show_tiles=False):
    """
    Read a lazy mosaic preview, retaining independent source tiles in metadata.
    Set show_tiles=True to return individual tile layers instead.
    
    Take a path or list of paths and return a list of LayerData tuples.

    Readers are expected to return data as a list of tuples, where each tuple
    is (data, [add_kwargs, [layer_type]]), "add_kwargs" and "layer_type" are
    both optional.

    Parameters
    ----------
    path : str or list of str
        Path to file, or list of paths.

    Returns
    -------
    layer_data : list of tuples
        A list of LayerData tuples where each tuple in the list contains
        (data, metadata, layer_type), where data is a numpy array, metadata is
        a dict of keyword arguments for the corresponding viewer.add_* method
        in napari, and layer_type is a lower-case string naming the type of
        layer. Both "meta", and "layer_type" are optional. napari will
        default to layer_type=="image" if not provided
    """
    # handle both a string and a list of strings
    paths = [path] if isinstance(path, str) else path

    N_scenes = get_number_of_scenes_in_mosaic(paths[0])

    if N_scenes > 1 and scene_index is None:
        from magicgui.widgets import request_values

        scene_index = request_values(
            scene_index={
                "annotation": int,
                "label": "Which scene should be loaded?",
                "options": {"min": 0, "max": N_scenes - 1},
            },
        )["scene_index"]
    elif scene_index is None:
        scene_index = 0

    tiles = _czi.read_tiles(paths[0], scene_index=scene_index)
    if not show_tiles:
        mosaic = _mosaic.Mosaic(
            tiles, Path(paths[0]).stem,
            preview_source=(paths[0], scene_index))
        return [mosaic.layer_tuple()]
    msims = list(tiles.values())

    out_layers = viewer_utils.create_image_layer_tuples_from_msims(
        msims,
        transform_key=METADATA_TRANSFORM_KEY,
        contrast_limits=_rgb.image_contrast_limits(msims[0]),
        data_as_array=False)

    return out_layers


if __name__ == "__main__":

    from multiview_stitcher.sample_data import get_mosaic_sample_data_path

    filename = get_mosaic_sample_data_path()

    sims = read_mosaic_into_sims(filename)

    from multiview_stitcher import msi_utils

    msim = msi_utils.get_msim_from_sim(sims[0], scale_factors=[])

    msim_sel = msi_utils.multiscale_sel_coords(msim, {'c':'EGFP'})