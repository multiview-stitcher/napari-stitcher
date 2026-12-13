from itertools import product
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from threading import Lock
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import dask.array as da
import imagecodecs
import numpy as np
import pytest
import tifffile
import zarr
from multiview_stitcher import czi_utils, msi_utils, param_utils, ngff_utils
from multiview_stitcher import czifile_patch

from napari_stitcher import _czi, _mosaic, _reader, _rgb, viewer_utils
from napari_stitcher._cache import PixelCache


def fake_czi(monkeypatch, *, samples=3, channels=1, tiles=2, times=1,
             scenes=1, dtype='uint8', tile_size=8, zslices=1,
             channel_metadata=None):
    entries, reads = [], []
    dtype = np.dtype(dtype)
    if channel_metadata is None:
        channel_metadata = [
            {'Name': f'channel_{i}'} for i in range(channels)]
        if channels == 1:
            channel_metadata = channel_metadata[0]
    for scene, tile, channel, time, z in product(
            range(scenes), range(tiles), range(channels),
            range(times), range(zslices)):
        shape = (1, 1, 1, 1, tile_size, tile_size, samples)
        pixel = np.array([11, 77, 203, 255][:samples], dtype=dtype)
        data = np.broadcast_to(
            pixel + scene + channel + time + z, shape).copy()
        positions = [
            ('S', scene, 1), ('T', time, 1), ('C', channel, 1), ('Z', z, 1),
            ('Y', (tile // 5) * (tile_size * 3 // 4), tile_size),
            ('X', (tile % 5) * (tile_size * 3 // 4), tile_size),
            ('M', tile, 1),
        ]
        index = len(entries)

        def decode(data=data, index=index, **kwargs):
            reads.append(index)
            return data

        entries.append(SimpleNamespace(
            axes='STCZYX0', shape=shape, stored_shape=shape,
            compression=0,
            dtype=dtype.str if samples == 1
            else np.dtype((dtype, (samples,))),
            dimension_entries=[
                SimpleNamespace(dimension=d, start=s, size=n)
                for d, s, n in positions],
            data_segment=lambda decode=decode: SimpleNamespace(data=decode),
        ))
    monkeypatch.setattr(czi_utils, 'open_czi', lambda path: SimpleNamespace(
        filtered_subblock_directory=entries,
        subblock_directory=entries,
        metadata=lambda **kwargs: {
            'ImageDocument': {'Metadata': {'Information': {'Image': {
                'Dimensions': {'Channels': {
                    'Channel': channel_metadata}}}}}}}))
    monkeypatch.setattr(czi_utils, 'get_spacing_from_czi',
                        lambda path: {'z': 2., 'y': 0.5, 'x': 0.5})
    monkeypatch.setattr(_reader, 'get_number_of_scenes_in_mosaic',
                        lambda path: scenes)
    return reads


@pytest.mark.parametrize('samples', [1, 3])
@pytest.mark.parametrize('metadata,expected', [
    ({'Name': 'Brightfield', 'Id': 'Channel:1'}, ['Brightfield']),
    ({'Id': 'Channel:1', 'Fluor': 'TL Brightfield', 'PixelType': 'Bgr24'},
     ['Channel:1']),
    ({}, ['Channel 0']),
    ([{'Name': 'DAPI'}, {'Name': '', 'Id': 'Channel:2'},
      {'Name': None}], ['DAPI', 'Channel:2', 'Channel 2']),
    ([{'Name': 'Dye'}, {'Name': 'Dye'}], ['Dye [0]', 'Dye [1]']),
])
def test_czi_optional_channel_names(monkeypatch, samples, metadata, expected):
    reads = fake_czi(
        monkeypatch, samples=samples, channels=len(expected), tiles=1,
        channel_metadata=metadata)
    tiles = _czi.read_tiles('synthetic.czi')
    assert list(tiles) == [f'tile_000 :: {name}' for name in expected]
    assert not reads
    for name, msim in zip(expected, tiles.values()):
        sim = msi_utils.get_sim_from_msim(msim)
        assert list(sim.coords['c'].values) == (
            list('RGB') if samples == 3 else [name])
        assert _rgb.is_rgb(msim) == (samples == 3)


@pytest.mark.parametrize('samples', [1, 3])
def test_tile_outlines_stay_aligned_when_zooming(
        monkeypatch, make_napari_viewer, samples):
    from napari_stitcher import StitcherQWidget

    fake_pyramid(monkeypatch, samples=samples)
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('pyramid.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    widget.load_layers([preview])
    widget.show_tile_outlines.value = True
    outlines = widget._tile_outlines
    original = np.array(outlines.data)
    np.testing.assert_allclose(original.min(axis=(0, 1)), [0, 0])
    np.testing.assert_allclose(original.max(axis=(0, 1)), [256, 256])
    widget.show_chunk_grid.value = True
    grid = widget._chunk_grid
    grid_original = np.array(grid.data)
    assert viewer.layers.extent.units is not None
    widget._update_tile_outlines()
    widget._update_tile_outlines()
    assert widget._tile_outlines is outlines
    for zoom, level in [(0.01, 1), (10., 0), (0.1, 1)]:
        widget._camera.zoom = zoom
        preview.data_level = level
        widget._camera.center = (0, 100, 150)
        assert widget._tile_outlines is outlines
        np.testing.assert_array_equal(outlines.data, original)
        np.testing.assert_allclose(
            np.asarray(outlines.edge_width) * zoom, 1.5)
        assert widget._chunk_grid is grid
        np.testing.assert_array_equal(grid.data, grid_original)
        np.testing.assert_allclose(
            np.asarray(grid.edge_width) * zoom, 1.5)


def test_tile_outlines_remain_on_top(monkeypatch, make_napari_viewer):
    from napari_stitcher import StitcherQWidget

    fake_czi(monkeypatch)
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    widget.load_layers([preview])
    widget.show_tile_outlines.value = True
    outlines = widget._tile_outlines
    widget.show_chunk_grid.value = True
    assert viewer.layers[-1] is outlines
    extra = viewer.add_image(np.zeros((8, 8), dtype=np.uint8))
    assert viewer.layers[-1] is outlines
    assert viewer.layers.selection.active is extra
    viewer.layers.move(len(viewer.layers) - 1, 0)
    assert viewer.layers[-1] is outlines
    viewer.layers.reverse()
    assert viewer.layers[-1] is outlines
    widget.layers_selection.value = [widget.layers_selection.choices[0]]
    widget.edit_tiles.clicked()
    assert viewer.layers[-1] is outlines
    widget.cancel_tile_edits.clicked()
    widget.show_tile_outlines.value = False
    assert outlines not in viewer.layers
    widget.show_tile_outlines.value = True
    assert viewer.layers[-1] is widget._tile_outlines
    widget.close()
    viewer.layers.move(len(viewer.layers) - 1, 0)
    assert viewer.layers[0] is widget._tile_outlines


@pytest.mark.parametrize('samples', [1, 3])
@pytest.mark.parametrize('selection', ['tiles', 'cancel', 'empty'])
def test_edit_tile_positions_prompts_for_source_tiles(
        monkeypatch, make_napari_viewer, samples, selection):
    from magicgui import widgets
    from napari_stitcher import StitcherQWidget, _stitcher_widget

    fake_czi(monkeypatch, samples=samples, tiles=3, channels=2)
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    widget.load_layers([preview])
    widget.tile_editing_group.setChecked(True)
    preview_data = preview.data
    selected_names = list(widget.layers_selection.choices[::4])
    dialogs = []

    def choose_tiles(dialog):
        dialogs.append(dialog)
        selector = dialog['tiles']
        assert selector.choices == widget.layers_selection.choices
        assert not selector.value
        if selection == 'tiles':
            for index in (0, 4):
                selector.native.item(index).setSelected(True)
        return selection != 'cancel'

    monkeypatch.setattr(widgets.Dialog, 'exec', choose_tiles)
    with patch.object(_stitcher_widget.notifications, 'show_info') as notify:
        widget.edit_tiles.clicked()
        assert len(dialogs) == 1
        if selection == 'empty':
            notify.assert_called_once()
        else:
            notify.assert_not_called()

    if selection == 'tiles':
        assert widget.layers_selection.value == selected_names
        assert {layer.name for layer in widget._editing_layers} == {
            f'tile_{tile:03d} :: channel_{channel}'
            for tile in (0, 2) for channel in (0, 1)}
        assert not preview.visible
        widget.cancel_tile_edits.clicked()
    else:
        assert not widget.layers_selection.value
        assert widget._edit_snapshot is None
        assert widget.button_load_layers_all.enabled
    assert not widget._editing_layers
    assert len(viewer.layers) == 1
    assert preview.visible
    assert preview.data is preview_data


@pytest.mark.parametrize('action,moved', [
    ('apply', False), ('cancel', False), ('cancel', True)])
@pytest.mark.parametrize('registered', [False, True])
def test_selected_tile_editing_restores_preview_without_rebuilding(
        monkeypatch, make_napari_viewer, action, moved, registered):
    from napari_stitcher import StitcherQWidget, _stitcher_widget

    fake_czi(monkeypatch, tiles=3, channels=2)
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    widget.load_layers([preview])
    if registered:
        for msim in widget.msims.values():
            msi_utils.set_affine_transform(
                msim, param_utils.identity_transform(2, t_coords=[0]),
                transform_key='affine_registered')
        widget.visualization_type_rbuttons.enabled = True
        widget.visualization_type_rbuttons.value = _stitcher_widget.CHOICE_REGISTERED
    before = {name: msim.copy(deep=True) for name, msim in widget.msims.items()}
    preview_data = preview.data
    with patch.object(widget, '_refresh_mosaic') as refresh:
        widget.layers_selection.value = [widget.layers_selection.choices[0]]
        widget.edit_tiles.clicked()
        assert len(widget._editing_layers) == 2
        assert not widget.button_stitch.enabled
        if moved:
            layer = widget._editing_layers[0]
            layer.translate = np.asarray(layer.translate) + 2
        button = (widget.apply_tile_edits if action == 'apply'
                  else widget.cancel_tile_edits)
        button.clicked()
        refresh.assert_not_called()
    assert preview.data is preview_data
    assert preview.visible
    assert len(viewer.layers) == 1
    assert widget.button_load_layers_all.enabled
    assert not widget._editing_layers
    for name in before:
        assert widget.msims[name].identical(before[name])


@pytest.mark.parametrize('samples', [1, 3])
@pytest.mark.parametrize('apply', [False, True])
def test_registered_editing_preserves_each_timepoint(
        monkeypatch, make_napari_viewer, samples, apply):
    from napari_stitcher import StitcherQWidget, _stitcher_widget

    fake_czi(monkeypatch, samples=samples, tiles=1, times=3, channels=2)
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    widget.load_layers([preview])
    for msim in widget.msims.values():
        transform = param_utils.identity_transform(2, t_coords=[0, 1, 2])
        transform.loc[{'t': 1}][0, -1] = 10
        transform.loc[{'t': 2}][0, -1] = 20
        msi_utils.set_affine_transform(
            msim, transform, transform_key='affine_registered')
    widget.visualization_type_rbuttons.enabled = True
    widget.visualization_type_rbuttons.value = _stitcher_widget.CHOICE_REGISTERED
    viewer.dims.set_current_step(1, 1)  # channel, time, y, x
    widget.layers_selection.value = [widget.layers_selection.choices[0]]
    widget.edit_tiles.clicked()
    layer = widget._editing_layers[0]
    assert layer.affine.affine_matrix[-3, -1] == 10
    layer.translate = np.asarray(layer.translate) + [0, 0, 2]
    viewer.dims.set_current_step(1, 2)
    assert layer.affine.affine_matrix[-3, -1] == 20
    layer.translate = np.asarray(layer.translate) + [0, 0, 3]
    viewer.dims.set_current_step(1, 1)
    assert layer.affine.affine_matrix[-3, -1] == 10
    assert layer.affine.affine_matrix[-2, -1] == 2
    (widget.apply_tile_edits if apply else widget.cancel_tile_edits).clicked()
    for msim in widget.msims.values():
        transform = msi_utils.get_transform_from_msim(msim, 'affine_registered')
        np.testing.assert_allclose(transform.sel(t=0), np.eye(3))
        np.testing.assert_allclose(transform[:, 0, -1], [0, 10, 20])
        np.testing.assert_allclose(
            transform[:, 1, -1], [0, 2, 3] if apply else [0, 0, 0])


@pytest.mark.parametrize('component', ['rotate', 'shear'])
@pytest.mark.parametrize('registered', [False, True])
def test_editing_saves_complete_layer_transform(
        monkeypatch, make_napari_viewer, component, registered):
    from napari_stitcher import StitcherQWidget, _stitcher_widget

    fake_czi(monkeypatch, tiles=1)
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    widget.load_layers([preview])
    if registered:
        for msim in widget.msims.values():
            msi_utils.set_affine_transform(
                msim, param_utils.identity_transform(2, t_coords=[0]),
                transform_key='affine_registered')
        widget.visualization_type_rbuttons.enabled = True
        widget.visualization_type_rbuttons.value = _stitcher_widget.CHOICE_REGISTERED
    widget.layers_selection.value = [widget.layers_selection.choices[0]]
    widget.edit_tiles.clicked()
    layer = widget._editing_layers[0]
    setattr(layer, component, 30 if component == 'rotate' else [0.2])
    points = np.array([[0, 0], [1, 0], [0, 1], [3, 5]])
    expected = np.array([layer.data_to_world(point) for point in points])
    assert widget._edit_dirty
    widget.apply_tile_edits.clicked()
    msim = widget.msims[layer.name]
    _, kwargs, _ = viewer_utils.create_image_layer_tuples_from_msim(
        msim, transform_key=widget._mosaic_transform_key())[0]
    restored = viewer.add_image(layer.data, **kwargs)
    np.testing.assert_allclose(
        [restored.data_to_world(point) for point in points], expected)


@pytest.mark.parametrize('shutdown', ['close', 'delete', 'viewer', 'dock', 'remove'])
def test_shutdown_with_active_tile_edits(
        monkeypatch, make_napari_viewer, shutdown):
    from qtpy.QtCore import QCoreApplication, QEvent
    from napari_stitcher import StitcherQWidget, _stitcher_widget

    fake_czi(monkeypatch)
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    dock = viewer.window.add_dock_widget(widget)
    widget.load_layers([preview])
    for msim in widget.msims.values():
        msi_utils.set_affine_transform(
            msim, param_utils.identity_transform(2, t_coords=[0]),
            transform_key='affine_registered')
    widget.visualization_type_rbuttons.enabled = True
    widget.visualization_type_rbuttons.value = _stitcher_widget.CHOICE_REGISTERED
    widget.layers_selection.value = [widget.layers_selection.choices[0]]
    widget.edit_tiles.clicked()
    layer = widget._editing_layers[0]
    before = widget._edit_snapshot[layer.name].copy(deep=True)
    layer.translate = np.asarray(layer.translate) + 2
    assert not widget.msims[layer.name].identical(before)
    with patch.object(widget, '_refresh_mosaic') as refresh:
        if shutdown == 'close':
            widget.close()
            assert preview.visible
            assert len(viewer.layers) == 1
        elif shutdown == 'delete':
            widget.deleteLater()
        elif shutdown == 'dock':
            dock.title.hide_button.click()
            assert preview.visible
            assert len(viewer.layers) == 1
        elif shutdown == 'remove':
            dock.destroyOnClose()
            assert preview.visible
            assert len(viewer.layers) == 1
        else:
            viewer.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        refresh.assert_not_called()
    assert widget._callbacks_disconnected
    assert widget._edit_snapshot is None
    assert widget.msims[layer.name].identical(before)
    widget._disconnect_callbacks()
    if shutdown == 'dock':
        dock.show()
        assert not widget._callbacks_disconnected
        widget.layers_selection.value = [widget.layers_selection.choices[0]]
        widget.edit_tiles.clicked()
        assert widget._editing_layers
        widget.cancel_tile_edits.clicked()


def fake_pyramid(monkeypatch, *, samples=3, channels=1, times=1, zslices=1,
                 factor=2):
    reads = fake_czi(
        monkeypatch, samples=samples, channels=channels, times=times,
        zslices=zslices, tiles=1, tile_size=513, dtype='uint16')
    czi = czi_utils.open_czi('pyramid.czi')
    entries = list(czi.filtered_subblock_directory)
    expected = {}
    for channel, time, z in product(
            range(channels), range(times), range(zslices)):
        size = int(np.ceil(513 / factor))
        y, x, c = np.indices((size, size, samples))
        image = (1000 + y + 3 * x + 17 * c
                 + channel * 100 + time * 200 + z * 300).astype('uint16')
        expected[channel, time, z] = image if samples > 1 else image[..., 0]
        index = len(entries)

        def decode(image=image, index=index, **kwargs):
            assert kwargs['resize'] is False
            reads.append(index)
            return image.reshape((1, 1, 1, 1) + image.shape)

        entries.append(SimpleNamespace(
            axes='STCZYX0', shape=(1, 1, 1, 1, 513, 513, samples),
            stored_shape=(1, 1, 1, 1, size, size, samples),
            dtype=np.dtype((np.dtype('uint16'), (samples,))), compression=0,
            dimension_entries=[
                SimpleNamespace(dimension=d, start=s, size=n) for d, s, n in [
                    ('S', 0, 1), ('T', time, 1), ('C', channel, 1),
                    ('Z', z, 1), ('Y', 0, 513), ('X', 0, 513)]],
            data_segment=lambda decode=decode: SimpleNamespace(data=decode)))
    czi.subblock_directory = entries
    monkeypatch.setattr(czi_utils, 'open_czi', lambda path: czi)
    return czi, reads, expected


@pytest.mark.parametrize('samples,channels,times,zslices,factor', [
    (1, 1, 1, 1, 2), (3, 1, 1, 1, 2), (4, 1, 1, 1, 2),
    (3, 2, 2, 2, 2), (3, 1, 1, 1, 3)])
def test_native_preview_reads_stored_pixels_and_caches_chunks(
        monkeypatch, samples, channels, times, zslices, factor):
    czi, reads, expected = fake_pyramid(
        monkeypatch, samples=samples, channels=channels,
        times=times, zslices=zslices, factor=factor)
    arrays, kwargs, _ = _reader.read_mosaic('pyramid.czi')[0]
    assert not reads
    mosaic = kwargs['metadata'][_mosaic.MOSAIC_KEY]
    assert all(len(m) == 1 for m in mosaic.tiles.values())
    with patch.object(_czi, '_read_subblock',
                      wraps=_czi._read_subblock) as read:
        for channel, time, z in expected:
            select = ((channel,) if channels > 1 else ())
            select += (time,) if times > 1 else ()
            select += (z,) if zslices > 1 else ()
            actual = arrays[1][select].compute(scheduler='threads')
            np.testing.assert_array_equal(actual, expected[channel, time, z])
        first_reads = read.call_count
        arrays[1].compute(scheduler='threads')
        assert read.call_count == first_reads
    assert min(reads) >= len(czi.filtered_subblock_directory)
    assert len(reads) == channels * times * zslices
    if samples > 1:
        assert arrays[0].shape[-1] == samples
    if factor == 2:
        spatial_ndim = 3 if zslices > 1 else 2
        np.testing.assert_array_equal(
            arrays[2].compute(), arrays[1][
                (slice(None),) * (
                    arrays[1].ndim - spatial_ndim - int(samples > 1))
                + (slice(None, None, 2),) * spatial_ndim
                + ((slice(None),) if samples > 1 else ())].compute())
    base = msi_utils.get_sim_from_msim(next(iter(mosaic.tiles.values())))
    assert base.sizes['y'] == 513
    np.testing.assert_array_equal(
        base.isel(t=0).data.compute().reshape(samples, -1)[:, 0],
        np.array([11, 77, 203, 255][:samples]))


@pytest.mark.parametrize('change', ['registered', 'original', 'coordinates'])
def test_native_preview_is_not_reused_after_geometry_changes(
        monkeypatch, change):
    _, reads, _ = fake_pyramid(monkeypatch)
    arrays, kwargs, _ = _reader.read_mosaic('pyramid.czi')[0]
    mosaic = kwargs['metadata'][_mosaic.MOSAIC_KEY]
    msim = next(iter(mosaic.tiles.values()))
    key = 'affine_registered' if change == 'registered' else 'affine_metadata'
    if change == 'coordinates':
        msim['scale0'] = msim['scale0'].to_dataset().assign_coords(
            x=msim['scale0'].coords['x'] + 10)
    else:
        transform = param_utils.identity_transform(2, t_coords=[0])
        transform[..., 0, -1] = 2.
        msi_utils.set_affine_transform(msim, transform, transform_key=key)
    changed, _, _ = mosaic.layer_tuple(key)
    pixel = changed[1][:2, :2].compute()[0, 0]
    np.testing.assert_array_equal(pixel, [11, 77, 203])
    assert reads == [0]
    assert changed[1].name != arrays[1].name


def test_incomplete_native_level_falls_back_to_originals(monkeypatch, caplog):
    czi, reads, _ = fake_pyramid(monkeypatch, channels=2)
    czi.subblock_directory.pop()
    arrays, _, _ = _reader.read_mosaic('pyramid.czi')[0]
    assert 'incomplete or unaligned' in caplog.text
    assert not reads
    np.testing.assert_array_equal(arrays[1][0, 0, 0].compute(), [11, 77, 203])
    assert reads == [0]


def test_native_preview_culls_nonintersecting_blocks_and_reassembles_edges(
        monkeypatch):
    czi, reads, expected = fake_pyramid(monkeypatch)
    original = czi.subblock_directory.pop()
    full = expected[0, 0, 0]
    for column, (start, end) in enumerate(((0, 256), (256, 257))):
        image = full[:, start:end]
        index = column + 1

        def decode(image=image, index=index, **kwargs):
            reads.append(index)
            return image.reshape((1, 1, 1, 1) + image.shape)

        positions = [
            SimpleNamespace(dimension=d.dimension,
                            start=start * 2 if d.dimension == 'X' else d.start,
                            size=(min(513, end * 2) - start * 2
                                  if d.dimension == 'X' else d.size))
            for d in original.dimension_entries]
        shape = (1, 1, 1, 1, 513, min(513, end * 2) - start * 2, 3)
        czi.subblock_directory.append(SimpleNamespace(
            axes=original.axes, shape=shape,
            stored_shape=(1, 1, 1, 1) + image.shape,
            dtype=original.dtype, compression=0, dimension_entries=positions,
            data_segment=lambda decode=decode: SimpleNamespace(data=decode)))
    arrays, _, _ = _reader.read_mosaic('pyramid.czi')[0]
    np.testing.assert_array_equal(arrays[1][:10, :10].compute(), full[:10, :10])
    assert reads == [1]
    np.testing.assert_array_equal(arrays[1].compute(), full)
    assert sorted(reads) == [1, 2]


def test_full_resolution_decoding_is_cached_across_preview_requests(monkeypatch):
    reads = fake_czi(monkeypatch, tiles=1, tile_size=512)
    arrays, _, _ = _reader.read_mosaic('cache.czi')[0]
    arrays[0][:2, :2].compute()
    arrays[0][300:302, 300:302].compute()
    arrays[1][:2, :2].compute()
    assert reads == [0]


def test_native_preview_single_nonzero_z_plane(monkeypatch):
    czi, reads, expected = fake_pyramid(monkeypatch)
    for entry in czi.subblock_directory:
        for dim in entry.dimension_entries:
            if dim.dimension == 'Z':
                dim.start = 7
    arrays, _, _ = _reader.read_mosaic('pyramid.czi')[0]
    np.testing.assert_array_equal(arrays[1].compute(), expected[0, 0, 0])
    assert reads == [1]
    np.testing.assert_array_equal(arrays[0][:1, :1].compute()[0, 0],
                                  np.array([11, 77, 203]) + 0)


def test_original_preview_matches_fusion_in_tile_overlaps(monkeypatch):
    fake_czi(monkeypatch, tiles=2, tile_size=512)
    czi = czi_utils.open_czi('overlap.czi')
    entry = czi.filtered_subblock_directory[1]
    original = entry.data_segment().data
    entry.data_segment = lambda: SimpleNamespace(
        data=lambda **kwargs: original(**kwargs) + 10)
    arrays, kwargs, _ = _reader.read_mosaic('overlap.czi')[0]
    tiles = kwargs['metadata'][_mosaic.MOSAIC_KEY].tiles
    reference, _, _ = _mosaic.Mosaic(tiles, 'reference').layer_tuple()
    region = (slice(10, 12), slice(380, 520))
    np.testing.assert_array_equal(
        arrays[0][region].compute(), reference[0][region].compute())


def test_pixel_cache_bounds_lru_and_oversized_values():
    cache = PixelCache(12)
    calls = []

    def get(key, size=6):
        def load():
            calls.append(key)
            return np.zeros(size, dtype='uint8')
        return cache.get(key, load)

    get('a')
    get('b')
    assert not get('a').flags.writeable
    get('c')
    get('b')
    assert calls == ['a', 'b', 'c', 'b']
    assert cache.nbytes == 12
    get('large', 13)
    get('large', 13)
    assert calls[-2:] == ['large', 'large']
    assert cache.nbytes == 12


def test_pixel_cache_shares_concurrent_reads_and_retries_errors():
    cache = PixelCache(12)
    started, release = Event(), Event()
    calls = []

    def load():
        calls.append(1)
        started.set()
        assert release.wait(5)
        return np.ones(6, dtype='uint8')

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(cache.get, 'block', load)
        assert started.wait(5)
        second = pool.submit(cache.get, 'block', load)
        release.set()
        assert first.result() is second.result()
    assert calls == [1]
    with pytest.raises(ValueError, match='bad data'):
        cache.get('error', lambda: (_ for _ in ()).throw(ValueError('bad data')))
    np.testing.assert_array_equal(
        cache.get('error', lambda: np.ones(1)), [1])


@pytest.mark.parametrize('samples,dtype', [
    (1, 'uint8'), (3, 'uint8'), (3, 'uint16'), (4, 'uint8')])
def test_czi_keeps_samples_channels_and_scene_lazily(
        monkeypatch, samples, dtype):
    reads = fake_czi(monkeypatch, samples=samples, dtype=dtype,
                     channels=2, scenes=2, times=2)
    tiles = _czi.read_tiles('synthetic.czi', scene_index=1)
    assert len(tiles) == 4
    assert not reads
    for name, msim in tiles.items():
        sim = msi_utils.get_sim_from_msim(msim)
        assert isinstance(sim.data, da.Array)
        assert sim.sizes['c'] == samples
        assert sim.sizes['t'] == 2
        assert sim.dtype == np.dtype(dtype)
        channel = int(name[-1])
        image = sim.isel(t=1).compute()
        expected = (np.array([11, 77, 203, 255][:samples], dtype=dtype)
                    + 2 + channel)
        np.testing.assert_array_equal(image[:, 0, 0], expected)
        assert _rgb.is_rgb(msim) == (samples > 1)


@pytest.mark.parametrize('samples,dtype,preprocess', [
    (1, 'uint16', True),
    (3, 'uint16', True),
    (3, 'uint16', False),
    (3, 'uint8', False),
])
def test_zstd1_czi_reads_real_compressed_byte_planes_lazily(
        monkeypatch, samples, dtype, preprocess):
    y, x, c = np.indices((8, 10, samples))
    expected = ((y * 137 + x * 271 + c * 701) % 60000).astype(dtype)
    stored = expected[..., ::-1] if samples == 3 else expected
    raw = np.ascontiguousarray(stored).view('uint8').reshape(-1)
    if preprocess:
        raw = np.concatenate([raw[::2], raw[1::2]])
    header = b'\x03\x01\x01' if preprocess else b'\x01'
    compressed = header + imagecodecs.zstd_encode(raw)
    shape = (1, 1, 8, 10, samples)
    entry = SimpleNamespace(
        axes='SCYX0', shape=shape, stored_shape=shape, compression=6,
        dtype=np.dtype((np.dtype(dtype), (samples,))),
        dimension_entries=[
            SimpleNamespace(dimension=d, start=0, size=n) for d, n in [
                ('S', 1), ('C', 1), ('Y', 8), ('X', 10), ('M', 1)]])
    stream = BytesIO(compressed)
    segment = SimpleNamespace(
        directory_entry=entry, _fh=SimpleNamespace(
            lock=Lock(), seek=stream.seek, read=stream.read), data_offset=0,
        data_size=len(compressed))
    segment.data = MethodType(czifile_patch.data, segment)
    entry.data_segment = lambda: segment
    monkeypatch.setattr(czi_utils, 'open_czi', lambda path: SimpleNamespace(
        filtered_subblock_directory=[entry],
        metadata=lambda **kwargs: {
            'ImageDocument': {'Metadata': {'Information': {'Image': {
                'ComponentBitCount': 14 if dtype == 'uint16' else 8,
                'Dimensions': {'Channels': {
                    'Channel': {'Name': 'Bright'}}}}}}}}))
    monkeypatch.setattr(czi_utils, 'get_spacing_from_czi',
                        lambda path: {'y': .5, 'x': .5})
    with patch.object(_czi, '_decode_zstd1',
                      wraps=_czi._decode_zstd1) as decode:
        tiles = _czi.read_tiles('compressed.czi')
        decode.assert_not_called()
        sim = msi_utils.get_sim_from_msim(next(iter(tiles.values())))
        actual = sim.isel(t=0).transpose('y', 'x', 'c').compute()
        np.testing.assert_array_equal(actual, expected)
        decode.assert_called_once()
        assert _rgb.image_contrast_limits(next(iter(tiles.values()))) == [
            0, 16383 if dtype == 'uint16' else 255]


@pytest.mark.parametrize(
    'header', [b'', b'\x03', b'\x03\x01', b'\x02\x00\x00'])
def test_zstd1_rejects_malformed_headers(header):
    with pytest.raises(ValueError, match='compression header'):
        _czi._decode_zstd1(header, 'uint16', (2, 2, 1))


def test_zstd1_rejects_incorrect_decoded_size():
    compressed = b'\x01' + imagecodecs.zstd_encode(b'\x00' * 4)
    with pytest.raises(ValueError, match='decoded byte count'):
        _czi._decode_zstd1(compressed, 'uint16', (2, 2, 1))


def test_reader_25_tiles_one_lazy_rgb_preview(monkeypatch):
    reads = fake_czi(monkeypatch, tiles=25, tile_size=512)
    layers = _reader.read_mosaic('synthetic.czi')
    assert len(layers) == 1
    data, kwargs, _ = layers[0]
    assert kwargs['rgb'] is True
    assert len(kwargs['metadata'][_mosaic.MOSAIC_KEY].tiles) == 25
    assert all(isinstance(level, da.Array) for level in data)
    assert data[0].shape[-1] == 3
    assert reads == []
    np.testing.assert_array_equal(
        data[0][:2, :2].compute()[0, 0], [11, 77, 203])
    # A corner request must not decode the other 24 source tiles.
    assert set(reads) == {0}


def test_reader_respects_explicit_scene(monkeypatch):
    fake_czi(monkeypatch, scenes=2, tiles=1)
    data, _, _ = _reader.read_mosaic('synthetic.czi', scene_index=1)[0]
    np.testing.assert_array_equal(data[0].compute()[0, 0], [12, 78, 204])


@pytest.mark.parametrize('samples', [1, 3])
def test_individual_tile_reader_does_not_scan_pixels(monkeypatch, samples):
    reads = fake_czi(monkeypatch, samples=samples, tiles=25)
    layers = _reader.read_mosaic('synthetic.czi', show_tiles=True)
    assert len(layers) == 25
    assert reads == []


def test_registration_uses_luminance_not_one_sample(monkeypatch):
    reads = fake_czi(monkeypatch, tiles=1)
    msim = next(iter(_czi.read_tiles('synthetic.czi').values()))
    scalar = _rgb.registration_image(msim)
    assert not reads
    sim = msi_utils.get_sim_from_msim(scalar)
    assert list(sim.coords['c'].values) == ['channel_0']
    assert not _rgb.is_rgb(scalar)
    np.testing.assert_allclose(
        sim.compute(), 11 * .2126 + 77 * .7152 + 203 * .0722)
    assert msi_utils.get_sim_from_msim(msim).sizes['c'] == 3


@pytest.mark.parametrize('samples', [1, 3])
def test_czi_keeps_z_slices_lazy(monkeypatch, samples):
    reads = fake_czi(monkeypatch, samples=samples, tiles=1, zslices=3)
    msim = next(iter(_czi.read_tiles('synthetic.czi').values()))
    sim = msi_utils.get_sim_from_msim(msim)
    assert sim.dims == ('t', 'c', 'z', 'y', 'x')
    assert sim.sizes['z'] == 3
    assert reads == []
    np.testing.assert_array_equal(
        sim.isel(t=0, z=2).compute()[:, 0, 0],
        np.array([11, 77, 203][:samples], 'uint8') + 2)
    assert reads == [2]


@pytest.mark.parametrize('multiscale', [False, True])
def test_external_rgb_layer_roundtrip(make_napari_viewer, multiscale):
    viewer = make_napari_viewer()
    rgb = da.full((8, 10, 3), 123, chunks=(4, 5, 3), dtype='uint8')
    data = [rgb, rgb[::2, ::2]] if multiscale else rgb
    layer = viewer.add_image(data, rgb=True, multiscale=multiscale,
                             scale=(2, 3), translate=(4, 5),
                             contrast_limits=(0, 255))
    msim = viewer_utils.image_layer_to_msim(layer, viewer)
    sim = msi_utils.get_sim_from_msim(msim)
    assert sim.dims == ('t', 'c', 'y', 'x')
    assert sim.shape == (1, 3, 8, 10)
    assert _rgb.is_rgb(msim)
    out, kwargs, _ = _rgb.layer_tuple(msim, 'roundtrip', multiscale=multiscale)
    assert kwargs['rgb']
    np.testing.assert_array_equal((out[0] if multiscale else out).compute(),
                                  rgb.compute())
    assert kwargs['scale'] == [2, 3]
    assert kwargs['translate'] == [4, 5]


def test_mosaic_widget_internal_tiles_and_editing(
        monkeypatch, make_napari_viewer):
    from napari_stitcher import StitcherQWidget

    fake_czi(monkeypatch, tiles=25)
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    widget.load_layers([preview])
    assert len(viewer.layers) == 1
    assert len(widget.msims) == 25
    assert list(widget.reg_ch_picker.choices) == ['channel_0']
    widget.show_tile_outlines.value = True
    assert len(viewer.layers) == 2
    assert len(widget._tile_outlines.data) == 25 * 4
    widget.layers_selection.value = list(widget.layers_selection.choices)
    widget.edit_tiles.clicked()
    assert len(widget.input_layers) == 25
    assert not preview.visible
    layer = widget.input_layers[0]
    affine = np.eye(3)
    affine[0, -1] = 2.
    layer.affine = affine
    widget.apply_tile_edits.clicked()
    assert preview.visible
    assert len(viewer.layers) == 2
    np.testing.assert_allclose(
        msi_utils.get_transform_from_msim(
            widget.msims[layer.name], 'affine_metadata')[..., 0, -1], 2.)
    widget.show_tile_outlines.value = False
    assert len(viewer.layers) == 1
    widget.show_chunk_grid.value = True
    assert len(viewer.layers) == 2
    chunks = preview.data[0].chunks[-2:]
    assert len(widget._chunk_grid.data) == sum(len(c) + 1 for c in chunks)
    widget.show_chunk_grid.value = False
    assert len(viewer.layers) == 1


@pytest.mark.parametrize('precompute', [False, True])
def test_widget_register_and_fuse_all_rgb_samples(
        monkeypatch, make_napari_viewer, tmp_path, precompute):
    from napari_stitcher import StitcherQWidget, _stitcher_widget

    fake_czi(monkeypatch, tiles=2, channels=2, dtype='uint16')
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    widget.load_layers([preview])
    for msim in widget.msims.values():
        msim['scale0']['image'].attrs[_rgb.COMPONENT_BITS] = 14
    widget.precompute_fusion.value = precompute
    widget.precompute_fusion_path.value = tmp_path
    widget.precompute_fusion_n_jobs.value = 1

    def register(images, **kwargs):
        assert len(images) == 2
        for image in images:
            sim = msi_utils.get_sim_from_msim(image)
            assert sim.sizes['c'] == 1
            assert not _rgb.is_rgb(image)
        return [
            param_utils.identity_transform(2, t_coords=[0]) for _ in images]

    with patch.object(
            _stitcher_widget.registration, 'register', side_effect=register):
        widget.run_registration()
    assert len(viewer.layers) == 1
    widget.run_fusion()
    assert len(widget.fused_layers) == 2
    assert viewer.layers.extent.units is not None
    for i, layer in enumerate(widget.fused_layers):
        assert layer.rgb
        assert tuple(map(str, layer.units)) == ('micrometer', 'micrometer')
        data = layer.data[0] if layer.multiscale else layer.data
        np.testing.assert_array_equal(
            da.asarray(data).compute()[1, 1], np.array([11, 77, 203]) + i)
    if precompute:
        paths = list(tmp_path.glob('fusion_*/*.ome.zarr'))
        assert len(paths) == 2
        for path in paths:
            reopened = viewer.open(str(path), plugin='napari-stitcher')
            assert len(reopened) == 1
            assert reopened[0].rgb
            assert reopened[0].contrast_limits == [0, 16383]
        assert viewer.layers.extent.units is not None


@pytest.mark.parametrize('samples,times,zslices,bits', [
    (3, 1, 1, None), (4, 1, 1, 14), (3, 2, 2, 14)])
def test_reopen_rgb_ome_zarr(
        monkeypatch, tmp_path, make_napari_viewer,
        samples, times, zslices, bits):
    fake_czi(monkeypatch, tiles=1, samples=samples, times=times,
             zslices=zslices, dtype='uint16')
    msim = next(iter(_czi.read_tiles('synthetic.czi').values()))
    sim = msi_utils.get_sim_from_msim(msim)
    path = str(tmp_path / 'rgb.ome.zarr')
    ngff_utils.write_sim_to_ome_zarr(
        sim.chunk({'c': 1}), path, overwrite=False, show_progressbar=False)
    root = zarr.open_group(path, mode='a')
    assert _reader.napari_get_reader(path) is None
    root.attrs.update({
        _rgb.RGB_CHANNEL: 'Bright',
        'napari_stitcher_sample_order': list('RGBA'[:samples]),
    })
    if bits is not None:
        root.attrs[_rgb.COMPONENT_BITS] = bits

    viewer = make_napari_viewer()
    preview_data, preview_kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    viewer.add_image(preview_data, **preview_kwargs)
    assert _reader.napari_get_reader([path]) is _reader.read_rgb_ome_zarr
    layers = viewer.open(path, plugin='napari-stitcher')
    assert len(layers) == 1
    layer = layers[0]
    assert layer.name == 'Bright'
    assert layer.rgb and layer.multiscale
    assert all(isinstance(level, da.Array) for level in layer.data)
    expected = sim.isel(t=0, drop=True) if times == 1 else sim
    expected = expected.transpose(
        *[d for d in expected.dims if d != 'c'], 'c')
    np.testing.assert_array_equal(layer.data[0].compute(), expected.data.compute())
    np.testing.assert_allclose(layer.scale[-2:], [0.5, 0.5])
    assert tuple(map(str, layer.units[-2:])) == ('micrometer', 'micrometer')
    assert viewer.layers.extent.units is not None
    restored = viewer_utils.image_layer_to_msim(layer, viewer)
    _, restored_kwargs, _ = _rgb.layer_tuple(restored, 'roundtrip')
    assert restored_kwargs['units'] == tuple(map(str, layer.units))
    if bits is not None:
        assert layer.contrast_limits == [0, (1 << bits) - 1]


def test_reopen_rgb_ome_zarr_rejects_mismatched_samples(monkeypatch, tmp_path):
    fake_czi(monkeypatch, tiles=1)
    msim = next(iter(_czi.read_tiles('synthetic.czi').values()))
    path = str(tmp_path / 'invalid.ome.zarr')
    ngff_utils.write_sim_to_ome_zarr(
        msi_utils.get_sim_from_msim(msim), path, show_progressbar=False)
    zarr.open_group(path, mode='a').attrs.update({
        _rgb.RGB_CHANNEL: 'Bright',
        'napari_stitcher_sample_order': list('RGBA'),
    })
    with pytest.raises(ValueError, match='sample count'):
        _reader.read_rgb_ome_zarr(path)


@pytest.mark.parametrize('samples,channels,times,zslices', [
    (3, 1, 1, 1), (3, 2, 1, 1), (4, 1, 1, 1), (3, 1, 2, 2)])
def test_rgb_tiff_export_preserves_photometric_and_samples(
        monkeypatch, tmp_path, samples, channels, times, zslices):
    from napari_stitcher import _writer

    fake_czi(monkeypatch, samples=samples, channels=channels, tiles=1,
             times=times, zslices=zslices)
    layers = [
        _rgb.layer_tuple(msim, name)
        for name, msim in _czi.read_tiles('synthetic.czi').items()]
    path = str(tmp_path / 'rgb.ome.tif')
    assert _writer.write_multiple(path, layers) == [path]
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].photometric == tifffile.PHOTOMETRIC.RGB
        assert tif.pages[0].samplesperpixel == samples
        assert tif.series[0].axes == (
            ('C' if channels > 1 else '') + ('T' if times > 1 else '')
            + ('Z' if zslices > 1 else '') + 'YXS')
        data = tif.asarray()
        if channels == 1:
            data = data[None]
        for i in range(channels):
            np.testing.assert_array_equal(
                data[(i,) + (0,) * (data.ndim - 2)],
                np.array([11, 77, 203, 255][:samples], 'uint8') + i)


def test_rgb_registration_real_phase_correlation(make_napari_viewer):
    from napari_stitcher import StitcherQWidget

    viewer = make_napari_viewer()
    rng = np.random.default_rng(42)
    gray = rng.integers(10, 240, size=(64, 96), dtype='uint8')
    rgb = np.stack([gray, 255 - gray, gray // 2], axis=-1)
    viewer.add_image(da.from_array(rgb[:, :64]), rgb=True,
                     name='left', contrast_limits=(0, 255))
    viewer.add_image(da.from_array(rgb[:, 32:]), rgb=True,
                     name='right', translate=(0, 30), contrast_limits=(0, 255))
    widget = StitcherQWidget(viewer)
    widget.load_layers_all()
    widget.precompute_fusion.value = False
    widget.run_registration()
    widget.run_fusion()
    layer = widget.fused_layers[0]
    assert layer.rgb
    assert not layer.multiscale
    np.testing.assert_allclose(
        da.asarray(layer.data).compute()[10:20, 10:20],
        rgb[10:20, 10:20], atol=1)


def test_registered_preview_time_and_manual_translation(
        monkeypatch, make_napari_viewer):
    from napari_stitcher import StitcherQWidget, _stitcher_widget

    fake_czi(monkeypatch, tiles=2, times=2)
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    widget.load_layers([preview])
    transforms = [param_utils.identity_transform(2, t_coords=[0, 1])
                  for _ in range(2)]
    with patch.object(_stitcher_widget.registration, 'register',
                      return_value=transforms):
        widget.run_registration()
    widget.show_tile_outlines.value = True
    viewer.dims.set_current_step(0, 1)
    widget.layers_selection.value = list(widget.layers_selection.choices)
    widget.edit_tiles.clicked()
    layer = widget.input_layers[0]
    translation = np.array(layer.translate)
    translation[-1] += 2
    layer.translate = translation
    widget.apply_tile_edits.clicked()
    transform = msi_utils.get_transform_from_msim(
        widget.msims[layer.name], 'affine_registered')
    assert float(transform.sel(t=1)[0, -1]) == 0.
    assert float(transform.sel(t=1)[1, -1]) == 2.
    assert float(transform.sel(t=0)[1, -1]) == 0.


def test_preview_after_registering_subset_of_times(
        monkeypatch, make_napari_viewer):
    from napari_stitcher import StitcherQWidget, _stitcher_widget

    fake_czi(monkeypatch, tiles=2, times=2)
    viewer = make_napari_viewer()
    data, kwargs, _ = _reader.read_mosaic('synthetic.czi')[0]
    preview = viewer.add_image(data, **kwargs)
    widget = StitcherQWidget(viewer)
    widget.load_layers([preview])
    widget.times_slider.value = (0, 1)
    transforms = [param_utils.identity_transform(2, t_coords=[1])
                  for _ in range(2)]
    with patch.object(_stitcher_widget.registration, 'register',
                      return_value=transforms):
        widget.run_registration()
    assert preview.data[0].shape[0] == 2
    np.testing.assert_array_equal(
        preview.data[0][0, 1, 1].compute(), [11, 77, 203])
    np.testing.assert_array_equal(
        preview.data[0][1, 1, 1].compute(), [12, 78, 204])
