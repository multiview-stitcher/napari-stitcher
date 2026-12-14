"""
This module is an example of a barebones QWidget plugin for napari

It implements the Widget specification.
see: https://napari.org/stable/plugins/guides.html?#widgets

Replace code below according to your needs.
"""
from typing import TYPE_CHECKING
import os, tempfile, sys, time
from collections.abc import Iterable

import numpy as np
import napari
import zarr
from packaging.version import Version

# locked_data_level (the user-set level lock, None when Auto) was added in 0.7.1
_NAPARI_HAS_LOCKED_DATA_LEVEL = Version(napari.__version__) >= Version('0.7.1')

from napari.utils import notifications
from napari.utils.transforms import Affine

from magicgui import widgets
from qtpy.QtCore import QEvent, Qt
from qtpy.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QWidget, QTabWidget, QGroupBox, QDockWidget,
)
from qtpy.QtGui import QPixmap

from multiview_stitcher import (
    registration,
    fusion,
    spatial_image_utils,
    msi_utils,
    param_utils,
    misc_utils,
    )
from napari.layers import Image, Labels

from napari_stitcher import _reader, viewer_utils, _utils, _rgb, _mosaic

if TYPE_CHECKING:
    import napari


# define labels for visualization choices
CHOICE_METADATA = 'Original'
CHOICE_REGISTERED = 'Registered'
DEFAULT_FUSION_N_JOBS = os.cpu_count() or 1
FUSION_METHOD_BLENDING = 'Blending fusion'
FUSION_METHOD_AVERAGE = 'Average fusion'
FUSION_METHOD_MAX = 'Max fusion'


def _layer_transform(layer):
    return layer.affine.compose(Affine(
        scale=layer.scale, translate=layer.translate,
        rotate=layer.rotate, shear=layer.shear)).affine_matrix


class StitcherQWidget(QWidget):
    # your QWidget.__init__ can optionally request the napari viewer instance
    # in one of two ways:
    # 1. use a parameter called `napari_viewer`, as done here
    # 2. use a type annotation of 'napari.viewer.Viewer' for any parameter
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self._camera = (napari_viewer.scene.camera
                        if hasattr(napari_viewer, 'scene')
                        else napari_viewer.camera)

        self.setLayout(QVBoxLayout())

        self.button_load_layers_sel = widgets.Button(text='Selected')
        self.button_load_layers_all = widgets.Button(text='All')
        self.buttons_load_layers = widgets.HBox(
            widgets=[
                widgets.Label(
                    value='Load layers:',
                    tooltip='Load layers to stitch from the napari layer list.'),
                self.button_load_layers_sel,
                self.button_load_layers_all,
                ]
                    )
        self.layers_selection = widgets.Select(
            choices=[], label='Loaded tiles:',
            tooltip='Select source tiles here, not in napari\'s layer list. '
                    'Use Ctrl/Shift to select multiple tiles.')
        self.layers_selection.native.setMinimumHeight(60)
        self.layers_selection.native.setMaximumHeight(110)
        self.load_layers_box = widgets.VBox(widgets=\
                                            [
            self.buttons_load_layers,
            self.layers_selection,
                                            ],
                                            # label='Loaded\nlayers:',
                                            )

        self.times_slider = widgets.RangeSlider(
            min=-1, max=0, label='Timepoints:',
            tooltip='Timepoints to process. Because the two sliders cannot coincide, positions are a bit criptic: E.g.\n(-1, 0) means timepoint 0 is processed\n(3, 5) means timepoints 4 and 5 are processed')
        
        self.reg_ch_picker = widgets.ComboBox(
            label='Reg channel: ',
            choices=[],
            tooltip='Choose a file to process using napari-stitcher.')
        
        self.custom_reg_binning = widgets.CheckBox(value=False, text='Use custom registration binning')
        self.x_reg_binning = widgets.Slider(value=1, min=1, max=10, label='X binning:')
        self.y_reg_binning = widgets.Slider(value=1, min=1, max=10, label='Y binning:')

        self.do_quality_filter = widgets.CheckBox(value=False, text='Filter registrations by quality')
        self.quality_threshold = widgets.FloatSlider(value=0.2, min=0, max=1, label='Quality threshold:')
        
        # widget giving options between different strings
        self.pair_pruning_method = widgets.ComboBox(
            choices=[
                'None',
                'Only keep axis-aligned',
                'Alternating pattern'
                ],
            value='None',
            label='Pair pruning:',
            tooltip='Choose the method to prune pairs of tiles before registration. '+\
            'By default, all pairs of overlapping views are registered (None). '+\
            'Recommended for best performance on regular grids: "Only keep axis-aligned".')

        self.pair_pruning_method_mapping = {
            'None': None,
            'Only keep axis-aligned': 'keep_axis_aligned',
            'Alternating pattern': 'alternating_pattern',
        }

        self.reg_method = widgets.ComboBox(
            choices=['Phase Correlation', 'ITKElastix'],
            value='Phase Correlation',
            label='Registration method:',
            tooltip='Choose the pairwise registration method.\n'
                    '"Phase Correlation" is fast and works well for translation.\n'
                    '"ITKElastix" supports more transform types but requires the itk-elastix package.')

        self.antspy_transform_types = widgets.Select(
            choices=['Translation', 'Rigid', 'Affine'],
            value=['Translation', 'Rigid'],
            label='Transform types:',
            tooltip='Sequence of transform types applied in order. The last selected type is also used for global optimization.')

        self.reg_method.changed.connect(self._on_reg_method_changed)
        self._on_reg_method_changed()

        self.custom_reg_binning.changed.connect(self._on_custom_reg_binning_changed)
        self._on_custom_reg_binning_changed()

        self.do_quality_filter.changed.connect(self._on_do_quality_filter_changed)
        self._on_do_quality_filter_changed()

        self.button_stitch = widgets.Button(text='Register',
            tooltip='Use the overlaps between tiles to determine their relative positions.')
        
        # self.button_stabilize = widgets.Button(text='Stabilize',
        #     tooltip='Use time lapse information to stabilize each tile over time,'+\
        #             'eliminating abrupt shifts between frames. No tile overlap needed.')

        self.visualization_type_rbuttons = widgets.RadioButtons(
            choices=[CHOICE_METADATA, CHOICE_REGISTERED],
            label="Show:",
            value=CHOICE_METADATA,
            orientation='horizontal')
        self.show_tile_outlines = widgets.CheckBox(
            value=False, text='Show tile outlines',
            tooltip='Show source tile boundaries without creating image layers.')
        self.show_chunk_grid = widgets.CheckBox(
            value=False, text='Show chunk grid',
            tooltip='Show the chunk grid of the highest resolution level '
                    'of the mosaic preview.')
        self.edit_tiles = widgets.Button(
            text='Edit tile positions...',
            tooltip='Edit selected source tiles and their channel partners. '
                    'If no tiles are selected in Loaded tiles, opens a tile '
                    'chooser; the mosaic can remain a single preview layer.')
        self.apply_tile_edits = widgets.Button(text='Apply changes')
        self.cancel_tile_edits = widgets.Button(text='Cancel')
        self.tile_edit_actions = widgets.HBox(
            widgets=[self.apply_tile_edits, self.cancel_tile_edits])
        self.tile_edit_actions.visible = False

        self.button_fuse = widgets.Button(text='Fuse',
            tooltip='Fuse the tiles using the parameters obtained'+\
                    'from stitching or stabilization.\nCombines all'+\
                    'tiles and timepoints into a single image, smoothly'+\
                    'blending the overlaps and filling in gaps.')

        self.loading_widgets = [
                            self.load_layers_box,
                            ]

        self.use_layer_resolution = widgets.CheckBox(
            value=False,
            text='Use chosen layer resolution',
            tooltip='If checked and a multiscale layer has its resolution locked\n'
                    '(not "Auto") in the napari layer controls, registration uses\n'
                    'that locked level instead of letting the stitcher choose.\n'
                    'Layers still showing "Auto" are unaffected.\n'
                    'Requires napari >= 0.7.1.')

        self.reg_config_widgets_basic = [
                            self.times_slider,
                            self.reg_ch_picker,
                            ]

        self.reg_config_widgets_advanced = [
                            self.custom_reg_binning,
                            self.x_reg_binning,
                            self.y_reg_binning,
                            self.do_quality_filter,
                            self.quality_threshold,
                            self.pair_pruning_method,
                            self.use_layer_resolution,
        ]

        self.reg_config_widgets_method = [
                            self.reg_method,
                            self.antspy_transform_types,
        ]

        self.reg_config_widgets = self.reg_config_widgets_basic + self.reg_config_widgets_advanced + self.reg_config_widgets_method

        # Registration sub-tabs (Basic / More / Method)
        self.reg_config_widgets_tabs = QTabWidget()
        self.reg_config_widgets_tabs.resize(300, 200)
        self.reg_config_widgets_tabs.addTab(
            widgets.VBox(widgets=self.reg_config_widgets_basic).native, "Basic")
        self.reg_config_widgets_tabs.addTab(
            widgets.VBox(widgets=self.reg_config_widgets_advanced).native, "More")
        self.reg_config_widgets_tabs.addTab(
            widgets.VBox(widgets=self.reg_config_widgets_method).native, "Method")

        # Fusion settings
        self.precompute_fusion = widgets.CheckBox(
            value=True,
            text='Pre-compute fusion',
            tooltip='If checked, fusion is computed eagerly and written to a\n'
                    '(OME-)Zarr store. The resulting napari layer is\n'
                    'backed by that store.\n'
                    'If unchecked, the fused image is a lazy dask array (no\n'
                    'computation until the layer is first rendered).')
        self.precompute_fusion_path = widgets.FileEdit(
            mode='d',
            value=None,
            nullable=True,
            label='Fusion output folder:',
            tooltip='Parent folder for pre-computed fusion results.\n'
                    'Each run creates a new, uniquely named subfolder.\n'
                    'Existing data are never overwritten.\n'
                    'Leave empty to use temporary storage.')
        self.precompute_fusion_n_jobs = widgets.SpinBox(
            value=DEFAULT_FUSION_N_JOBS,
            min=1,
            max=DEFAULT_FUSION_N_JOBS,
            label='Fusion jobs:',
            tooltip='Number of local joblib jobs to use for pre-computed fusion.\n'
                    'The default is the number of detected CPU cores.')
        self.precompute_fusion.changed.connect(
            self._on_precompute_fusion_changed)
        self._on_precompute_fusion_changed()

        self.fusion_method = widgets.ComboBox(
            choices=[
                FUSION_METHOD_BLENDING,
                FUSION_METHOD_AVERAGE,
                FUSION_METHOD_MAX,
            ],
            value=FUSION_METHOD_BLENDING,
            label='Fusion method:',
            tooltip='Choose how overlapping pixels are combined.\n'
                    'Blending fusion uses smooth blending weights.\n'
                    'Average fusion averages all valid views.\n'
                    'Max fusion keeps the maximum valid value.')

        self.blending_weight_width_x = widgets.FloatSpinBox(
            value=10.0,
            min=0.0,
            max=1000000.0,
            label='X width:',
            tooltip='Physical width used for x-axis blending weights.')
        self.blending_weight_width_y = widgets.FloatSpinBox(
            value=10.0,
            min=0.0,
            max=1000000.0,
            label='Y width:',
            tooltip='Physical width used for y-axis blending weights.')
        self.blending_weight_width_z = widgets.FloatSpinBox(
            value=3.0,
            min=0.0,
            max=1000000.0,
            label='Z width:',
            tooltip='Physical width used for z-axis blending weights.')

        self.fusion_config_widgets_output = [
            self.precompute_fusion,
            self.precompute_fusion_path,
            self.precompute_fusion_n_jobs,
        ]
        self.fusion_config_widgets_method = [
            self.fusion_method,
        ]
        self.fusion_config_widgets_weights = [
            self.blending_weight_width_x,
            self.blending_weight_width_y,
            self.blending_weight_width_z,
        ]
        self.fusion_config_widgets = (
            self.fusion_config_widgets_output
            + self.fusion_config_widgets_method
            + self.fusion_config_widgets_weights
        )
        self.fusion_method.changed.connect(self._on_fusion_method_changed)
        self._on_fusion_method_changed()

        self.fusion_config_widgets_tabs = QTabWidget()
        self.fusion_config_widgets_tabs.resize(300, 200)
        self.fusion_config_widgets_tabs.addTab(
            widgets.VBox(widgets=self.fusion_config_widgets_output).native,
            "Output")
        self.fusion_config_widgets_tabs.addTab(
            widgets.VBox(widgets=self.fusion_config_widgets_method).native,
            "Method")
        self.fusion_config_widgets_tabs.addTab(
            widgets.VBox(widgets=self.fusion_config_widgets_weights).native,
            "Weights")

        # Top-level settings tabs: Registration and Fusion
        self.settings_tabs = QTabWidget()
        self.settings_tabs.addTab(self.reg_config_widgets_tabs, "Registration")
        self.settings_tabs.addTab(self.fusion_config_widgets_tabs, "Fusion")
        for tabs in (self.reg_config_widgets_tabs, self.fusion_config_widgets_tabs):
            for index in range(tabs.count()):
                tabs.widget(index).layout().setAlignment(Qt.AlignmentFlag.AlignTop)

        self.visualization_widgets = [
                            self.visualization_type_rbuttons,
                            self.show_tile_outlines,
                            self.show_chunk_grid,
        ]

        self.all_widgets = \
            self.loading_widgets +\
            self.reg_config_widgets +\
            self.fusion_config_widgets +\
            [self.button_stitch] +\
            [self.button_fuse] +\
            self.visualization_widgets

        self.container = QWidget()
        self.container.setLayout(QVBoxLayout())
        self.container.layout().setContentsMargins(0, 0, 0, 0)

        for w in self.loading_widgets:
            if hasattr(w, 'native'):
                self.container.layout().addWidget(w.native)
            else:
                self.container.layout().addWidget(w)

        self.container.layout().addWidget(self.settings_tabs)
        actions = QHBoxLayout()
        actions.addWidget(self.button_stitch.native)
        actions.addWidget(self.button_fuse.native)
        self.container.layout().addLayout(actions)

        self.visualization_widgets_qt = QGroupBox('Display')
        self.visualization_widgets_qt.setLayout(QVBoxLayout())
        for widget in self.visualization_widgets:
            self.visualization_widgets_qt.layout().addWidget(widget.native)

        self.container.layout().addWidget(self.visualization_widgets_qt)
        self.tile_editing_group = QGroupBox('Advanced: manual tile positioning')
        self.tile_editing_group.setCheckable(True)
        self.tile_editing_group.setChecked(False)
        self.tile_editing_group.setLayout(QVBoxLayout())
        self.tile_editing_group.layout().addWidget(self.edit_tiles.native)
        self.tile_editing_group.layout().addWidget(self.tile_edit_actions.native)
        self.container.layout().addWidget(self.tile_editing_group)
        self.edit_tiles.enabled = False
        self.container.layout().addStretch()
        self.layout().addWidget(self.container)

        # disable all widgets (apart from loading) until layers are loaded
        for w in self.reg_config_widgets + self.fusion_config_widgets + \
                self.visualization_widgets + [self.button_stitch, self.button_fuse]:
            w.enabled = False
            if isinstance(w, Iterable):
                for sw in w:
                    sw.enabled = False
            w.enabled = False

        # initialize registration parameter dict
        self.input_layers= []
        self.msims = {}
        self.fused_layers = []
        self.params = dict()
        self._mosaic_layer = None
        self._tile_outlines = None
        self._chunk_grid = None
        self._editing_layers = []
        self._edit_snapshot = None
        self._edit_initial_transforms = {}
        self._edit_controls = []
        self._edit_dirty = False
        self._edit_timepoint = None
        self._callbacks_disconnected = False
        self._dock_widget = None

        # flag to suppress watch_layer_changes during programmatic affine updates
        self._updating_viewer = False
        # last timepoint that was applied to the viewer; used to skip no-op current_step events
        self._last_applied_tp = None

        # create temporary directory for storing dask arrays
        self.tmpdir = tempfile.TemporaryDirectory()
        
        self.visualization_type_rbuttons.changed.connect(self.update_viewer_transformations)
        self.viewer.dims.events.current_step.connect(self.update_viewer_transformations)

        self.button_stitch.clicked.connect(self.run_registration)
        # self.button_stabilize.clicked.connect(self.run_stabilization)
        self.button_fuse.clicked.connect(self.run_fusion)

        self.button_load_layers_all.clicked.connect(self.load_layers_all)
        self.button_load_layers_sel.clicked.connect(self.load_layers_sel)
        self.show_tile_outlines.changed.connect(self._update_tile_outlines)
        self.show_chunk_grid.changed.connect(self._update_chunk_grid)
        self.edit_tiles.clicked.connect(self._start_tile_editing)
        self.apply_tile_edits.clicked.connect(self._apply_tile_edits)
        self.cancel_tile_edits.clicked.connect(self._cancel_tile_edits)
        self._camera.events.zoom.connect(self._update_overlay_widths)
        self.viewer.layers.events.inserted.connect(self._keep_tile_outlines_on_top)
        self.viewer.layers.events.reordered.connect(self._keep_tile_outlines_on_top)
        # Parent-window destruction need not send this widget a close event.
        self.destroyed.connect(lambda: self._disconnect_callbacks())

    def _mosaic_transform_key(self):
        return ('affine_registered'
                if self.visualization_type_rbuttons.value == CHOICE_REGISTERED
                else 'affine_metadata')

    def _refresh_mosaic(self):
        if self._mosaic_layer is None:
            return
        mosaic = self._mosaic_layer.metadata[_mosaic.MOSAIC_KEY]
        data, kwargs, _ = mosaic.layer_tuple(self._mosaic_transform_key())
        self._updating_viewer = True
        try:
            self._mosaic_layer.data = data
            self._mosaic_layer.scale = kwargs['scale']
            self._mosaic_layer.translate = kwargs['translate']
        finally:
            self._updating_viewer = False
        self._update_tile_outlines()
        self._update_chunk_grid()

    def _update_chunk_grid(self, event=None):
        updating = self._updating_viewer
        self._updating_viewer = True
        try:
            self._set_chunk_grid()
        finally:
            self._updating_viewer = updating

    def _set_chunk_grid(self):
        if self._chunk_grid is not None:
            if self._chunk_grid in self.viewer.layers:
                self.viewer.layers.remove(self._chunk_grid)
            self._chunk_grid = None
        if self._mosaic_layer is None or not self.show_chunk_grid.value:
            return
        layer = self._mosaic_layer
        level0 = layer.data[0]
        # last two spatial axes (RGB adds a trailing channel axis)
        ax_y, ax_x = (-3, -2) if layer.rgb else (-2, -1)
        edges = []
        for ax in (ax_y, ax_x):
            chunks = getattr(level0, 'chunks', None)
            sizes = chunks[ax] if chunks is not None else (level0.shape[ax],)
            edges.append(np.concatenate([[0], np.cumsum(sizes)]))
        scale = np.array(layer.scale)[-2:]
        translate = np.array(layer.translate)[-2:]
        # pixel centers sit at integer coordinates, so shift to pixel edges
        ys = (edges[0] - 0.5) * scale[0] + translate[0]
        xs = (edges[1] - 0.5) * scale[1] + translate[1]
        lines = [np.array([[y, xs[0]], [y, xs[-1]]]) for y in ys]
        lines += [np.array([[ys[0], x], [ys[-1], x]]) for x in xs]
        self._chunk_grid = self.viewer.add_shapes(
            lines, shape_type='line', edge_color='cyan',
            edge_width=1.5 / self._camera.zoom,
            units=layer.units[-2:],
            name='Chunk grid')

    def _update_overlay_widths(self, event=None):
        # Shapes widths are in world units; keep overlays readable in screen pixels.
        for layer in (self._tile_outlines, self._chunk_grid):
            if layer is not None and layer in self.viewer.layers:
                layer.edge_width = 1.5 / self._camera.zoom

    def _update_tile_outlines(self, event=None):
        updating = self._updating_viewer
        self._updating_viewer = True
        try:
            self._set_tile_outlines()
        finally:
            self._updating_viewer = updating

    def _set_tile_outlines(self):
        if self._tile_outlines is not None and self._tile_outlines not in self.viewer.layers:
            self._tile_outlines = None
        if self._mosaic_layer is None or not self.show_tile_outlines.value:
            if self._tile_outlines is not None:
                self.viewer.layers.remove(self._tile_outlines)
                self._tile_outlines = None
            return
        unique_tiles = {}
        mosaic = self._mosaic_layer.metadata[_mosaic.MOSAIC_KEY]
        for name, msim in mosaic.display_tiles(self._mosaic_transform_key()).items():
            unique_tiles.setdefault(
                _utils.get_str_unique_to_view_from_layer_name(name), msim)
        sims = []
        for msim in unique_tiles.values():
            sim = msi_utils.get_sim_from_msim(msim)
            sdims = spatial_image_utils.get_spatial_dims_from_sim(sim)
            tp = (self.viewer.dims.current_step[-len(sdims) - 1]
                  if len(self.viewer.dims.current_step) > len(sdims) else 0)
            selected = msi_utils.multiscale_sel_coords(
                msim, {'t': sim.coords['t'].values[min(tp, sim.sizes['t'] - 1)]})
            sims.append(selected)
        tuples = viewer_utils.create_shape_layer_tuples_from_msims(
            sims, self._mosaic_transform_key(),
            use_positional_colors=False, shape_kwargs={'edge_color': 'yellow'})
        lines = [line for data, _, _ in tuples for line in data]
        if self._tile_outlines is None:
            self._tile_outlines = self.viewer.add_shapes(
                lines, shape_type='line', edge_color='yellow',
                edge_width=1.5 / self._camera.zoom,
                units=tuples[0][1]['units'],
                name='Tile outlines')
        elif (len(lines) != len(self._tile_outlines.data)
              or any(not np.array_equal(old, new)
                     for old, new in zip(self._tile_outlines.data, lines))):
            self._tile_outlines.data = lines

    def _keep_tile_outlines_on_top(self, event=None):
        layers = self.viewer.layers
        if self._tile_outlines is not None and self._tile_outlines in layers:
            index = layers.index(self._tile_outlines)
            # Napari displays the last model item first and renders it on top.
            if index != len(layers) - 1:
                layers.move(index, len(layers))

    def _start_tile_editing(self):
        if self._mosaic_layer is None or self._edit_snapshot is not None:
            return
        if not self.layers_selection.value:
            selection = widgets.request_values(
                title='Select source tiles (Ctrl/Shift for multiple).\n'
                      'Their channel partners are included automatically.',
                parent=self,
                tiles={
                    'widget_type': 'Select',
                    'label': 'Source tiles:',
                    'value': [],
                    'options': {'choices': self.layers_selection.choices},
                })
            if selection is None:
                return
            if not selection['tiles']:
                notifications.show_info(
                    'No tiles selected. Select one or more source tiles '
                    'in Stitcher\'s Loaded tiles list to edit.')
                return
            self.layers_selection.value = selection['tiles']
        selected = {
            _utils.get_str_unique_to_view_from_layer_name(name)
            for name in self.layers_selection.value}
        self._edit_snapshot = {
            name: msim.copy(deep=True) for name, msim in self.msims.items()
            if _utils.get_str_unique_to_view_from_layer_name(name) in selected}
        self._edit_dirty = False
        self._edit_preview_visible = self._mosaic_layer.visible
        controls = [
            self.button_stitch, self.button_fuse,
            self.button_load_layers_all, self.button_load_layers_sel,
            self.visualization_type_rbuttons, self.layers_selection,
        ]
        self._edit_controls = [(control, control.enabled) for control in controls]
        for control in controls:
            control.enabled = False
        self.edit_tiles.visible = False
        self.tile_edit_actions.visible = True
        self.tile_editing_group.setCheckable(False)
        self._updating_viewer = True
        try:
            mosaic = self._mosaic_layer.metadata[_mosaic.MOSAIC_KEY]
            tiles = mosaic.display_tiles(self._mosaic_transform_key())
            for name, msim in tiles.items():
                if _utils.get_str_unique_to_view_from_layer_name(name) not in selected:
                    continue
                data, kwargs, _ = viewer_utils.create_image_layer_tuples_from_msim(
                    msim, name_prefix=None,
                    transform_key=self._mosaic_transform_key(),
                    contrast_limits=_rgb.image_contrast_limits(msim))[0]
                kwargs['name'] = name
                layer = self.viewer.add_image(data, **kwargs)
                layer.events.connect(self.watch_layer_changes)
                self._editing_layers.append(layer)
            self.input_layers = list(self._editing_layers)
            self._set_editing_layer_transforms()
            self.link_view_layers(self.input_layers)
            self._mosaic_layer.visible = False
        except Exception:
            self._finish_tile_editing(apply=False)
            raise
        finally:
            self._updating_viewer = False

    def _apply_tile_edits(self):
        self._finish_tile_editing(apply=True)

    def _cancel_tile_edits(self):
        self._finish_tile_editing(apply=False)

    def _current_edit_timepoint(self):
        msim = next(iter(self._edit_snapshot.values()))
        ndim = spatial_image_utils.get_ndim_from_sim(
            msi_utils.get_sim_from_msim(msim))
        steps = self.viewer.dims.current_step
        return steps[-ndim - 1] if len(steps) > ndim else 0

    def _set_editing_layer_transforms(self):
        mosaic = self._mosaic_layer.metadata[_mosaic.MOSAIC_KEY]
        tiles = mosaic.display_tiles(self._mosaic_transform_key())
        self._edit_timepoint = self._current_edit_timepoint()
        for layer in self._editing_layers:
            msim = tiles[layer.name]
            sim = msi_utils.get_sim_from_msim(msim)
            sdims = spatial_image_utils.get_spatial_dims_from_sim(sim)
            transform = msi_utils.get_transform_from_msim(
                msim, self._mosaic_transform_key())
            if 't' in transform.dims:
                transform = transform.isel(t=self._edit_timepoint)
            spacing = spatial_image_utils.get_spacing_from_sim(sim)
            origin = spatial_image_utils.get_origin_from_sim(sim)
            nonspatial = layer.ndim - len(sdims)
            layer.scale = [1.] * nonspatial + [spacing[d] for d in sdims]
            layer.translate = [0.] * nonspatial + [origin[d] for d in sdims]
            layer.rotate = np.eye(layer.ndim)
            layer.shear = np.eye(layer.ndim)
            affine = np.eye(layer.ndim + 1)
            affine[-len(sdims) - 1:, -len(sdims) - 1:] = np.asarray(transform)
            layer.affine = affine
            self._edit_initial_transforms[layer.name] = _layer_transform(layer)

    def _finish_tile_editing(self, *, apply):
        if self._edit_snapshot is None:
            return
        updating = self._updating_viewer
        self._updating_viewer = True
        try:
            changed = apply and self._edit_dirty
            if changed and self._mosaic_transform_key() == 'affine_metadata':
                self._capture_layer_transforms_to_msims()
            elif not changed:
                self.msims.update(self._edit_snapshot)
            for layer in self._editing_layers:
                layer.events.disconnect(self.watch_layer_changes)
                if layer in self.viewer.layers:
                    self.viewer.layers.remove(layer)
            self._editing_layers = []
            self.input_layers = []
            if changed:
                self._refresh_mosaic()
            elif self._edit_dirty:
                self._update_tile_outlines()
            self._mosaic_layer.visible = self._edit_preview_visible
            self._edit_snapshot = None
            self._edit_initial_transforms.clear()
            self._edit_dirty = False
            self._edit_timepoint = None
            for control, enabled in self._edit_controls:
                control.enabled = enabled
            self._edit_controls = []
            self.edit_tiles.visible = True
            self.tile_edit_actions.visible = False
            self.tile_editing_group.setCheckable(True)
            self.tile_editing_group.setChecked(True)
        finally:
            self._updating_viewer = updating


    def _on_reg_method_changed(self, event=None):
        """Show/hide transform type widget based on the selected method."""
        self.antspy_transform_types.visible = self.reg_method.value == 'ITKElastix'

    def _on_custom_reg_binning_changed(self, event=None):
        """Enable binning sliders only when custom binning is ticked."""
        on = self.custom_reg_binning.value and self.custom_reg_binning.enabled
        self.x_reg_binning.enabled = on
        self.y_reg_binning.enabled = on

    def _on_do_quality_filter_changed(self, event=None):
        """Enable quality threshold only when quality filtering is ticked."""
        self.quality_threshold.enabled = (
            self.do_quality_filter.value and self.do_quality_filter.enabled)

    def _on_precompute_fusion_changed(self, event=None):
        """Enable pre-compute-only fusion controls when pre-compute is active."""
        enabled = self.precompute_fusion.value and self.precompute_fusion.enabled
        self.precompute_fusion_path.enabled = enabled
        self.precompute_fusion_n_jobs.enabled = enabled

    def _on_fusion_method_changed(self, event=None):
        """Enable blending weights only for blending fusion."""
        enabled = (
            self.fusion_method.value == FUSION_METHOD_BLENDING
            and self.fusion_method.enabled
        )
        for widget in self.fusion_config_widgets_weights:
            widget.enabled = enabled

    def _get_fusion_func(self):
        return {
            FUSION_METHOD_BLENDING: fusion.weighted_average_fusion,
            FUSION_METHOD_AVERAGE: fusion.simple_average_fusion,
            FUSION_METHOD_MAX: fusion.max_fusion,
        }[self.fusion_method.value]

    def _get_blending_widths(self):
        return {
            'x': float(self.blending_weight_width_x.value),
            'y': float(self.blending_weight_width_y.value),
            'z': float(self.blending_weight_width_z.value),
        }

    def _get_precompute_fusion_paths(self, channels):
        """
        Create a unique run directory and return one store path per channel.

        User-selected folders are parents, never output stores themselves.
        Channel indices keep store names independent of user-supplied labels.
        """
        output_path = self.precompute_fusion_path.value
        if output_path is None:
            output_path = self.tmpdir.name
        else:
            output_path = os.path.abspath(os.fspath(output_path))
            if os.path.lexists(output_path) and not os.path.isdir(output_path):
                raise NotADirectoryError(
                    f"Fusion output folder is not a directory: '{output_path}'.")
            os.makedirs(output_path, exist_ok=True)

        run_path = tempfile.mkdtemp(
            prefix=time.strftime('fusion_%Y%m%d-%H%M%S_'), dir=output_path)
        extension = '.ome.zarr' if self.all_layers_multiscale else '.zarr'
        paths = {
            channel: os.path.join(run_path, f'channel_{index}{extension}')
            for index, channel in enumerate(channels)}
        notifications.notification_manager.receive_info(
            f"Fusion output folder: {run_path}")
        return paths

    def _get_source_colormap(self, ch):
        """
        Return the colormap of the first input layer belonging to channel `ch`,
        or None if no such layer exists.
        """
        for l in self.input_layers:
            msim = self.msims.get(l.name)
            if msim is None:
                continue
            if isinstance(l, Image) and \
                    ch in msi_utils.get_sim_from_msim(msim).coords['c']:
                return l.colormap
        return None

    def _get_precompute_fusion_batch_options(self):
        """
        Return joblib batch options for direct-to-Zarr fusion.

        multiview-stitcher processes direct Zarr output in block batches.  The
        joblib batch function parallelizes blocks inside each batch, and a batch
        size of ``5 * n_jobs`` keeps several blocks queued per worker.
        """
        n_jobs = int(self.precompute_fusion_n_jobs.value)
        return {
            'batch_func': misc_utils.process_batch_using_joblib,
            'n_batch': 5 * n_jobs,
            'batch_func_kwargs': {
                'n_jobs': n_jobs,
            },
        }

    def update_viewer_transformations(self, event=None):
        """
        set transformations
        - for current timepoint
        - for each (compatible) layer loaded in viewer

        Called from exactly two sources:
          1. viewer.dims.events.current_step  (timepoint scroll)
          2. visualization_type_rbuttons.changed  (Show toggle)
        """

        if self._updating_viewer:
            return
        if self._edit_snapshot is not None:
            if (self._mosaic_transform_key() == 'affine_registered'
                    and self._current_edit_timepoint() != self._edit_timepoint):
                self._updating_viewer = True
                try:
                    self._set_editing_layer_transforms()
                finally:
                    self._updating_viewer = False
            self._update_tile_outlines()
            return
        if self._mosaic_layer is not None:
            if hasattr(event, 'type'):
                self._update_tile_outlines()
                if not self._editing_layers:
                    return
            else:
                self._refresh_mosaic()

        # When called from a current_step event:
        #   - only proceed after registration has been performed
        #   - only proceed when the timepoint actually changed (transform-mode
        #     interactions also fire current_step without changing the tp)
        if hasattr(event, 'type'):
            if not self.visualization_type_rbuttons.enabled:
                return
            # Compute the candidate tp now so we can compare
            # (replicated from the block below; simims may not be loaded yet)
            if not len(self.msims):
                return
            _sims_check = [msi_utils.get_sim_from_msim(self.msims[l.name])
                           for l in self.viewer.layers if l.name in self.msims]
            if not _sims_check:
                return
            _highest_sdim = max(
                len(spatial_image_utils.get_spatial_dims_from_sim(s))
                for s in _sims_check)
            _candidate_tp = (
                self.viewer.dims.current_step[-_highest_sdim - 1]
                if len(self.viewer.dims.current_step) > _highest_sdim
                else 0)
            if _candidate_tp == self._last_applied_tp:
                return

        if not len(self.msims): return

        compatible_layers = [l for l in self.viewer.layers
                             if l.name in self.msims.keys()]
        
        if not len(compatible_layers): return
        
        sims = [msi_utils.get_sim_from_msim(self.msims[l.name])
                for l in compatible_layers]

        # determine spatial dimensions from layers
        all_spatial_dims = [spatial_image_utils.get_spatial_dims_from_sim(
            sims[il])
            for il, l in enumerate(compatible_layers)]
        
        highest_sdim = max([len(sdim) for sdim in all_spatial_dims])

        # get curr tp
        # handle possibility that there had been no T dimension
        # when collecting sims from layers

        if len(self.viewer.dims.current_step) > highest_sdim:
            curr_tp = self.viewer.dims.current_step[-highest_sdim-1]
        else:
            curr_tp = 0

        if self.visualization_type_rbuttons.value == CHOICE_METADATA:
            transform_key=_reader.METADATA_TRANSFORM_KEY
        else:
            transform_key = 'affine_registered'

        self._last_applied_tp = curr_tp
        self._updating_viewer = True
        try:
            for il, l in enumerate(compatible_layers):

                try:
                    params = spatial_image_utils.get_affine_from_sim(
                        sims[il], transform_key=transform_key
                        )
                except:
                    continue

                try:
                    p = np.array(params.sel(t=sims[il].coords['t'][curr_tp])).squeeze()
                    if np.isnan(p).any():
                        raise(Exception())
                except:
                    notifications.notification_manager.receive_info(
                        'Timepoint %s: no parameters available, register first.' % curr_tp)
                    continue

                ndim_layer_data = l.ndim

                # if stitcher sim has more dimensions than layer data (i.e. time)
                vis_p = p[-(ndim_layer_data + 1):, -(ndim_layer_data + 1):]

                # if layer data has more dimensions than stitcher sim
                full_vis_p = np.eye(ndim_layer_data + 1)
                full_vis_p[-len(vis_p):, -len(vis_p):] = vis_p

                if self._mosaic_layer is not None:
                    sdims = all_spatial_dims[il]
                    spacing = spatial_image_utils.get_spacing_from_sim(sims[il])
                    origin = spatial_image_utils.get_origin_from_sim(sims[il])
                    l.scale = [1.] * (l.ndim - len(sdims)) + [
                        spacing[d] for d in sdims]
                    l.translate = [0.] * (l.ndim - len(sdims)) + [
                        origin[d] for d in sdims]
                l.affine = full_vis_p
        finally:
            self._updating_viewer = False


    def _capture_layer_transforms_to_msims(self):
        """
        Capture the current layer affines into affine_metadata in msims.
        Called before registration/fusion when showing Original transforms, so
        any manual layer adjustments made by the user are used as the starting point.
        """
        for l in self.input_layers:
            if l.name not in self.msims:
                continue
            msim = self.msims[l.name]
            if self._mosaic_layer is not None:
                sim = msi_utils.get_sim_from_msim(msim)
                sdims = spatial_image_utils.get_spatial_dims_from_sim(sim)
                msim = _utils.set_msim_spatial_coords_from_layer(msim, l, sdims)
                self.msims[l.name] = msim
            sim = msi_utils.get_sim_from_msim(msim)
            ndim = spatial_image_utils.get_ndim_from_sim(sim)
            grid = Affine(scale=l.scale, translate=l.translate).affine_matrix
            affine = (_layer_transform(l) @ np.linalg.inv(grid))[
                -(ndim + 1):, -(ndim + 1):]
            t_coords = sim.coords['t'] if 't' in sim.dims else None
            affine_xr = param_utils.affine_to_xaffine(affine, t_coords=t_coords)
            msi_utils.set_affine_transform(msim, affine_xr, transform_key='affine_metadata')

    def _update_registered_param_for_current_tp(self, l):
        """
        Update affine_registered for the current timepoint from l.affine.
        Only the current timepoint is modified; all others remain unchanged.
        Called live when the user manually transforms a layer while showing Registered.
        """
        if l.name not in self.msims:
            return
        msim = self.msims[l.name]
        sim = msi_utils.get_sim_from_msim(msim)
        ndim = spatial_image_utils.get_ndim_from_sim(sim)

        # Determine current timepoint (mirrors the logic in update_viewer_transformations)
        sdims = spatial_image_utils.get_spatial_dims_from_sim(sim)
        if len(self.viewer.dims.current_step) > len(sdims):
            curr_tp = self.viewer.dims.current_step[-len(sdims) - 1]
        else:
            curr_tp = 0

        curr_affine = _layer_transform(l)[-(ndim + 1):, -(ndim + 1):]
        if self._mosaic_layer is not None:
            spacing = spatial_image_utils.get_spacing_from_sim(sim)
            origin = spatial_image_utils.get_origin_from_sim(sim)
            grid = Affine(
                scale=[spacing[d] for d in sdims],
                translate=[origin[d] for d in sdims]).affine_matrix
        else:
            grid = Affine(
                scale=l.scale[-ndim:], translate=l.translate[-ndim:]
            ).affine_matrix
        curr_affine = curr_affine @ np.linalg.inv(grid)

        try:
            existing_params = spatial_image_utils.get_affine_from_sim(
                sim, transform_key='affine_registered').copy()
        except Exception:
            return  # not registered yet

        if 't' in existing_params.dims:
            t_val = sim.coords['t'][curr_tp]
            existing_params.loc[{'t': t_val}] = curr_affine
        else:
            existing_params = param_utils.affine_to_xaffine(curr_affine, t_coords=None)

        msi_utils.set_affine_transform(msim, existing_params, transform_key='affine_registered')

    def _promote_registered_to_metadata(self):
        """
        Copy affine_registered → affine_metadata for all msims so that a
        subsequent registration uses the manually corrected positions as its
        starting point rather than the original metadata positions.
        """
        tiles = self.msims
        if self._mosaic_layer is not None:
            mosaic = self._mosaic_layer.metadata[_mosaic.MOSAIC_KEY]
            tiles = mosaic.display_tiles('affine_registered')
        for l_name, msim in tiles.items():
            sim = msi_utils.get_sim_from_msim(msim)
            try:
                registered_params = spatial_image_utils.get_affine_from_sim(
                    sim, transform_key='affine_registered')
            except Exception:
                continue
            msi_utils.set_affine_transform(
                self.msims[l_name], registered_params.copy(),
                transform_key='affine_metadata')

    def run_registration(self):            

        # Promote the current starting-point transforms into affine_metadata so
        # that registration always uses the most up-to-date positions:
        #   - Showing Original (or pre-registration): capture layer affines → affine_metadata
        #   - Showing Registered: copy affine_registered → affine_metadata
        if (self.visualization_type_rbuttons.enabled and
                self.visualization_type_rbuttons.value == CHOICE_REGISTERED):
            self._promote_registered_to_metadata()
        else:
            self._capture_layer_transforms_to_msims()

        # select layers corresponding to the chosen registration channel
        msims_dict = {_utils.get_str_unique_to_view_from_layer_name(lname): msim
                      for lname, msim in self.msims.items()
                      if self.reg_ch_picker.value == _rgb.channel_name(msim)}
        
        # sort layers by name
        sorted_lnames = sorted(list(msims_dict.keys()))

        msims = [_rgb.registration_image(msims_dict[lname])
                 for lname in sorted_lnames]

        msims = [msi_utils.multiscale_sel_coords(msim,
                {'t': [msi_utils.get_sim_from_msim(msim).coords['t'][it]
                         for it in range(self.times_slider.value[0] + 1,
                                         self.times_slider.value[1] + 1)]})
                  for msim in msims]

        # Optionally collapse each msim to the resolution level the user has
        # locked in the napari layer controls (locked_data_level).  Layers
        # showing "Auto" (locked_data_level is None) are passed through
        # unchanged.  The full msims in self.msims are unmodified; params are
        # applied to them after registration.
        if self.use_layer_resolution.value and _NAPARI_HAS_LOCKED_DATA_LEVEL:
            view_to_layer = {
                _utils.get_str_unique_to_view_from_layer_name(l.name): l
                for l in self.input_layers if l.name in self.msims
            }
            reg_msims = []
            for lname, msim in zip(sorted_lnames, msims):
                l = view_to_layer.get(lname)
                scale_keys = msi_utils.get_sorted_scale_keys(msim)
                locked = getattr(l, 'locked_data_level', None) if l is not None else None
                if l is not None and l.multiscale and len(scale_keys) > 1 and locked is not None:
                    level = min(locked, len(scale_keys) - 1)
                    sim = msi_utils.get_sim_from_msim(msim, scale=scale_keys[level])
                    reg_msim = msi_utils.get_msim_from_sim(sim, scale_factors=[])
                    msi_utils.set_affine_transform(
                        reg_msim,
                        msi_utils.get_transform_from_msim(msim, transform_key='affine_metadata'),
                        transform_key='affine_metadata')
                else:
                    reg_msim = msim
                reg_msims.append(reg_msim)
        else:
            reg_msims = msims

        # with _utils.TemporarilyDisabledWidgets([self.container]),\
        with _utils.TemporarilyDisabledWidgets(self.all_widgets),\
            _utils.VisibleActivityDock(self.viewer),\
            _utils.TqdmCallback(tqdm_class=_utils.progress,
                                desc='Registering tiles', bar_format=" "):
            
            if self.custom_reg_binning.value:
                registration_binning = {'y': self.x_reg_binning.value, 'x': self.y_reg_binning.value}
            else:
                registration_binning = None

            if self.reg_method.value == 'ITKElastix':
                pairwise_reg_func = registration.registration_ITKElastix
                transform_types = list(self.antspy_transform_types.value)
                pairwise_reg_func_kwargs = {'transform_types': transform_types}
                groupwise_resolution_kwargs = {'transform': transform_types[-1].lower()}
            else:
                pairwise_reg_func = registration.phase_correlation_registration
                pairwise_reg_func_kwargs = None
                groupwise_resolution_kwargs = None

            params = registration.register(
                reg_msims,
                reg_channel=self.reg_ch_picker.value,
                registration_binning=registration_binning,
                pairwise_reg_func=pairwise_reg_func,
                pairwise_reg_func_kwargs=pairwise_reg_func_kwargs,
                groupwise_resolution_kwargs=groupwise_resolution_kwargs,
                pre_registration_pruning_method=self.pair_pruning_method_mapping[self.pair_pruning_method.value],
                post_registration_do_quality_filter=self.do_quality_filter.value,
                post_registration_quality_threshold=self.quality_threshold.value,
                transform_key='affine_metadata',
            )

        for lname, msim in self.msims.items():
            params_index = sorted_lnames.index(_utils.get_str_unique_to_view_from_layer_name(lname))
            msi_utils.set_affine_transform(
                msim, params[params_index],
                transform_key='affine_registered', base_transform_key='affine_metadata')
            
        for l in self.input_layers:
            if getattr(l, 'rgb', False):
                continue
            params_index = sorted_lnames.index(_utils.get_str_unique_to_view_from_layer_name(l.name))
            try:
                viewer_utils.set_layer_xaffine(
                    l, params[params_index],
                    transform_key='affine_registered', base_transform_key='affine_metadata')
            except:
                pass
        
        self.visualization_type_rbuttons.enabled = True
        self._updating_viewer = True
        try:
            self.visualization_type_rbuttons.value = CHOICE_REGISTERED
        finally:
            self._updating_viewer = False
        if (self._mosaic_layer is not None
                and self.times_slider.value != (-1, self.times_slider.max)):
            notifications.show_info(
                'Unregistered timepoints are shown at their original positions '
                'in the mosaic preview.')
        # Always refresh the viewer after registration, even if already showing
        # CHOICE_REGISTERED (setting the same value doesn't fire a changed event).
        self._last_applied_tp = None
        self.update_viewer_transformations()


    def run_fusion(self):

        """
        Split layers into channel groups and fuse each group separately.

        If all input napari layers are multiscale, the fused result is a
        multiscale napari layer; otherwise it is a plain single-scale layer.

        When "Pre-compute fusion" is enabled (default), the result is written
        to an (OME-)Zarr store before creating the layer, so the data is fully
        on disk and rendering is fast.  With no user-selected path, that store
        lives in a temporary directory.  When disabled, fusion.fuse returns a
        lazy dask graph and no disk write occurs; computation is deferred until
        the layer is first rendered.
        """

        channels = self.reg_ch_picker.choices
        fused_paths = {}
        if self.precompute_fusion.value:
            fused_paths = self._get_precompute_fusion_paths(channels)

        # Capture manual layer adjustments if fusing with original transforms
        if not (self.visualization_type_rbuttons.enabled and
                self.visualization_type_rbuttons.value == CHOICE_REGISTERED):
            self._capture_layer_transforms_to_msims()

        for _, ch in enumerate(channels):

            # Select msims for the current channel
            ch_msims = [msim for _, msim in self.msims.items()
                        if ch == _rgb.channel_name(msim)]

            # Select the requested timepoints at the msim level
            ch_msims = [msi_utils.multiscale_sel_coords(msim,
                        {'t': [msi_utils.get_sim_from_msim(msim).coords['t'][it]
                                for it in range(self.times_slider.value[0] + 1,
                                                self.times_slider.value[1] + 1)]})
                        for msim in ch_msims]

            transform_key = ('affine_registered'
                             if self.visualization_type_rbuttons.value == CHOICE_REGISTERED
                             else 'affine_metadata')
            if any(not np.isfinite(msi_utils.get_transform_from_msim(
                    msim, transform_key)).all() for msim in ch_msims):
                raise ValueError(
                    'Selected timepoints have no valid registration. Register '
                    'them first or select Original before fusion.')
            fusion_func = self._get_fusion_func()
            blending_widths = self._get_blending_widths()

            if self.precompute_fusion.value:
                # Eager: write fused result to (OME-)Zarr before creating the layer.
                # All-multiscale inputs → OME-Zarr pyramid; otherwise plain zarr
                # (fusion.fuse selects only the finest resolution, which is cheaper).
                fused_path = fused_paths[ch]
                zarr_options = {'overwrite': False}
                if self.all_layers_multiscale:
                    zarr_options['ome_zarr'] = True

                with _utils.TemporarilyDisabledWidgets(self.all_widgets),\
                    _utils.VisibleActivityDock(self.viewer),\
                    _utils.TqdmCallback(tqdm_class=_utils.progress,
                                        desc='Fusing tiles of channel %s' % ch, bar_format=" "):
                    mfused = fusion.fuse(
                        images=ch_msims,
                        transform_key=transform_key,
                        fusion_func=fusion_func,
                        blending_widths=blending_widths,
                        output_zarr_url=fused_path,
                        zarr_options=zarr_options,
                        batch_options=(
                            self._get_precompute_fusion_batch_options()),
                    )
            else:
                # Lazy: return a dask-backed msim with no disk write.
                # Computation is deferred until the layer is first rendered.
                mfused = fusion.fuse(
                    images=ch_msims,
                    transform_key=transform_key,
                    fusion_func=fusion_func,
                    blending_widths=blending_widths,
                )

            rgb = _rgb.is_rgb(ch_msims[0])
            source_sim = msi_utils.get_sim_from_msim(ch_msims[0])
            _utils.set_msim_units(
                mfused, source_sim.attrs.get(_utils.UNITS_KEY, {}))
            component_bits = msi_utils.get_sim_from_msim(
                ch_msims[0]).attrs.get(_rgb.COMPONENT_BITS)
            if component_bits is not None:
                for key in msi_utils.get_sorted_scale_keys(mfused):
                    mfused[key]['image'].attrs[
                        _rgb.COMPONENT_BITS] = component_bits
            if rgb:
                _rgb.mark_rgb(mfused, ch)
                if self.precompute_fusion.value:
                    rgb_attrs = {
                        _rgb.RGB_CHANNEL: ch,
                        'napari_stitcher_sample_order': list(
                            msi_utils.get_sim_from_msim(mfused).coords['c'].values),
                    }
                    if component_bits is not None:
                        rgb_attrs[_rgb.COMPONENT_BITS] = component_bits
                    zarr.open(fused_paths[ch], mode='a').attrs.update(rgb_attrs)
            fused_data, fused_kwargs, _ = viewer_utils.create_image_layer_tuples_from_msim(
                mfused,
                colormap=self._get_source_colormap(ch),
                name_prefix='fused',
            )[0]

            if not self.all_layers_multiscale and rgb:
                fused_data = fused_data[0]
                fused_kwargs = {**fused_kwargs, 'multiscale': False}
            elif not self.all_layers_multiscale:
                # Non-multiscale inputs → plain (non-multiscale) output layer.
                # Squeeze non-spatial size-1 dims (t=1, c=1) so the array shape
                # matches the spatial-only scale/translate in fused_kwargs.
                sim = fused_data[0]
                sdims = spatial_image_utils.get_spatial_dims_from_sim(sim)
                squeeze_dims = [d for d in sim.dims if d not in sdims and sim.sizes[d] == 1]
                fused_data = sim.squeeze(dim=squeeze_dims).data
                fused_kwargs = {
                    **fused_kwargs, 'multiscale': False,
                    'units': _utils.get_sim_units(
                        sim, [d for d in sim.dims if d not in squeeze_dims]),
                }

            fused_layer = self.viewer.add_image(fused_data, **fused_kwargs)

            self.fused_layers.append(fused_layer)


    def reset(self):
        self._cancel_tile_edits()
        for layer in self.input_layers:
            layer.events.disconnect(self.watch_layer_changes)
        if self._mosaic_layer is not None:
            self.show_tile_outlines.value = False
            self.show_chunk_grid.value = False
        self._mosaic_layer = None
        self._editing_layers = []
        self.show_tile_outlines.enabled = False
        self.show_chunk_grid.enabled = False
        self.edit_tiles.enabled = False
            
        self.msims = {}
        self.all_layers_multiscale = True
        self.params = dict()
        self.reg_ch_picker.choices = ()
        self.visualization_type_rbuttons.value = CHOICE_METADATA
        self.times_slider.min, self.times_slider.max = (-1, 0)
        self.times_slider.value = (-1, 0)
        self.input_layers = []
        self.fused_layers = []
        self._last_applied_tp = None


    def load_metadata(self):
        
        reference_sim = msi_utils.get_sim_from_msim(next(iter(self.msims.values())))
        
        # assume dims are the same for all layers
        if 't' in reference_sim.dims:
            self.times_slider.min = -1
            self.times_slider.max = len(reference_sim.coords['t']) - 1
            self.times_slider.value = self.times_slider.min, self.times_slider.max

        if 'c' in reference_sim.coords.keys():
            self.reg_ch_picker.choices = np.unique([
                _rgb.channel_name(msim)
                for l_name, msim in self.msims.items()])
            self.reg_ch_picker.value = self.reg_ch_picker.choices[0]

        for w in self.reg_config_widgets + self.fusion_config_widgets + [self.button_stitch, self.button_fuse]:
            if isinstance(w, Iterable):
                for sw in w:
                    sw.enabled = True
            w.enabled = True

        # Re-apply conditional enable states that the bulk loop would override
        self._on_custom_reg_binning_changed()
        self._on_do_quality_filter_changed()
        self._on_precompute_fusion_changed()
        self._on_fusion_method_changed()
        if not _NAPARI_HAS_LOCKED_DATA_LEVEL:
            self.use_layer_resolution.enabled = False


    def load_layers_all(self):

        if not len(self.viewer.layers):
            notifications.notification_manager.receive_info(
                'No images in the layer list.'
            )
            return

        self.load_layers(self.viewer.layers)


    def load_layers_sel(self):

        if not len(self.viewer.layers.selection):
            notifications.notification_manager.receive_info(
                'Select layers from the layer list (mutliple using shift / %s'\
                    %('control' if ('command' in sys.platform) else 'shift')
            )
            return

        self.load_layers(self.viewer.layers.selection)


    def load_layers(self, layers):

        layers = list(layers)
        previews = [l for l in layers if isinstance(l, Image)
                    and _mosaic.MOSAIC_KEY in l.metadata]
        if previews and len(previews) != 1:
            notifications.show_warning('Select one mosaic dataset at a time.')
            return
        self.reset()
        self.viewer.layers.unlink_layers()

        if previews:
            if any(isinstance(l, (Image, Labels))
                   and l not in previews and l not in self._editing_layers
                   for l in layers):
                notifications.show_info(
                    'Loading mosaic source tiles only; other image layers '
                    'are not included.')
            self._mosaic_layer = previews[0]
            self.msims = self._mosaic_layer.metadata[_mosaic.MOSAIC_KEY].tiles
            self.layers_selection.choices = sorted(self.msims)
            self.all_layers_multiscale = True
            self.load_metadata()
            self.show_tile_outlines.enabled = True
            self.show_chunk_grid.enabled = True
            self.edit_tiles.enabled = True
            return

        layers = [l for l in layers if isinstance(l, (Image, Labels))]

        if len(layers) == 0:
            notifications.notification_manager.receive_info(
                'No compatible layers selected or available.'
            )
            return

        self.input_layers = layers
        self.layers_selection.choices = sorted([l.name for l in layers])

        # load in layers as msims
        for l in self.input_layers:
            msim = viewer_utils.image_layer_to_msim(l, self.viewer)
            
            # Reject layers with more than one channel ('c' is always a dim now)
            if msim['scale0/image'].sizes.get('c', 1) > 1 and not _rgb.is_rgb(msim):
                notifications.notification_manager.receive_info(
                    "Layer '%s' has more than one channel. Consider splitting the stack (right click on layer -> 'Split Stack')." %l.name
                )
                self.layers_selection.choices = []
                self.reset()
                return
            
            msim = msi_utils.ensure_dim(msim, 't')
            self.msims[l.name] = msim

        # Track whether all input layers are multiscale to decide fusion output type
        self.all_layers_multiscale = all(l.multiscale for l in self.input_layers)

        sims = [msi_utils.get_sim_from_msim(msim) for l.name, msim in self.msims.items()]

        number_of_channels = len(np.unique([
            _utils.get_str_unique_to_ch_from_sim_coords(sim.coords)
                for sim in sims]))
        
        if len(layers) and number_of_channels > 1:
            self.link_channel_layers(layers)

        if len(layers) / number_of_channels > 1:
            self.link_view_layers(layers)

        # if loaded layer changes, update msim
        for l in self.input_layers:
            l.events.connect(self.watch_layer_changes)

        self.load_metadata()


    def watch_layer_changes(self, event):
        """
        Watch user-initiated layer transform changes and update stored parameters.

        - Pre-registration or showing Original: do nothing here; transforms are
          captured at registration/fusion time via _capture_layer_transforms_to_msims.
        - Post-registration, showing Registered: live-update affine_registered for
          the current timepoint only, leaving other timepoints unchanged.
        """
        if self._updating_viewer:
            return

        if event.type not in ['affine', 'scale', 'translate', 'rotate', 'shear']:
            return

        l = event.source
        if l.name not in self.msims:
            return
        if self._edit_snapshot is not None:
            initial = self._edit_initial_transforms[l.name]
            if not np.allclose(initial, _layer_transform(l)):
                self._edit_dirty = True

        # Post-registration + showing Registered: live update current tp
        if ((self._edit_snapshot is not None
             or self.visualization_type_rbuttons.enabled) and
                self.visualization_type_rbuttons.value == CHOICE_REGISTERED):
            self._update_registered_param_for_current_tp(l)


    def link_channel_layers(self, layers, attributes=('contrast_limits', 'visible')):
        """
        Link the following attributes of channel layers:
          - contrast_limits
          - visible
        """

        # link channel layers
        from napari.experimental import link_layers

        sims = {l.name: msi_utils.get_sim_from_msim(self.msims[l.name])
                for l in layers}

        channels = [_utils.get_str_unique_to_ch_from_sim_coords(sim.coords) for sim in sims.values()]
        for ch in channels:
            ch_layers = list(_utils.filter_layers(layers, sims, ch=ch))

            if len(ch_layers):
                link_layers(ch_layers, attributes)


    def link_view_layers(self, layers, attributes=('affine', 'scale', 'translate', 'rotate', 'shear')):
        """
        Link the following attributes of layers that share the same view:
          - affine
          - scale
          - translate
          - rotate
        """

        # link tile layers
        from napari.experimental import link_layers

        sims = {l.name: msi_utils.get_sim_from_msim(self.msims[l.name])
                for l in layers}

        views = [_utils.get_str_unique_to_view_from_layer_name(l.name) for l in layers]
        for view in views:
            view_layers = list(_utils.filter_layers(layers, sims, view=view))

            if len(view_layers):
                link_layers(view_layers, attributes)


    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.Type.ParentChange:
            parent = self.parentWidget()
            while parent is not None and not isinstance(parent, QDockWidget):
                parent = parent.parentWidget()
            dock = getattr(self, '_dock_widget', None)
            if dock is not None and dock is not parent:
                self._cancel_tile_edits()
                self._disconnect_callbacks()
                dock.removeEventFilter(self)
            self._dock_widget = parent
            if parent is not None:
                parent.installEventFilter(self)
                self._reconnect_callbacks()
        return result

    def eventFilter(self, watched, event):
        if watched is self._dock_widget:
            if event.type() == QEvent.Type.Close:
                self._cancel_tile_edits()
                self._disconnect_callbacks()
            elif event.type() in (QEvent.Type.Show, QEvent.Type.ShowToParent):
                self._reconnect_callbacks()
        return super().eventFilter(watched, event)

    def _reconnect_callbacks(self):
        if not self._callbacks_disconnected:
            return
        self.viewer.dims.events.current_step.connect(self.update_viewer_transformations)
        self._camera.events.zoom.connect(self._update_overlay_widths)
        self.viewer.layers.events.inserted.connect(self._keep_tile_outlines_on_top)
        self.viewer.layers.events.reordered.connect(self._keep_tile_outlines_on_top)
        for layer in self.input_layers:
            layer.events.connect(self.watch_layer_changes)
        self._callbacks_disconnected = False
        self._keep_tile_outlines_on_top()
        self._update_overlay_widths()

    def _disconnect_callbacks(self):
        """Release model callbacks without accessing any Qt controls."""
        if self._callbacks_disconnected:
            return
        self._callbacks_disconnected = True
        self.viewer.dims.events.current_step.disconnect(self.update_viewer_transformations)
        self._camera.events.zoom.disconnect(self._update_overlay_widths)
        self.viewer.layers.events.inserted.disconnect(self._keep_tile_outlines_on_top)
        self.viewer.layers.events.reordered.disconnect(self._keep_tile_outlines_on_top)
        for layer in (*self.input_layers, *self._editing_layers):
            layer.events.disconnect(self.watch_layer_changes)
        if self._edit_snapshot is not None:
            self.msims.update(self._edit_snapshot)
            self._edit_snapshot = None

    def closeEvent(self, event):
        self._cancel_tile_edits()
        self._disconnect_callbacks()
        super().closeEvent(event)

if __name__ == "__main__":

    import napari
    from multiview_stitcher.sample_data import get_mosaic_sample_data_path

    filename = get_mosaic_sample_data_path()

    viewer = napari.Viewer()
    
    wdg = StitcherQWidget(viewer)
    viewer.window.add_dock_widget(wdg)
