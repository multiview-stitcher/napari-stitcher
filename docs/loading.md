
# Loading images

`napari-stitcher` can stitch any image layers that are loaded into napari. You can load images into napari by dragging and dropping files into the viewer, or by using the `File > Open Files` menu.

!!! note "Multi-channel data"
    We recommend using the napari reader plugin `napari-aicsimageio` for loading individual image layers into napari. This is especially useful for multi-channel data, as it automatically names the layers according to the [naming convention](naming_convention.md) used by `napari-stitcher`.

Additionally, the `napari-stitcher` reader supports CZI mosaics containing multiple pre-positioned tiles. If more than one scene is present, you'll be prompted to select a scene to load.

## Lazy CZI mosaic preview

Opening a CZI with the `napari-stitcher` reader creates **one multiscale mosaic
preview**, rather than one image layer per tile. The original tiles, acquisition
channels and positions remain separate internally. Multiple acquisition channels
can be selected using the preview's leading channel slider.

CZI channel names are optional. If a channel has no non-empty `Name`, the reader
uses its metadata `Id` (for example, `Channel:1`), or `Channel N` with a zero-based
index when no ID is available, and logs a warning. Duplicate labels receive
index suffixes to keep acquisition channels distinct from each other and from
RGB pixel samples.

Choose **napari-stitcher** when napari asks which reader to use. Open **Plugins >
napari-stitcher > Stitcher**, then load the preview using **Load layers:
Selected** or **All** in the Stitcher widget.
Registration and fusion operate on the original tiles, not on the preview.
If the plugin was updated while napari was running, restart napari first.

The **Display** section groups the preview mode and overlay controls vertically
to leave more room for the image canvas.
Both overlay checkboxes are off by default and become available after loading
the preview into the widget. Showing boundaries does not require editing mode.

- **Show tile outlines** adds one shapes layer showing tile boundaries.
  While the plugin is active, this layer stays at the top of the layer list,
  above newly added images, editing tiles, and the chunk grid.
- **Show chunk grid** shows the highest-resolution preview's storage chunks,
  not the original acquisition tiles. Both overlays keep a constant screen
  line width when zooming; their boundaries stay at the same world positions.
- **Original / Registered** updates the composite preview using the corresponding
  tile transforms. If only some timepoints were registered, the remaining
  timepoints are shown at their original positions, with a notification.
  Registered fusion requires valid registrations for every selected timepoint.

Manual positioning is optional and lives under **Advanced: manual tile
positioning**. Click **Edit tile positions...** to choose individual source
tiles, even though napari shows one composite layer. Alternatively, preselect
tiles in **Loaded tiles** at the top of the Stitcher widget, not napari's layer
list, before clicking the button. Use Ctrl/Shift to select multiple tiles.
Only selected tiles and their channel partners become image layers.
**Apply changes** saves their positions; **Cancel** discards the editing
session, including registered-position edits across timepoints. Applying without
moving anything, or cancelling, restores the existing preview without rebuilding
its pyramid. Registration, fusion, and dataset loading are disabled during editing.

Editing **Registered** positions starts with the currently selected timepoint's
transform. You can switch timepoints during the session: each timepoint retains
its edits, and **Apply changes** keeps them without changing untouched timepoints.
Translations, rotations, scaling, and shear are saved, including edits made
through napari's individual transform controls.

Closing or removing the plugin dock cancels unapplied edits, removes temporary
editing layers, and restores the preview. Reopening a hidden dock reconnects the
plugin controls. Closing napari also discards unapplied edits; shutdown cleanup
does not read destroyed Qt controls.

Pixel data are Dask-backed. Building the reader result does not decode image
planes or scan them for contrast limits. The preview has fixed dtype-based
contrast limits (0 to 1 for floating-point data); adjust them in napari as needed.
When available, CZI's component bit count sets the integer contrast range
(for example, 0 to 16383 for 14-bit camera data stored as RGB48).
At the original tile positions, the preview reads **native CZI pyramid
subblocks** when available, at their stored resolution. It does not expand an
overview back to full resolution or re-fuse the original tiles just to zoom out.
Only intersecting subblocks are decoded; additional small display levels are
derived lazily from the coarsest stored overview. At full resolution and the
original positions, intersecting source pixels are assembled in small display
chunks, averaging overlaps without building a whole-mosaic fusion graph.

A thread-safe, process-wide **256 MiB LRU pixel cache** shares decoded subblocks
and assembled native-preview chunks between requests. Revisiting a cached region
avoids decompression; concurrent requests for the same block share one read.
The limit covers retained pixels, not in-flight decoding or napari's own memory.
Blocks larger than the cache budget are read but not retained. Reopening a file
creates new cache keys so pixels from a previous opening are not reused.

Stored mosaic overviews already contain the original tile arrangement. After
registration or manual positioning, the preview therefore renders the
transformed original tiles instead of showing an outdated native overview.
Files without usable native pyramids use the same fallback. These display
levels are rendered directly at their output resolution, not by first computing
the full-resolution fused image; full-resolution subblock decoding is cached
as well. Incomplete or unaligned stored overview levels are skipped with a log
warning. CZI compression can require decoding an entire subblock even for a
small requested region. Registration and final fusion always use the original
tiles, never the precomposited display overviews.

### RGB pixel types

CZI RGB/RGBA pixel samples are preserved separately from acquisition channels.
RGB previews and fused results are true sample-last napari RGB layers, not
pseudocolored scalar images. Registration uses lazy RGB luminance (ignoring alpha)
and applies the same transforms to every sample and acquisition channel.
ZSTD1-compressed 16-bit tiles are byte-reassembled before interpreting their
pixel values, including files using high/low-byte preprocessing.

To keep fusion lazy as well as reading, uncheck **Pre-compute fusion**. With it
enabled, fusion writes all samples to disk before adding the result to napari.

To reopen a fused RGB `.ome.zarr` directory, choose the **napari-stitcher**
reader (restart napari after updating the plugin). It recognizes the RGB marker
saved by Stitcher and returns one lazy, multiscale RGB/RGBA layer, including for
previously exported stores. The generic **napari-ome-zarr** reader instead
interprets the stored sample axis as separate scalar channels.
Unmarked OME-Zarr datasets still use their usual reader; three acquisition
channels are not automatically treated as RGB.

CZI previews, editing tiles, overlays and fused images declare their spatial
units as micrometers, matching the fusion's OME-Zarr metadata. Reopened RGB
exports retain the stored spatial units. This avoids mixed pixel/micrometer
warnings when displaying them together. Unrelated pixel-only layers can still
cause napari's inconsistent-units warning.

For scripts that need individual tile layers instead of a preview:

```python
from napari_stitcher._reader import read_mosaic

layers = read_mosaic("mosaic.czi", scene_index=0, show_tiles=True)
```

Image files / napari layers to stitch can be 2D/3D(+time).

!!! note "Selecting a reader plugin"
    After dropping an image file onto napari or by using the `File > Open Files` menu, you can select the reader plugin to use.
