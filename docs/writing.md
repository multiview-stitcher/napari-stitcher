
# Saving fused images

Select the fused image layer(s) and press Ctrl/Command + S or use the `File > Save Selected Layers`. When using the `napari-stitcher` writer plugin, you can save all channel layers as a single tif file.

!!! note "Selecting a writer plugin"
    In the save dialog, you can select the writer plugin to use.

## RGB results

Fused RGB/RGBA layers remain true RGB images in napari. Saving them with the
`napari-stitcher` writer creates tiled OME-TIFF with RGB photometric interpretation
and three or four samples per pixel. Export streams image tiles instead of
materializing the complete mosaic. Multiple RGB acquisition-channel layers can
be saved together when their grids, shapes and dtypes match; save scalar and RGB
layers separately.

Pre-computed Zarr output stores RGB components along the stitcher's internal
channel axis (`R`, `G`, `B`, optionally `A`). The store's
`napari_stitcher_rgb_channel` and `napari_stitcher_sample_order` attributes record
their interpretation. Other Zarr readers may display these as separate channels
unless they understand that metadata; use RGB OME-TIFF for sample-interleaved
interchange.

## Pre-computed fusion output

With **Pre-compute fusion** enabled, **Fusion output folder** selects a parent
folder, not the output store itself (missing folders are created). Each run
writes to a new `fusion_<date>-<time>_<random>` subfolder containing
`channel_0.zarr`, `channel_1.zarr`, etc. (`.ome.zarr` for multiscale results),
following the loaded channel order. The run folder is shown in a notification.

Existing files, including earlier fusion results, are never deleted or
overwritten.

Leave the folder empty to use temporary storage, which is removed when the
widget is closed. Save important results to a persistent location.
