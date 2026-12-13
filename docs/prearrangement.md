# Prepositioning tiles

!!! note "Prepositioning tiles"
    As a starting point for registration, `napari-stitcher` uses the positions of the layers as they are shown in napari.

There are two ways to preposition the layers in napari:

### 1. Manual positioning

You can manually position the tiles by dragging and dropping them in the viewer. This is useful when you have a small number of tiles and you want to freely position them.

#### CZI mosaic preview

A CZI mosaic preview is one composite image: transforming it moves the entire
mosaic, not an individual tile. To edit source-tile positions:

1. Open the CZI with the **napari-stitcher** reader and load its preview into the
   **Stitcher** widget using **Load layers: Selected** or **All**.
2. Enable **Advanced: manual tile positioning**, then click **Edit tile
   positions...**. If no tiles are selected yet, a source-tile chooser opens.
   Select the tiles to move (Ctrl/Shift for multiple), then confirm with **OK**.
   You can also preselect tiles in **Loaded tiles** at the top of the Stitcher
   widget, not in napari's layer list. The composite can stay as one layer;
   splitting it is not necessary.
3. Only selected tiles and their channel partners become image layers; the
   composite preview is temporarily hidden.
4. Select an editing image layer in napari and use its transform tool to move it.
   The yellow **Tile outlines** overlay stays above the image layers; it is not
   the layer to transform. Rotation, scaling, and shear are supported as well.
5. Click **Apply changes** to save positions or **Cancel** to discard them.
   Cancelling or applying an unchanged session reuses the existing preview.
   Applying changed positions rebuilds the preview and can take longer.

Registration, fusion, and dataset loading are disabled until editing finishes.
For boundary inspection alone, use **Show tile outlines** or **Show chunk grid**
under **Display**, without entering editing mode.

When editing **Registered** positions, the current timepoint's registration is
used. Switching timepoints preserves edits separately for each timepoint.
**Cancel** discards all edits from the session. Closing the plugin dock also
cancels the session and restores the preview.

!!! note "Visualization tip"
    To visualize tiles on top of each other in napari, you can set the "blending" property (in the layer controls) of all layers to "additive". Additionally, you can choose a different color for each layer to help you distinguish them.

#### 2D case

![](images/preposition.gif)

#### 3D case

<!--
for il, l in enumerate(viewer.layers):
    if l.data.shape[0] == 3:
        l.data = l.data[1]
    l.scale = [2, 0.3, 0.3][-l.data.ndim:]
    l.blending = 'additive'
    l.name = f'Layer {il} :: GFP'
viewer.layers[0].colormap = 'red'
viewer.layers[1].colormap = 'cyan'
if len(viewer.layers) > 2:
    viewer.layers[2].colormap = 'cyan'
    viewer.layers[3].colormap = 'red'
    viewer.layers[4].colormap = 'cyan'
    viewer.layers[5].colormap = 'red'
-->

!!! note "Pixel spacing"
    Make sure to set the pixel spacing of the layers in Z, Y, X correctly. You can do this by opening the console and running something like the following code:

    ```python
    for l in viewer.layers:
        l.scale = [2, 0.3, 0.3]
    ```

Install the awesome [`napari-threedee`](https://github.com/napari-threedee/napari-threedee) plugin to enable 3D positioning.

![](images/preposition3d.gif)


### 2. Aligning on a grid

The widget under Plugins->napari-stitcher->Mosaic arrangement allows you to align the layers on a grid. This is useful when you have a large number of tiles which should be placed on a regular grid. This works for 2D and 3D data.

![](images/preposition_mosaic.gif)