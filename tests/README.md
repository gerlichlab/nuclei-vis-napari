## Tests for nuclei visualisation with `napari`

The bundled example, `nuclei_vis_napari/examples/images__example_1`, is laid out as looptrace 0.27.0 publishes its nuclei segmentation. `data/legacy/_nuclear_masks_visualisation` holds its CSVs as the example shipped them before: as looptrace wrote them before 0.27.0, in the folder older looptrace wrote. The `legacy_example` fixture puts them beside the example's images and masks, which are the same in every layout, so that the older layouts stay tested.
