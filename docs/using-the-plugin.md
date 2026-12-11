## Viewing nuclei
First, check the general information about [installation and environment](./README.md#installation-and-environment).

### Quickstart
To visualise the nuclear masks, you need to __drag-and-drop a folder__ into an active Napari window, and choose `nuclei-vis-napari` if Napari asks which plugin to use.

For output of the `looptrace` pipeline, that folder is the nuclei segmentation block of the analysis you want to inspect:
```
[PATH_TO_EXPERIMENT]/Analysis_<NNN>_<timestamp>/B03_NUCLEI_SEGMENTATION/
├── nuc_images/P0001.zarr ...
├── nuc_masks/P0001.zarr ...
└── nuclear_masks_visualization/P0001.nuclear_masks.csv ...
```
`looptrace` before 0.27.0 named the last folder `nuclear_masks_visualisation`, which works as well.
Each analysis folder holds its own segmentation (with its own parameters), so drop the `B03_NUCLEI_SEGMENTATION` folder of the particular analysis you want to view.

To try the plugin without an analysis, drop the example it ships with, [`nuclei_vis_napari/examples/images__example_1`](../nuclei_vis_napari/examples/images__example_1): two fields of view, laid out as `looptrace` 0.27.0 publishes `B03_NUCLEI_SEGMENTATION`.

In general, the name of the folder to drop doesn't matter (e.g., `images_all`, as produced by older versions of `looptrace`, works too), but that folder must...
<a href="subfolders-structure"></a>
* contain __three subfolders__ (_note_: there may well be many _more_ contents, but the following three items _must_ be present):
    * `nuc_images`: images (2D), used as input to image segmentation to find nuclei
    * `nuc_masks`: "images" (2D), encoding the subregions of each image deemed to be nuclei. 0 a non-nuclear pixel while positive integer indicates membership of the pixel in a particular nucleus (corresponding to a `nucleus_id` value, or `label` from `looptrace` before 0.27.0, in the corresponding points/labels file for the particular field of view in question).
    * `nuclear_masks_visualization` (or `nuclear_masks_visualisation`, as `looptrace` before 0.27.0 named it, or `_nuclear_masks_visualisation`, as named by older versions of `looptrace`): table-like files (CSV), for now, with a `nucleus_id` column indicating _which_ nucleus a record represents, and `y_center_px` and `x_center_px` columns giving y- and x-coordinates, respectively, for the centroid of a particular nuclear region. `looptrace` before 0.27.0 named these columns `label`, `yc` and `xc`, and the plugin reads those too. If more than one of the three names is present, the first in this order is used.

### What you should see
A Napari window with a single slider (corresponding to field of view) should result, with three layers with names along the lines of "images" or "max_z_projection", "masks", and "labels". 

The fields of view displayed will be those for which all three files (image, masks, and points/labels) were present in the [three subfolders](#subfolders-structure). For example, a run restricted to a subset of fields of view (`selected_fovs`) may have more nuclei images than masks; only the fields of view with masks will be shown. The `napari` slider is just a 0-based index, so fields of view are relabeled as a contiguous sequence of integers beginning from 0, regardless of how they were initially labeled. This is why it's generally advisable (and how should be done by `looptrace`) to have the same fields of view in each subfolder, numbered as a contiguous subinterval of the natural numbers.

### Key point: dimensionality of nuclei images
In most versions of the software, `looptrace` should give you `nuc_images` that are two-dimensional; this should work well out-of-the-box with this plugin.
If, however, you're using data from an older version, or are using nuclei images from a different software, you should be aware of the implications of the dimensionality of images you're providing.

__Dimensionality...__
* _< 2 or > 5_: this won't work
* _4 or 5_: if 5D, the first dimension must be trivial (length 1); the second dimension will also need to be trivial, or you'll need to indicate which channel is for nuclei staining by setting the value of `LOOPTRACE_NAPARI_NUCLEI_CHANNEL_ENV_VAR` to the appropriate (0-based) integer value, e.g. by saying `LOOPTRACE_NAPARI_NUCLEI_CHANNEL_ENV_VAR=0` in the command with which you start Napari.
* _3_: all good; first dimension is either trivial (length 0), or will be collapsed by taking max-projection along it
* _2_: all good; this is the expectation/default.

### Other details and troubleshooting
* If napari says that no reader is available for a folder holding some of the [three subfolders](#subfolders-structure), the plugin says why, as a warning, in the terminal from which napari was started: a subfolder that is missing, or under a name the plugin doesn't know, no field of view in all three, or a folder it can't list. A folder holding none of the three is declined without a word, since napari asks every plugin about every folder dropped; started as `napari -vv`, napari prints why for that too.
* Each relevant file, regardless of which kind of data are inside, should have a basename like `PXXXX`, where `XXXX` corresponds to the 1-based integer index of the field of view, left-padded with zeroes, e.g. P0001.
* Each image or masks file should have a `.zarr` extension.
* Each points/labels file should have a `.nuclear_masks.csv` extension.
* Each `.zarr` should either be an array itself, or be a group with the array in a single `0` subfolder. Either zarr format will do: format 2 marks an array with `.zarray` and a group with `.zgroup`, format 3 marks both with `zarr.json`. Anything else in a group is ignored, such as the `z_extent` group in which `looptrace` keeps each nucleus' extent in z for 3D nuclear membership: the masks are shown in 2D.
* In general, you probably want the fields of view to match up among the three types of files involved (images, masks, points/labels), and to be numbered $1, 2, ..., N$, $N$ being the number of fields of view in your experiment (or whatever subset of the experiment you want to visualise). 
* Each image or masks ZARR should in general be 2D or 5D, each of the first three axes having length 1 if 5D.
* Each points/labels file should have the columns `nucleus_id` (unique per row, natural numbers), then `y_center_px` and `x_center_px` as nonnegative real numbers giving 2D coordinates of nucleus center, as `looptrace` 0.27.0 writes it. A file from an earlier `looptrace`, with a first column unnamed, just as row index, and then `label`, `yc` and `xc`, is read too. Any other column is ignored.

### Frequently asked questions (FAQ)
1. Why __max z projection__?\
    `looptrace` typically does nuclei detection/segmentation in 2D rather than 3D, as in initial testing 3D took substantially more computational time and resources for little gain. Thus, we visualise in 2D what was originally a 3D image ($z$-stack), and to do so we use max projection in $z$ dimension.
