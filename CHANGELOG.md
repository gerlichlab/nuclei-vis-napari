# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [v0.6.0] - 2026-12-11

### Added
* Read the nuclear masks CSVs as looptrace 0.27.0 writes them, as well as those of earlier versions. 0.27.0 renamed the columns, `label` to `nucleus_id` and `yc`, `xc` to `y_center_px`, `x_center_px`, and dropped the unnamed row number before them. The plugin read the first column as the index, which made `nucleus_id` the index, so reading the nuclei raised a `KeyError`. A CSV is now read without an index column, and with whichever of the two sets of names it has; an earlier CSV's row number is read as a column that nothing selects. A CSV with neither set raises a `ValueError` that names the file, its columns and the two sets.
* Find the nuclear masks CSVs in the folder looptrace 0.27.0 publishes them in, `nuclear_masks_visualization`. The plugin looked only for `nuclear_masks_visualisation`, as looptrace 0.26 named it, and `_nuclear_masks_visualisation`, as older versions did, and so declined a 0.27.0 `B03_NUCLEI_SEGMENTATION` folder. All three names are accepted; if more than one is present, the first in that order is read.

### Changed
* The example that ships with the plugin, `examples/images__example_1`, is laid out as looptrace 0.27.0 publishes `B03_NUCLEI_SEGMENTATION`, with the same nuclei as before: its CSVs are in `nuclear_masks_visualization`, with the columns `nucleus_id`, `y_center_px` and `x_center_px`. Its earlier CSVs, in `_nuclear_masks_visualisation` with an unnamed row number before `label`, `yc` and `xc`, are kept as the tests' legacy data, so the older layouts are still read in the tests, which check the values read from each layout. The user guide points to the example.
* A folder holding some, but not all, of the three subfolders is refused at WARNING, where it was refused at DEBUG, which napari prints only when started with `-vv`. napari said only that no reader was available, so a looptrace release that renamed a subfolder, as 0.27.0 did, looked like a broken plugin. The message names the missing subfolder under each name it is accepted under: `nuclear_masks_visualization (or nuclear_masks_visualisation or _nuclear_masks_visualisation)`. A folder holding none of them is still declined at DEBUG, since napari asks every plugin about every folder dropped.
* The user guide says that a mask store may hold more than the masks at `0`, and that the rest is ignored, such as the `z_extent` group in which looptrace keeps each nucleus' extent in z for 3D nuclear membership ([looptrace issue 519](https://github.com/gerlichlab/looptrace/issues/519)). The masks are shown in 2D, and a test checks that the group changes nothing drawn.
* The Nix shell refuses any system but macOS as it is evaluated, before anything is built, saying that the development shell and viewing with napari are supported on macOS only. napari and PyQt6 were already installed on macOS only, and the developers and users are on macOS. A new Platforms section of the README says so, and that CI still runs the tests on Linux, macOS and Windows, without napari on the first and last. To view looptrace's outputs, looptrace's own Nix shell on macOS installs napari with all three plugins and napari-ome-zarr.

### Removed
* `NuclusDataKey`, which named only the columns before looptrace 0.27.0. `NUCLEAR_MASKS_COLUMN_SETS` holds both sets, as `NuclearMasksColumns`, and `read_nuclear_masks_csv` reads a CSV.

## [v0.5.0] - 2026-11-04

### Added
* Support for Python 3.14, alongside 3.12 and 3.13, as gertils v0.9.0 allows it. CI runs the tests, the formatting check and the linting on all three.
* Support for napari 0.10 on macOS: the plugin allows napari 0.5 to 0.10. In napari 0.10, the example folder opens with its image, masks and points, on Python 3.12 and 3.14.

### Changed
* Depend on `gertils` v0.9.0, which no longer depends on numpydoc_decorator and allows Python 3.14.
* The lock is updated to the newest releases, among them napari 0.10.0, npe2 0.10.1 and PyQt6 6.12.

### Removed
* The dependency on numpydoc_decorator, whose newest release allows only Python below 3.14. See [looptrace issue 584](https://github.com/gerlichlab/looptrace/issues/584). Each docstring its `@doc` wrote when a module was imported is now written in the source, so ruff's docstring rules check it and an editor shows it. A test checks what `@doc` checked as it wrote them: that each Parameters section names the parameters, or a dataclass's fields, in order, with their defaults. Four summaries that `@doc` wrapped over two lines take one line, and `get_reader`'s summary no longer starts with "This is", which ruff's docstring rules refuse. Where `@doc` expanded a type from an annotation, the docstring names the type alias instead: `PathOrPaths` for `get_reader`'s path, `Reader or None` for what it returns, and `PixelArray` for the images and masks of `NucleiVisualisationData` and for `max_project_z`. The type information for numpydoc_decorator in `typings/` goes too, with ruff's ignores for it. With gertils v0.9.0, which drops it too, it leaves the lock.

### Fixed
* When the images or masks of the fields of view differ in shape, the error names the field of view, instead of its position among them counted from 0: with fields of view 1, 3 and 7, a mismatch in 7 said "FOV 2". `build_layers`' docstring names the `ValueError` it raises for no fields of view.

## [v0.4.0] - 2026-11-02

### Added
* Support for Python 3.13, alongside 3.12. gertils v0.8.0 and the rest of the dependencies allow it, and CI runs the tests, the formatting check and the linting on both versions.
The lock takes `numpydoc_decorator` 2.3.0 on both, since 2.2.1 declares itself incompatible with 3.13. Nothing resolves differently between the two.
The Nix shell stays on 3.12, and ruff targets it, as the lower of the two.

### Changed
* Depend on `gertils` v0.8.0, which requires zarr 3, and whose `read_zarr` reads zarr format 3 as well as format 2: the plugin opens nuclei images and masks in either format.
See [looptrace issue 579](https://github.com/gerlichlab/looptrace/issues/579), which moves looptrace to zarr 3.
* Type-check with `pyright` instead of `mypy`, as looptrace, gertils and spotfishing do. The package is checked strictly and the tests at the standard level.
* Format at ruff's default line length of 88, where it was 100, as in the other repositories behind looptrace.
* ruff 0.7.4 -> 0.17.3 and pyright 1.1.411 -> 1.1.414, the newest releases, as in looptrace, gertils and the other plugins. The configuration names the rules that ruff renamed (`TC002`, `TC003`), no longer names those it removed (`ANN101`, `ANN102`), and ignores two that every rule now brings in: a copyright notice in each file (`CPY001`), as the LICENSE covers them all, and `X | None` for `Optional[X]` (`UP045`), which ruff split out of `UP007`, already ignored. pyright 1.1.414 finds nothing new. The casts of a layer raise their error themselves, instead of calling a method that raises it, so the six comments that suppressed ruff's and pyright's reports about it go; two `noqa` comments named a rule ruff no longer has (`PD901`); and the two classes that are unhashable on purpose, as they define `__eq__` without `__hash__`, tell ruff so (`PLW1641`). Four files are reformatted by ruff's newer style.

### Removed
* Support for napari 0.4 on macOS: nuclei-vis-napari allows napari 0.5 to 0.9. napari 0.4.19.post1 requires numpy below 2, while the zarr and numcodecs this release is tested with need numpy 2. looptrace kept napari 0.4.19 by holding numpy below 1.25, which it can't with gertils v0.8.0, as that requires numpy 1.26. The plugin uses nothing that napari 0.5 changed.
* Support for Python 3.11. The floor is Python 3.12, which gertils v0.8.0 and the newest releases of numpy, zarr and numcodecs all need, and which looptrace already requires.

### Fixed
* The Nix shell provides Node.js, which the pyright package from PyPI runs on, as the shells of gertils, spotfishing and looptrace-regionals-vis do. Without it, pyright downloads its own Node.js, which can fail, as it did on Linux in looptrace-loci-vis' shell (gerlichlab/looptrace-loci-vis#19).

## [v0.3.0] - 2026-10-13

### Changed
* Depend on `gertils` v0.7.0, whose `find_single_path_by_fov` reads a field of view from a file name more strictly. The names this plugin looks for are read as before.
* Drop support for Python 3.10, which gertils v0.7.0 no longer supports: nuclei-vis-napari requires Python 3.11 or 3.12, and no longer depends on `importlib_resources`.
* Allow napari 0.5 to 0.9 on macOS, as well as 0.4.19.post1, where it was pinned at 0.4.19.post1. napari 0.9 needs Python 3.11 or later. The plugin's own lock and macOS CI use napari 0.9.2; looptrace, which holds numpy below the 1.25 that napari 0.9 needs, keeps 0.4.19.
* The Nix shell uses nixpkgs 26.05, with Poetry 2, and `poetry.lock` is in Poetry 2's format.
* CI installs the newest Poetry, as it already did: the `poetry-version` the workflows set, `1.7.1`, is not an input of the action that installs Poetry, so it had no effect. Each CI job caches its environment separately, per Python.

## [v0.2.0] - 2026-09-22

### Added
* Read nuclei data as published by the `looptrace` pipeline: drop the `B03_NUCLEI_SEGMENTATION` folder of an analysis into Napari.

### Changed
* The nuclear masks visualisation subfolder may be named `nuclear_masks_visualisation` (as now published by `looptrace`) or `_nuclear_masks_visualisation` (older `looptrace`); the former is preferred when both are present.
* A folder is read only when all three subfolders describe at least one field of view IN COMMON. Previously the three had merely to exist, so a folder whose subfolders covered different fields of view -- a run restricted with `selected_fovs`, or subfolders assembled by hand from different analyses -- was accepted and then failed inside `numpy.stack` on an empty list, naming neither fields of view nor the folder. It is now declined, with the data-file count per subfolder.
* A refusal names the subfolder that is missing rather than listing all three, and says so when it is `nuc_images`: for a while the common case will be an analysis folder produced before `looptrace` published that output, where everything else is present and correct.
* Napari's routing of a dropped folder to this reader is now tested through `npe2`'s own dispatch rather than only by calling `get_reader`. That routing is what makes the documented promise true -- the folder's NAME does not matter -- and it rests on `accepts_directories`, which no test previously exercised. `napari.yaml` now records why `filename_patterns` is vestigial here and must not be widened to `'*'`, which would offer this plugin for every file dropped into napari only for `get_reader` to decline it.
* A folder is scanned once during reader selection rather than four times: the per-field-of-view listing is computed once and both the usability check and its failure message are derived from it.

### Fixed
* `get_reader` declines, rather than raising, when the folder cannot be examined -- an exception during napari's reader selection is a crash rather than a decline that hands the drop to the next plugin. Two cases: filenames giving two names to one field of view (`P1.zarr` beside `P0001.zarr`, both parsing to 1), and a folder the filesystem will not describe, whether a subfolder that exists but cannot be listed or a stale handle on a network mount. The second was reachable before this release too, at parse time.
* A folder that has all three subfolders but still cannot be read is refused at WARNING rather than DEBUG. Such a folder is almost certainly the one that was meant, and napari reports only "no reader available", which hid a cause the user could act on. Refusals of folders that are not nuclei data at all stay silent, since every plugin is asked about every drop.

### Removed
* `NucleiDataSubfolders.relpaths` and `NucleiDataSubfolders.all_present_within`, both without callers once a refusal stopped listing all three subfolders.

## [v0.1.9] - 2025-11-04

### Changed
* Depend on latest (v0.6.1) version of `gertils`

## [v0.1.8] - 2025-04-01

### Changed
* Switch to Poetry for the project build

## [v0.1.7] - 2025-03-28

### Changed
* Pin version of `ruff` to latest (v0.7.4) which still will work with downstream project using Poetry v1.8.4 or earlier. 
See [Github discussion](https://github.com/astral-sh/ruff/issues/14681).

## [v0.1.6] - 2025-03-26

### Changed
* Pin version of `ruff` to latest (v0.8.0) which still will work with downstream project using Poetry v1.8.4 or earlier. 
See [Github discussion](https://github.com/astral-sh/ruff/issues/14681).

## [v0.1.5] - 2025-03-22

### Changed
* Bump version of `gertils` dependency to v0.6.0.

## [v0.1.4] - 2024-11-21

### Changed
* Use newest version of `gertils` (v0.5.1).

## [v0.1.3] - 2024-11-21

### Changed
* Bump up dependencies of `gertils` and `numpydoc_decorator`.
* Support Python 3.12.

## [v0.1.2] - 2024-05-03

### Added
* This release is strictly to add a lot of tests and to comply with formatting and linting checks.

## [v0.1.1] - 2024-04-19

### Changed
* Bump up version of `gertils`.

## [v0.1.0] - 2024-04-19
 
### Added
* This package, first release
