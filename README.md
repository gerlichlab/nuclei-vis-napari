# nuclei-vis-napari
[![CI - Test](https://github.com/gerlichlab/nuclei-vis-napari/actions/workflows/tests.yaml/badge.svg)](https://github.com/gerlichlab/nuclei-vis-napari/actions/workflows/tests.yaml)
[![Formatting](https://github.com/gerlichlab/nuclei-vis-napari/actions/workflows/format.yaml/badge.svg)](https://github.com/gerlichlab/nuclei-vis-napari/actions/workflows/format.yaml)
[![Linting](https://github.com/gerlichlab/nuclei-vis-napari/actions/workflows/lint.yaml/badge.svg)](https://github.com/gerlichlab/nuclei-vis-napari/actions/workflows/lint.yaml)

Visualisation (in Napari) of nuclei from looptrace

Please refer to the [docs](./docs) for usage and/or development information.

## Platforms
Viewing nuclei with napari, and the Nix development shell, are supported on macOS only.
* On Linux, or any other system but macOS (Nix itself runs on Windows only within WSL, as Linux), `nix-shell` stops at once with a message saying so, before anything is built or installed.
* napari and PyQt6 are installed on macOS only: `pyproject.toml` marks them `sys_platform == 'darwin'`, so installing the plugin elsewhere gives the reader code without napari.
* CI still runs the tests on Linux, macOS and Windows; on Linux and Windows, without napari.

To view looptrace's outputs, use [looptrace](https://github.com/gerlichlab/looptrace)'s own Nix shell on macOS, which installs napari with all three looptrace plugins (this one, looptrace-loci-vis and looptrace-regionals-vis) and napari-ome-zarr.
