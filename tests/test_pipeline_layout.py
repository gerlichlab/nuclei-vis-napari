"""Tests for reading nuclei data as published by the looptrace pipeline (B03_NUCLEI_SEGMENTATION)"""

import itertools
import json
import logging
import shutil
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import zarr

from nuclei_vis_napari import data_bundles, get_package_examples_folder
from nuclei_vis_napari.data_bundles import NucleiDataSubfolders
from nuclei_vis_napari.reader import get_reader

LEGACY_EXAMPLE = get_package_examples_folder() / "images__example_1"
PIPELINE_FOLDER_NAME = "B03_NUCLEI_SEGMENTATION"
# The example's CSVs as looptrace 0.27.0 writes them.
CSVS_0_27_0 = (
    Path(__file__).parent / "data" / "looptrace_0.27.0" / "nuclear_masks_visualization"
)


@pytest.fixture
def pipeline_example(tmp_path) -> Path:
    """Rearrange the bundled example the way looptrace 0.27.0's nuclei segmentation block publishes it.

    `nuc_images/` is a plain directory of per-field-of-view stores, which is what
    the pipeline writes: checked against four published analysis folders,
    including the first produced by the code that added this output. It is NOT a
    zarr group and carries no `.zgroup`; a fixture that wrote one would be
    testing a layout the pipeline does not produce, and would keep passing if the
    reader came to depend on group metadata that real data lacks.

    The CSVs are named, and laid out, as 0.27.0 writes them, in
    `nuclear_masks_visualization/`.
    """
    root = tmp_path / PIPELINE_FOLDER_NAME
    shutil.copytree(LEGACY_EXAMPLE, root, ignore=shutil.ignore_patterns("_nuclear*"))
    shutil.copytree(CSVS_0_27_0, root / "nuclear_masks_visualization")
    return root


@pytest.fixture
def pipeline_example_0_26(tmp_path) -> Path:
    """The bundled example as looptrace 0.26 published it.

    The CSVs have their columns before 0.27.0, after an unnamed row number, in
    `nuclear_masks_visualisation/`.
    """
    root = tmp_path / PIPELINE_FOLDER_NAME
    shutil.copytree(LEGACY_EXAMPLE, root)
    (root / "_nuclear_masks_visualisation").rename(root / "nuclear_masks_visualisation")
    return root


@pytest.fixture
def pipeline_example_zarr_v3(pipeline_example) -> Path:
    """The same folder, with every store rewritten in zarr format 3.

    The bundled examples are format 2, so without this nothing in the suite
    reads the format looptrace writes from the release that moved it to zarr 3.
    A format-3 store carries `zarr.json` and never a `.zarray`, which is the
    rule `read_zarr` stopped relying on.

    Each store keeps the shape it had -- the images bare arrays, the masks
    groups holding the array at `0` -- so that both of the layouts `read_zarr`
    accepts are covered, and keeps its attributes, which real output carries.
    """
    for subfolder in (NucleiDataSubfolders.IMAGES, NucleiDataSubfolders.MASKS):
        for store in sorted((pipeline_example / subfolder.value).glob("P*.zarr")):
            _rewrite_as_zarr_v3(store)
    return pipeline_example


def _rewrite_as_zarr_v3(store: Path) -> None:
    """Replace a format-2 store with a format-3 one holding the same pixels.

    Whether the source is a bare array or a group with the array at `0` is read
    off the source rather than passed in, so the rewrite cannot quietly change
    which of the two layouts a given store presents.
    """
    node = zarr.open(str(store), mode="r")
    source_is_array = isinstance(node, zarr.Array)
    array_node = node if source_is_array else node["0"]
    data = np.asarray(array_node)
    array_attrs = dict(array_node.attrs)
    group_attrs = {} if source_is_array else dict(node.attrs)

    shutil.rmtree(store)
    if source_is_array:
        written = zarr.create_array(store=str(store), data=data, zarr_format=3)
    else:
        group = zarr.open_group(str(store), mode="w", zarr_format=3)
        group.attrs.update(group_attrs)
        written = group.create_array("0", shape=data.shape, dtype=data.dtype)
        written[:] = data
    written.attrs.update(array_attrs)


def _node_type(store: Path) -> str:
    """The `node_type` zarr format 3 records in a store's metadata."""
    return json.loads((store / "zarr.json").read_text())["node_type"]


def test_the_format_3_fixture_really_writes_format_3(pipeline_example_zarr_v3):
    """Guard the fixture, so the tests below cannot pass on format 2.

    The layouts are pinned as well as the format: without that, rewriting every
    store as a bare array would leave all the tests green while the `0` branch
    of `read_zarr`, the one this fixture exists to reach, went untested.
    """
    assert not list(pipeline_example_zarr_v3.rglob(".zarray")), (
        "A format-2 array marker survived the rewrite"
    )
    images = sorted((pipeline_example_zarr_v3 / "nuc_images").glob("P*.zarr"))
    masks = sorted((pipeline_example_zarr_v3 / "nuc_masks").glob("P*.zarr"))
    assert images, "The images subfolder held no store to check"
    assert masks, "The masks subfolder held no store to check"
    for store in images:
        assert _node_type(store) == "array", f"{store} is not a bare array"
    for store in masks:
        assert _node_type(store) == "group", f"{store} is not a group"
        assert _node_type(store / "0") == "array", f"{store} has no array at 0"


PIPELINE_EXAMPLES = [
    "pipeline_example",
    "pipeline_example_zarr_v3",
    "pipeline_example_0_26",
]


@pytest.fixture(params=PIPELINE_EXAMPLES)
def pipeline_example_any_form(request) -> Path:
    """The pipeline layout of looptrace 0.27.0, in zarr format 2 and 3, and that of 0.26.

    Neither the format nor the looptrace version that published the folder may
    change what the user sees, so the tests that say what the reader gives run
    against each rather than against one each.
    """
    return request.getfixturevalue(request.param)


def test_pipeline_layout_can_be_read(pipeline_example_any_form, wrap_path):
    folder = pipeline_example_any_form
    read_data = get_reader(wrap_path(folder))
    assert callable(read_data), f"Expected to be able to parse data from {folder}"


@pytest.fixture(params=[*PIPELINE_EXAMPLES, "legacy"])
def example_any_layout(request) -> Path:
    """Each pipeline layout, and the bundled example, as older looptrace laid it out."""
    if request.param == "legacy":
        return LEGACY_EXAMPLE
    return request.getfixturevalue(request.param)


def test_each_layout_gives_the_nuclei_and_their_centroids(example_any_layout):
    """The numbers and centroids drawn, as literals, so that no layout is checked against another.

    A point's first coordinate is the field of view's place on napari's slider,
    counted from 0: P0001 is 0 and P0002 is 1.
    """
    folder = example_any_layout
    (images, _, _), (masks, _, _), (points, params, _) = get_reader(folder)(folder)  # type: ignore[misc]
    assert np.shape(images) == (2, 2044, 2048)
    assert np.shape(masks) == (2, 2044, 2048)
    properties = cast("dict[str, list[int]]", params["properties"])
    assert properties["nucleus"] == [*range(1, 23), *range(1, 19)]
    points = cast("list[list[float]]", points)
    assert len(points) == 22 + 18
    assert points[0] == [0, 49.335786212238574, 1047.4457784663052]
    assert points[21] == [0, 1847.617571884984, 1838.7268370607028]
    assert points[22] == [1, 147.46094839609484, 47.343793584379355]
    assert points[-1] == [1, 1759.2978596908442, 1971.8495838287752]


def _assert_same_layers_as_legacy_layout(folder: Path) -> None:
    observed = get_reader(folder)(folder)  # type: ignore[misc]
    expected = get_reader(LEGACY_EXAMPLE)(LEGACY_EXAMPLE)  # type: ignore[misc]
    assert len(observed) == len(expected)
    for (obs_data, obs_params, obs_type), (exp_data, exp_params, exp_type) in zip(
        observed, expected, strict=True
    ):
        assert obs_type == exp_type
        assert obs_params == exp_params
        assert np.array_equal(obs_data, exp_data)


def test_pipeline_layout_gives_same_layers_as_legacy_layout(
    pipeline_example_any_form,
):
    _assert_same_layers_as_legacy_layout(pipeline_example_any_form)


def test_a_z_extent_group_in_a_mask_store_is_ignored(pipeline_example_zarr_v3):
    """The masks are shown in 2D, whatever else their store holds.

    For 3D nuclear membership (looptrace issue 519), looptrace keeps each
    nucleus' extent in z in its field of view's mask store, in a group
    `z_extent` beside the labels at `0`: the arrays `bottom` and `top`, a slice
    of the nuclei stack per pixel, NaN outside every nucleus. The plugin shows
    the 2D masks only, so the group must change nothing it draws.
    """
    stores = sorted((pipeline_example_zarr_v3 / "nuc_masks").glob("P*.zarr"))
    assert stores, "No mask store to add the group to; the test would prove nothing"
    for store in stores:
        labels = np.asarray(zarr.open_array(str(store), path="0", mode="r"))
        labels = labels.reshape(labels.shape[-2:])
        group = zarr.open_group(str(store), mode="r+").require_group("z_extent")
        group.attrs["unit"] = "slice of the nuclei stack"
        for name, z in (("bottom", 3.5), ("top", 9.25)):
            extent = np.where(labels > 0, z, np.nan).astype(np.float32)
            group.create_array(name, data=extent)
        assert _node_type(store / "z_extent" / "top") == "array"
    _assert_same_layers_as_legacy_layout(pipeline_example_zarr_v3)


@pytest.mark.parametrize("subfolder", [m.value for m in NucleiDataSubfolders])
def test_pipeline_layout_missing_subfolder_means_data_cannot_be_read(
    pipeline_example, subfolder
):
    shutil.rmtree(pipeline_example / subfolder)
    assert get_reader(pipeline_example) is None


@pytest.mark.parametrize(
    ("subfolder", "named"),
    [
        ("nuc_images", "nuc_images"),
        ("nuc_masks", "nuc_masks"),
        (
            "nuclear_masks_visualization",
            "nuclear_masks_visualization (or nuclear_masks_visualisation or _nuclear_masks_visualisation)",
        ),
    ],
)
def test_a_missing_subfolder_is_a_warning_naming_it(
    pipeline_example, caplog, subfolder, named
):
    """The other two subfolders make this the folder the user meant, so say why it isn't read.

    napari reports only "no reader available". A refusal at DEBUG, as it was,
    let a looptrace release that renamed a subfolder look like a broken plugin.
    Each name the subfolder is accepted under is given, so that a folder under
    any other name reads as what it is.
    """
    shutil.rmtree(pipeline_example / subfolder)
    with caplog.at_level(logging.DEBUG):
        assert get_reader(pipeline_example) is None
    (record,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert record.getMessage().startswith(
        f"Not a folder: {named}, under {pipeline_example}"
    )


@pytest.mark.parametrize(
    ("preferred", "other"),
    list(itertools.combinations(NucleiDataSubfolders.CENTERS.names, 2)),
)
def test_the_newer_centers_folder_name_is_preferred_when_both_are_present(
    pipeline_example, preferred, other
):
    """Which folder wins is only interesting if the centroids drawn differ.

    Asserting on `relpath` alone would keep passing if the read stopped
    consulting it. So the centroids are read first, with only the folder under
    the newer name present; then a folder under an older name is added carrying
    DIFFERENT centroids, and the read must be unchanged. Shifting y by 500 makes
    a wrong choice impossible to miss, rather than a rounding difference.
    """

    def centroids() -> list[tuple[float, float]]:
        *_, (points, _, _) = get_reader(pipeline_example)(pipeline_example)  # type: ignore[misc]
        return [(y, x) for _, y, x in cast("list[list[float]]", points)]

    (pipeline_example / NucleiDataSubfolders.CENTERS.value).rename(
        pipeline_example / preferred
    )
    expected = centroids()
    assert expected, "No centroid was read at all; the test would prove nothing"

    shutil.copytree(pipeline_example / preferred, pipeline_example / other)
    for csv_path in (pipeline_example / other).glob("*.nuclear_masks.csv"):
        header, *body = csv_path.read_text().splitlines()
        shifted = []
        for row in body:
            nucleus, y, x = row.split(",")
            shifted.append(",".join([nucleus, str(float(y) + 500), x]))
        csv_path.write_text("\n".join([header, *shifted]) + "\n")

    assert (
        NucleiDataSubfolders.CENTERS.relpath(pipeline_example)
        == pipeline_example / preferred
    )
    assert centroids() == expected


def test_a_stray_non_fov_entry_in_the_images_folder_is_ignored(
    pipeline_example, wrap_path
):
    """Whatever else sits beside the per-FOV stores must not stop the read.

    Nothing guarantees the published folder holds only `<fov>.zarr` entries --
    zarr tooling writes group metadata, filesystems leave `.DS_Store`, a reader
    may drop a cache file. Discovery selects by parsing a field of view out of
    each name, so anything unparsable is skipped; this pins that, rather than
    leaving it to be rediscovered by whoever first sees a folder with a stray
    file in it.
    """
    # All three are rejected on the first character of the name, before anything
    # opens them, so they are one case and not three; both zarr formats' markers
    # are named to say which files a reader is likely to meet, not to add a path.
    (pipeline_example / "nuc_images" / ".zgroup").write_text(
        json.dumps({"zarr_format": 2})
    )
    (pipeline_example / "nuc_images" / "zarr.json").write_text(
        json.dumps({"zarr_format": 3, "node_type": "group"})
    )
    (pipeline_example / "nuc_images" / ".DS_Store").write_bytes(b"\x00")
    assert callable(get_reader(wrap_path(pipeline_example)))


def test_two_names_for_one_field_of_view_is_declined_not_raised(
    pipeline_example, caplog, wrap_path
):
    """Declining must not THROW, whatever the folder holds.

    `get_reader` runs during napari's reader SELECTION, so an exception there is
    a crash in the GUI rather than a decline that hands the drop to the next
    plugin. Discovery raises when two filenames parse to the same field of view,
    which "P1.zarr" beside "P0001.zarr" does -- both parse to 1. Checking the
    field of view eagerly, rather than leaving it to the parse, moved that raise
    into the selection path, so it has to be caught there.
    """
    images = pipeline_example / "nuc_images"
    original = next(images.glob("P0*.zarr"))
    shutil.copytree(original, images / "P1.zarr")
    with caplog.at_level(logging.DEBUG):
        assert get_reader(wrap_path(pipeline_example)) is None
    assert "Cannot examine the contents of" in caplog.text
    assert "already seen in folder" in caplog.text
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_an_unreadable_subfolder_is_declined_not_raised(
    pipeline_example, caplog, wrap_path, monkeypatch
):
    """A subfolder that exists but will not be listed is a decline, too.

    On the group share this is likelier than a duplicated field of view: mixed
    ownership under an analysis folder, or a stale NFS handle on a flaky mount.
    `is_dir` succeeds -- it only stats -- and the listing then fails, so the
    eager field-of-view check turned a parse-time error into a selection-time
    crash when this branch introduced it.

    Injected rather than produced with `chmod(0o000)`, which does nothing useful
    on Windows and silently stops working as root, so a permissions-based test
    would pass vacuously on the runners likeliest to differ from a laptop.
    """

    def refuse_to_list(folder, *, extension):  # noqa: ARG001
        raise PermissionError(13, "Permission denied", str(folder))

    monkeypatch.setattr(data_bundles, "find_single_path_by_fov", refuse_to_list)
    with caplog.at_level(logging.DEBUG):
        assert get_reader(wrap_path(pipeline_example)) is None
    assert "Cannot examine the contents of" in caplog.text
    assert "Permission denied" in caplog.text


def test_an_untraversable_folder_is_declined_not_raised(
    pipeline_example, caplog, wrap_path, monkeypatch
):
    """The same refusal from one step earlier, before anything is listed.

    `pathlib` does not swallow EACCES -- `_ignore_error` covers ENOENT, ENOTDIR,
    EBADF and ELOOP -- so `is_dir` RE-RAISES it rather than reporting "not a
    directory". A dropped folder that is readable but not traversable therefore
    throws while merely checking which subfolders exist, which is why the guard
    wraps the whole check and not just the listing.
    """

    def refuse_to_stat(self, p):  # noqa: ARG001
        raise PermissionError(13, "Permission denied", str(p))

    monkeypatch.setattr(NucleiDataSubfolders, "is_present_within", refuse_to_stat)
    with caplog.at_level(logging.DEBUG):
        assert get_reader(wrap_path(pipeline_example)) is None
    assert "Cannot examine the contents of" in caplog.text


def test_a_folder_predating_published_images_says_so(
    pipeline_example, caplog, wrap_path
):
    """The commonest refusal for a while, so it should name its own cause.

    Every analysis folder produced before looptrace published `nuc_images` looks
    exactly like this: two correct subfolders and one absent. Listing all three
    expected paths made that read like a malformed folder rather than an old one,
    and said nothing about the way out -- which is to resume the run, since B03's
    cached task output republishes without recomputation.
    """
    shutil.rmtree(pipeline_example / "nuc_images")
    with caplog.at_level(logging.DEBUG):
        assert get_reader(wrap_path(pipeline_example)) is None
    assert "Not a folder: nuc_images" in caplog.text
    assert "resuming the run republishes it" in caplog.text
    assert "nuc_masks" not in caplog.text
    assert any(r.levelno == logging.WARNING for r in caplog.records)
