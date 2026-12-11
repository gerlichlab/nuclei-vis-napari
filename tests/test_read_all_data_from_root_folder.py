"""Tests for the accuracy of the layers' construction"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from gertils.geometry import ImagePoint2D
from gertils.types import FieldOfViewFrom1, NucleusNumber, PixelArray
from gertils.zarr_tools import read_zarr

from nuclei_vis_napari import get_package_examples_folder
from nuclei_vis_napari.data_bundles import (
    NucleiDataSubfolders,
    NucleiVisualisationData,
)
from nuclei_vis_napari.reader import get_reader

EXPECTED_FIELDS_OF_VIEW: list[FieldOfViewFrom1] = [
    FieldOfViewFrom1(raw_fov) for raw_fov in [1, 2]
]


@dataclass(frozen=True, kw_only=True)
class CentersForm:
    """Where an example keeps its CSVs, and how they are written, to read them here without the plugin."""

    subfolder: str
    index_col: Optional[int]
    nucleus: str
    y: str
    x: str


FORMS = {
    # The example, as looptrace 0.27.0 publishes it.
    "example": CentersForm(
        subfolder="nuclear_masks_visualization",
        index_col=None,
        nucleus="nucleus_id",
        y="y_center_px",
        x="x_center_px",
    ),
    # The example as it shipped before, in the oldest layout: an unnamed row number
    # comes first.
    "legacy_example": CentersForm(
        subfolder="_nuclear_masks_visualisation",
        index_col=0,
        nucleus="label",
        y="yc",
        x="xc",
    ),
}


@pytest.fixture(params=sorted(FORMS))
def example(request) -> tuple[Path, CentersForm]:
    """Each example folder, with the form of its CSVs."""
    form = FORMS[request.param]
    if request.param == "example":
        return get_package_examples_folder() / "images__example_1", form
    return request.getfixturevalue(request.param), form


def test_read_all_from_root_is_correct_on_example(example, wrap_path):
    folder, form = example
    images_folder = folder / "nuc_images"
    assert images_folder.is_dir(), (
        f"Images folder isn't an extant directory: {images_folder}"
    )
    masks_folder = folder / "nuc_masks"
    assert masks_folder.is_dir(), (
        f"Masks folder isn't an extant directory: {masks_folder}"
    )

    expected = {
        fov: NucleiVisualisationData(
            image=read_zarr(images_folder / (get_fov_name(fov) + ".zarr")),
            masks=read_zarr(masks_folder / (get_fov_name(fov) + ".zarr")),
            centers=read_centers_file(folder, form, fov),
        )
        for fov in EXPECTED_FIELDS_OF_VIEW
    }

    observed = NucleiDataSubfolders.read_all_from_root(wrap_path(folder))

    assert observed == expected
    # The values themselves, so that a CSV read the same wrong way here and in the
    # plugin can't pass.
    assert [len(observed[fov].centers) for fov in EXPECTED_FIELDS_OF_VIEW] == [22, 18]
    assert observed[FieldOfViewFrom1(1)].centers[0] == (
        NucleusNumber(1),
        ImagePoint2D(y=49.335786212238574, x=1047.4457784663052),
    )
    assert observed[FieldOfViewFrom1(2)].centers[-1] == (
        NucleusNumber(18),
        ImagePoint2D(y=1759.2978596908442, x=1971.8495838287752),
    )


def test_layers_are_correct_on_example(example):
    """This is a big integration-like test."""  # noqa: D404
    folder, form = example
    assert folder.is_dir(), f"Example isn't an extant folder: {folder}"
    read_data = get_reader(folder)
    assert callable(read_data), f"Example ({folder}) didn't return a callable reader"
    try:
        (
            (obs_image_data, obs_image_layer_params, obs_image_layer_name),
            (obs_masks_layer_data, obs_masks_layer_params, obs_masks_layer_name),
            (obs_centers_layer_data, obs_centers_layer_params, obs_centers_layer_name),
        ) = read_data(folder)
    except Exception as e:  # noqa: BLE001
        pytest.fail(
            f"Failed to read example ({folder}) or to unpack result. Got error: {e}"
        )

    # Validate the image layer.
    exp_image_data = np.stack(
        [read_squeezed(folder / "nuc_images", fov) for fov in EXPECTED_FIELDS_OF_VIEW]
    )
    assert obs_image_layer_name == "image"
    assert obs_image_layer_params == {"name": "max_proj_z"}
    assert np.shape(obs_image_data) == exp_image_data.shape
    assert np.array_equal(obs_image_data, exp_image_data)

    # Validate the masks layer.
    exp_masks_layer_data = np.stack(
        [read_squeezed(folder / "nuc_masks", fov) for fov in EXPECTED_FIELDS_OF_VIEW]
    )
    assert obs_masks_layer_name == "labels"
    assert obs_masks_layer_params == {"name": "masks"}
    assert np.shape(obs_masks_layer_data) == exp_masks_layer_data.shape
    assert np.array_equal(obs_masks_layer_data, exp_masks_layer_data)

    # Validate the centroids (points) layer.
    exp_centers_layer_data = []
    exp_nuclei_labels = []
    for fov in EXPECTED_FIELDS_OF_VIEW:
        for nucleus, center in read_centers_file(folder, form, fov):
            exp_centers_layer_data.append([fov.get - 1, center.y, center.x])
            exp_nuclei_labels.append(nucleus.get)
    assert obs_centers_layer_name == "points"
    # The points layer should be called 'labels', have infinitesimally small points, and nuclei labels as texts
    assert obs_centers_layer_params == {
        "name": "labels",
        "size": 0,
        "text": {"string": "{nucleus}", "size": 10, "color": "black"},
        "properties": {"nucleus": exp_nuclei_labels},
    }
    assert np.array_equal(obs_centers_layer_data, exp_centers_layer_data)
    # The values themselves, as above.
    assert exp_nuclei_labels == [*range(1, 23), *range(1, 19)]
    assert exp_centers_layer_data[22] == [1, 147.46094839609484, 47.343793584379355]


def read_centers_file(
    folder: Path, form: CentersForm, fov: FieldOfViewFrom1
) -> list[tuple[NucleusNumber, ImagePoint2D]]:
    fp = folder / form.subfolder / f"{get_fov_name(fov)}.nuclear_masks.csv"
    return [
        (
            NucleusNumber(int(row[form.nucleus])),
            ImagePoint2D(y=row[form.y], x=row[form.x]),
        )
        for _, row in pd.read_csv(fp, index_col=form.index_col).iterrows()
    ]


def get_fov_name(fov: FieldOfViewFrom1) -> str:
    return f"P{str(fov.get).zfill(4)}"


def read_squeezed(subfolder: Path, fov: FieldOfViewFrom1) -> PixelArray:
    data = read_zarr(subfolder / f"{get_fov_name(fov)}.zarr")
    return data.reshape(*(d for d in data.shape if d != 1))
