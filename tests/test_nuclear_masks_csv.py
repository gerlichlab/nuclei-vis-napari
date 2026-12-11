"""Tests for reading a field of view's nuclei from its nuclear masks CSV"""

from pathlib import Path

import pytest
from gertils.geometry import ImagePoint2D
from gertils.types import NucleusNumber

from nuclei_vis_napari import get_package_examples_folder
from nuclei_vis_napari.data_bundles import read_nuclear_masks_csv

# The bundled example's CSVs are as looptrace wrote them before 0.27.0: an unnamed
# row number, then `label`, `yc` and `xc`. The test data holds the same nuclei as
# 0.27.0 writes them: no row number, and `nucleus_id`, `y_center_px` and
# `x_center_px`.
BEFORE_0_27_0 = (
    get_package_examples_folder() / "images__example_1" / "_nuclear_masks_visualisation"
)
FROM_0_27_0 = (
    Path(__file__).parent / "data" / "looptrace_0.27.0" / "nuclear_masks_visualization"
)

# Per field of view: the number of nuclei, numbered from 1, and the first and last
# nucleus with its centroid (y, x).
EXPECTED = {
    "P0001": (
        22,
        (1, 49.335786212238574, 1047.4457784663052),
        (22, 1847.617571884984, 1838.7268370607028),
    ),
    "P0002": (
        18,
        (1, 147.46094839609484, 47.343793584379355),
        (18, 1759.2978596908442, 1971.8495838287752),
    ),
}


def _nucleus(number: int, y: float, x: float) -> tuple[NucleusNumber, ImagePoint2D]:
    return NucleusNumber(number), ImagePoint2D(y=y, x=x)


@pytest.mark.parametrize(
    "folder", [FROM_0_27_0, BEFORE_0_27_0], ids=["0.27.0", "before 0.27.0"]
)
@pytest.mark.parametrize("fov", sorted(EXPECTED))
def test_each_column_set_gives_the_nuclei_and_their_centroids(folder, fov):
    count, first, last = EXPECTED[fov]
    nuclei = read_nuclear_masks_csv(folder / f"{fov}.nuclear_masks.csv")
    # Numbered from 1, so the row number before 0.27.0, counted from 0, isn't
    # taken for a nucleus' number.
    assert [number.get for number, _ in nuclei] == list(range(1, count + 1))
    assert nuclei[0] == _nucleus(*first)
    assert nuclei[-1] == _nucleus(*last)


@pytest.mark.parametrize("fov", sorted(EXPECTED))
def test_both_column_sets_give_the_same_nuclei(fov):
    csv_name = f"{fov}.nuclear_masks.csv"
    assert read_nuclear_masks_csv(FROM_0_27_0 / csv_name) == read_nuclear_masks_csv(
        BEFORE_0_27_0 / csv_name
    )


@pytest.mark.parametrize(
    "header", ["nucleus_id,y_center_px,x_center_px", ",label,yc,xc"]
)
def test_a_field_of_view_without_nuclei_gives_none(tmp_path, header):
    fp = tmp_path / "P0001.nuclear_masks.csv"
    fp.write_text(header + "\n")
    assert read_nuclear_masks_csv(fp) == []


@pytest.mark.parametrize(
    "header",
    [
        # A centroid's columns from one set and the nucleus' from the other.
        "nucleus_id,yc,xc",
        ",label,y_center_px,x_center_px",
        # The first column, as 0.27.0 has it, without a name.
        ",y_center_px,x_center_px",
    ],
)
def test_a_csv_with_neither_column_set_is_refused(tmp_path, header):
    fp = tmp_path / "P0001.nuclear_masks.csv"
    fp.write_text(header + "\n1,49.3,1047.4\n")
    with pytest.raises(ValueError, match="nucleus_id, y_center_px, x_center_px") as e:
        read_nuclear_masks_csv(fp)
    assert str(fp) in str(e.value)
    assert "label, yc, xc" in str(e.value)
