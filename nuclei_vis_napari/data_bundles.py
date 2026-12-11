"""Nuclei datta access and bundling for layer construction"""

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from gertils.geometry import ImagePoint2D
from gertils.pathtools import find_single_path_by_fov
from gertils.types import FieldOfViewFrom1, NucleusNumber, PixelArray
from gertils.zarr_tools import read_zarr

from .type_aliases import PathLike

# Environment variable for finding nuclei channel if needed.
LOOPTRACE_NAPARI_NUCLEI_CHANNEL_ENV_VAR = "LOOPTRACE_NAPARI_NUCLEI_CHANNEL"


class NuclearMasksColumns(NamedTuple):
    """The columns of a nuclear masks CSV: a nucleus' number, and its centroid's y and x."""

    nucleus: str
    y: str
    x: str


# The column names looptrace has given the nuclear masks CSV, newest first.
# looptrace 0.27.0 renamed them, and dropped the unnamed row number before them.
NUCLEAR_MASKS_COLUMN_SETS: tuple[NuclearMasksColumns, ...] = (
    NuclearMasksColumns(nucleus="nucleus_id", y="y_center_px", x="x_center_px"),
    NuclearMasksColumns(nucleus="label", y="yc", x="xc"),
)


class NucleiDataSubfolders(Enum):
    """The subfolders of nuclei data"""

    IMAGES = "nuc_images"
    MASKS = "nuc_masks"
    CENTERS = "nuclear_masks_visualization"

    @classmethod
    def paths_by_fov(cls, p: PathLike) -> dict[str, dict[FieldOfViewFrom1, Path]]:
        """Per subfolder, the data file for each field of view found in it.

        Filenames only: no array is opened, so this is cheap enough for
        ``get_reader`` to consult before it claims it can read a folder.
        """
        return {
            cls.IMAGES.value: find_single_path_by_fov(
                cls.IMAGES.relpath(p), extension=".zarr"
            ),
            cls.MASKS.value: find_single_path_by_fov(
                cls.MASKS.relpath(p), extension=".zarr"
            ),
            cls.CENTERS.value: find_single_path_by_fov(
                cls.CENTERS.relpath(p), extension=".nuclear_masks.csv"
            ),
        }

    @staticmethod
    def shared_fields_of_view(
        by_fov: Mapping[str, Mapping[FieldOfViewFrom1, Path]],
    ) -> set[FieldOfViewFrom1]:
        """The fields of view for which ALL THREE subfolders have data.

        A field of view present in only some of them cannot be displayed -- the
        image, the mask and the centroids are one layer stack -- so the usable
        set is the intersection, and it can be empty even when all three folders
        exist and are full. That happens whenever the folders describe different
        subsets: a run restricted with `selected_fovs`, or three folders
        assembled by hand from different analyses.

        Takes the result of ``paths_by_fov`` rather than a path, so that a caller
        needing both it and the per-subfolder counts pays for one scan, not two.
        """
        first, *rest = (set(paths) for paths in by_fov.values())
        return first.intersection(*rest)

    @classmethod
    def read_all_from_root(
        cls, p: PathLike
    ) -> dict[FieldOfViewFrom1, "NucleiVisualisationData"]:
        """For each field of view in the given folder, deter,ome the nuclei data paths."""
        by_fov = cls.paths_by_fov(p)
        image_paths = by_fov[cls.IMAGES.value]
        masks_paths = by_fov[cls.MASKS.value]
        centers_paths = by_fov[cls.CENTERS.value]
        fields_of_view = cls.shared_fields_of_view(by_fov)
        logging.debug("Image paths count: %d", len(image_paths))
        logging.debug("Masks paths count: %d", len(masks_paths))
        logging.debug("Centers paths count: %d", len(centers_paths))
        bundles: dict[FieldOfViewFrom1, NucleiVisualisationData] = {}
        for fov in sorted(fields_of_view):
            logging.debug("Reading data for FOV: %d", fov.get)
            image_fp: Path = image_paths[fov]
            logging.debug("Reading nuclei image: %s", image_fp)
            image = read_zarr(image_fp)
            masks_fp: Path = masks_paths[fov]
            logging.debug("Reading nuclei masks: %s", masks_fp)
            masks = read_zarr(masks_fp)
            centers_fp: Path = centers_paths[fov]
            logging.debug("Reading nuclei centers: %s", centers_fp)
            centers = read_nuclear_masks_csv(centers_fp)
            bundles[fov] = NucleiVisualisationData(
                image=image, masks=masks, centers=centers
            )
        return bundles

    @property
    def names(self) -> tuple[str, ...]:
        """The accepted names for this subfolder, in order of preference."""
        # looptrace 0.27.0 publishes the centers folder in B03_NUCLEI_SEGMENTATION as
        # nuclear_masks_visualization. Earlier versions published it there as
        # nuclear_masks_visualisation, and older ones wrote it with an underscore
        # prefix, into the images folder.
        if self is NucleiDataSubfolders.CENTERS:
            return (
                self.value,
                "nuclear_masks_visualisation",
                "_nuclear_masks_visualisation",
            )
        return (self.value,)

    def is_present_within(self, p: PathLike) -> bool:
        """Determine whether this subfolder is directly within given folder."""
        return self.relpath(p).is_dir()

    def relpath(self, p: PathLike) -> Path:
        """Give this subfolder's path within the given parent -- the one that EXISTS, where more than one name is accepted.

        Not a pure join: the centers folder has three accepted names, so which
        path is correct is a question about the filesystem, and this probes it.
        When none of the accepted names is present -- which is the case worth
        reporting on -- the preferred name is returned, so the caller has a
        path to name in its message even though nothing is there.
        """
        candidates = [Path(p) / name for name in self.names]
        return next((c for c in candidates if c.is_dir()), candidates[0])


@dataclass(frozen=True, kw_only=True, eq=False)
class NucleiVisualisationData:  # noqa: PLW1641
    """Bundle the data needed to visualise nuclei.

    Parameters
    ----------
    image : PixelArray
        The array of pixel values, e.g. of DAPI staining in a particular FOV.
    masks : PixelArray
        The array of region-defining label indicators which represent nuclei
        regions. The values should be nonnegative integers, with 0
        representing portions of the image outside a nucleus, and nonzero
        values corresponding to a nucleus.
    centers : list of tuple[NucleusNumber, ImagePoint2D]
        The list of centroids, one for each nuclear mask.

    """

    image: PixelArray
    masks: PixelArray
    centers: list[tuple[NucleusNumber, ImagePoint2D]]

    def __eq__(self, value: object) -> bool:
        return (
            type(value) is type(self)
            and np.array_equal(self.image, value.image)
            and np.array_equal(self.masks, value.masks)
            and self.centers == value.centers
        )

    def __post_init__(self) -> None:  # noqa: C901
        # np.shape is typed for numpy and dask arrays alike, and doesn't load a
        # dask array; the arrays here are reassigned as they are reduced, so the
        # shape is read afresh at each step rather than held in one variable.
        # First, handle the raw image.
        if len(np.shape(self.image)) == 5:  # noqa: PLR2004
            if np.shape(self.image)[0] != 1:
                raise ValueError(
                    "5D image for nuclei visualisation must have trivial first"
                    f" dimension; got {np.shape(self.image)[0]} (not 1)"
                )
            object.__setattr__(self, "image", self.image[0])
        if len(np.shape(self.image)) == 4:  # noqa: PLR2004
            if np.shape(self.image)[0] == 1:
                logging.debug("Collapsing trivial channel axis for nuclei image")
                object.__setattr__(self, "image", self.image[0])
            else:
                logging.debug(
                    "Multiple channels in nuclei image; attempting to determine which to use"
                )
                nuc_channel: int = _determine_nuclei_channel()
                if nuc_channel < 0 or nuc_channel >= np.shape(self.image)[0]:
                    raise ValueError(
                        "Illegal nuclei channel value (from"
                        f" {LOOPTRACE_NAPARI_NUCLEI_CHANNEL_ENV_VAR}), {nuc_channel},"
                        f" for channel axis of length {np.shape(self.image)[0]}"
                    )
                logging.debug(
                    "Using nuclei channel (from %s): %d",
                    LOOPTRACE_NAPARI_NUCLEI_CHANNEL_ENV_VAR,
                    nuc_channel,
                )
                object.__setattr__(self, "image", self.image[nuc_channel])
        if len(np.shape(self.image)) == 3:  # noqa: PLR2004
            if np.shape(self.image)[0] == 1:
                logging.debug("Collapsing trivial z-axis for nuclei image")
                object.__setattr__(self, "image", self.image[0])
            else:
                logging.debug("Max projecting along z for nuclei image")
                object.__setattr__(self, "image", max_project_z(self.image))
        if len(np.shape(self.image)) == 2:  # noqa: PLR2004
            # All good, 2D image
            pass
        else:
            raise ValueError(
                f"Cannot use image with {len(np.shape(self.image))} dimension(s) for nuclei"
                " visualisation"
            )

        # Then, handle the masks image.
        if len(np.shape(self.masks)) == 5:  # noqa: PLR2004
            if any(d != 1 for d in np.shape(self.masks)[:3]):
                raise ValueError(
                    "5D nuclear masks image with at least 1 nontrivial (t, c, z) axis!"
                    f" {np.shape(self.masks)}"
                )
            logging.debug("Reducing 5D nuclear masks to 2D")
            object.__setattr__(self, "masks", self.masks[0, 0, 0])
        if len(np.shape(self.masks)) != 2:  # noqa: PLR2004
            raise ValueError(
                f"Need 2D image for nuclear masks! Got {len(np.shape(self.masks))}: {np.shape(self.masks)}"
            )


def _determine_nuclei_channel() -> int:
    """Read (from environment variable) the image channel in which to find nuclei signal.

    Returns
    -------
    int
        The integer value of image channel in which to find nuclei signal.

    Raises
    ------
    ValueError
        When the environment variable value's set to a non-integer-like.

    """
    nuc_channel = os.getenv(LOOPTRACE_NAPARI_NUCLEI_CHANNEL_ENV_VAR)
    if nuc_channel is None or nuc_channel == "":
        raise ValueError(
            "When using nuclei images with multiple channels, nuclei channel must be"
            " specified through environment variable"
            f" {LOOPTRACE_NAPARI_NUCLEI_CHANNEL_ENV_VAR}."
        )
    try:
        return int(nuc_channel)
    except (TypeError, ValueError) as e:
        raise ValueError(
            "Illegal nuclei channel value (from"
            f" {LOOPTRACE_NAPARI_NUCLEI_CHANNEL_ENV_VAR}): {nuc_channel}"
        ) from e


def max_project_z(img: PixelArray) -> PixelArray:
    """Max project images z-stack along the z-axis, assumed to be axis 0 (first axis).

    Parameters
    ----------
    img : PixelArray
        The image stack to max-project along z.

    Returns
    -------
    PixelArray
        Array of 1 dimension less than input, reducing first dimension by
        taking maxima along it.

    Raises
    ------
    ValueError
        If the given image isn't 3D (z-stack of 2D images).

    """
    if len(np.shape(img)) != 3:  # noqa: PLR2004
        raise ValueError(
            f"Image to max-z-project must have 3 dimensions! Got {len(np.shape(img))}"
        )
    return np.max(img, axis=0)


def read_nuclear_masks_csv(fp: PathLike) -> list[tuple[NucleusNumber, ImagePoint2D]]:
    """Read the nuclei of one field of view from its nuclear masks CSV.

    Parameters
    ----------
    fp : PathLike
        Path to the CSV, as looptrace writes it, with either set of column
        names it has used: ``nucleus_id``, ``y_center_px`` and ``x_center_px``
        from looptrace 0.27.0 on, or ``label``, ``yc`` and ``xc`` before it.

    Returns
    -------
    list of tuple[NucleusNumber, ImagePoint2D]
        Each nucleus' number, its label in the masks, with its centroid.

    Raises
    ------
    ValueError
        If the CSV has neither set of column names.

    """
    logging.debug("Reading CSV: %s", fp)
    # No index column: from looptrace 0.27.0 on, the first column is the nucleus'
    # number. Earlier versions wrote an unnamed row number first, which is read
    # as a column of its own, one that nothing selects.
    df = pd.read_csv(fp)
    columns = next(
        (cols for cols in NUCLEAR_MASKS_COLUMN_SETS if set(cols) <= set(df.columns)),
        None,
    )
    if columns is None:
        accepted = " or ".join(", ".join(cols) for cols in NUCLEAR_MASKS_COLUMN_SETS)
        raise ValueError(
            f"Nuclear masks CSV {fp} has columns {list(df.columns)}; expected {accepted}"
        )

    # preserves data type of this column / field, .iterrows() seems to lose it.
    nuclei = df[columns.nucleus]
    ys = df[columns.y]
    xs = df[columns.x]

    return [
        (NucleusNumber(n), ImagePoint2D(y=y, x=x))
        for n, y, x in zip(nuclei, ys, xs, strict=False)
    ]
