"""Test case generation via automatic parameterisation, and the legacy example"""

import shutil
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

from nuclei_vis_napari import get_package_examples_folder

# The CSVs of the example as it shipped before looptrace 0.27.0. The stores of the
# example are the same in every layout, so only the CSVs are kept.
LEGACY_CSVS = Path(__file__).parent / "data" / "legacy" / "_nuclear_masks_visualisation"

# The first test to generate data in a process pays hypothesis' one-time
# start-up, which includes scanning the modules in play for literal constants.
# That scan happens inside the window the `too_slow` check times, so the check
# reports the warm-up as though it were the strategy, and it lands on whichever
# `@given` test runs first -- a matter of filename order, not of the test. CI
# pays it every run: `.hypothesis/` is gitignored and sits in the workspace
# root, which no cache step covers.
settings.register_profile(
    "nuclei-vis-napari", suppress_health_check=[HealthCheck.too_slow]
)
# The other health checks stay armed, filter_too_much among them, which is what a
# strategy that rejects most of its draws trips. A profile named on the command
# line still wins: pytest imports this conftest before the hypothesis plugin
# applies --hypothesis-profile, so `pytest --hypothesis-profile=default` runs with
# every health check armed.
settings.load_profile("nuclei-vis-napari")


def pytest_generate_tests(metafunc):
    """Inject parameterisation into discovered test function."""
    if "wrap_path" in metafunc.fixturenames:
        metafunc.parametrize("wrap_path", [str, Path])


@pytest.fixture
def legacy_example(tmp_path) -> Path:
    """The bundled example as it shipped before looptrace 0.27.0, in the oldest layout.

    Its CSVs are in `_nuclear_masks_visualisation/`, as older looptrace named
    that folder, in the form looptrace wrote them before 0.27.0: an unnamed
    row number, then `label`, `yc` and `xc`. The images and masks are the example's.
    """
    example = get_package_examples_folder() / "images__example_1"
    root = tmp_path / "legacy" / example.name
    shutil.copytree(example, root, ignore=shutil.ignore_patterns("nuclear_masks_*"))
    shutil.copytree(LEGACY_CSVS, root / LEGACY_CSVS.name)
    return root
