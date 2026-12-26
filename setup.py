# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The build steps `pyproject.toml` cannot state: `BuildPy` compiles `libmsk.so` beside
`ultrasim/engine/lowering/library.py` and the `_pybind_bindings` extension in the package's root
(in the source tree for an editable install, else in the wheel) and
copies the package's part of `data/` into the wheel as `ultrasim/data`. The extension uses the
building Python's ABI, so a wheel serves one Python."""

import importlib.util
import shutil
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
PACKAGE_DATA = (
    "calibrations",
    "collective_tables",
    "models",
    "machine_profiles",
    "plena",
)


def build_module(relative_path: str):
    """A build module loaded by file path: importing `ultrasim` would import numpy, which the
    build environment lacks."""
    spec = importlib.util.spec_from_file_location(Path(relative_path).stem, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_libraries(package: Path) -> None:
    build_module("ultrasim/engine/lowering/build.py").build(package / "engine/lowering/libmsk.so")
    pybind_bindings_build = build_module("ultrasim/pybind_bindings_build.py")
    pybind_bindings_build.build(package / pybind_bindings_build.extension_name())


class BuildPy(build_py):
    def run(self):
        super().run()
        if self.editable_mode:
            build_libraries(ROOT / "ultrasim")
            return
        package = Path(self.build_lib) / "ultrasim"
        build_libraries(package)
        for name in PACKAGE_DATA:
            source, destination = ROOT / "data" / name, package / "data" / name
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)


class BinaryDistribution(Distribution):
    """Holds `libmsk.so` and the extension, so the wheel's root is platlib, where `auditwheel`
    reads a library, and its tag names the building Python."""

    def has_ext_modules(self):
        return True


setup(distclass=BinaryDistribution, cmdclass={"build_py": BuildPy})
