"""Compiles the audio code, a module for each .pyx file in unreason/native.

Everything else about the package is in pyproject.toml.
"""

import re
from glob import glob

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

LIMITED_API = [("Py_LIMITED_API", "0x030B0000")]  # one build is good for every Python from 3.11 on


class BuildAudio(build_ext):
    """The usual build of the compiled modules, under names that every Python can import."""

    def get_ext_filename(self, name):
        """Python 3.15 adds the platform to the name, where older versions do not find it.

        Args:
            name: The full name of the module, such as unreason.native.reverb.

        Returns:
            The file name that setuptools gives, with the platform taken out of its .abi3 part.
        """
        return re.sub(r"\.abi3-[^.]*", ".abi3", super().get_ext_filename(name))


# The module of each file is named after it, as in unreason.native.reverb for reverb.pyx.
modules = [
    Extension(
        f"unreason.native.{path.rpartition('/')[2][:-4]}",
        [path],
        libraries=["m"],
        define_macros=LIMITED_API,
        extra_compile_args=["-O3"],
        py_limited_api=True,
    )
    for path in sorted(glob("unreason/native/*.pyx"))
]
setup(
    # The C files that Cython writes go into build, out of the way.
    ext_modules=cythonize(modules, build_dir="build/cython", quiet=True),
    cmdclass={"build_ext": BuildAudio},
    options={"bdist_wheel": {"py_limited_api": "cp311"}},
)
