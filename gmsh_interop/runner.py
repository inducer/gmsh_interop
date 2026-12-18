from __future__ import annotations


__copyright__ = """
Copyright (C) 2017 Andreas Kloeckner
Copyright (C) 2018 Alexandru Fikl
"""

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import logging
from typing import TYPE_CHECKING, Literal, TextIO, TypeAlias

from packaging.version import Version
from typing_extensions import Self

from pytools import memoize_method


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from types import TracebackType

logger = logging.getLogger(__name__)


__doc__ = """
.. exception:: GmshError
.. autoclass:: ScriptSource
.. autoclass:: FileSource
.. autoclass:: ScriptWithFilesSource

.. autoclass:: GmshSource
.. autoclass:: GmshRunner
"""


class GmshError(RuntimeError):
    pass


# {{{ tools

def _erase_dir(dir: str) -> None:
    from os import listdir, rmdir, unlink
    from os.path import join

    for name in listdir(dir):
        unlink(join(dir, name))
    rmdir(dir)


class _TempDirManager:
    path: str

    def __init__(self) -> None:
        from tempfile import mkdtemp
        self.path = mkdtemp()

    def sub(self, n: str) -> str:
        from os.path import join
        return join(self.path, n)

    def clean_up(self) -> None:
        _erase_dir(self.path)

    def error_clean_up(self) -> None:
        _erase_dir(self.path)


class ScriptSource:  # ruff:ignore[class-as-data-structure]
    """
    .. versionadded:: 2016.1
    """
    source: str
    extension: str

    def __init__(self, source: str, extension: str) -> None:
        self.source = source
        self.extension = extension


class LiteralSource(ScriptSource):
    """
    .. versionadded:: 2014.1
    """

    def __init__(self, source: str, extension: str) -> None:
        super().__init__(source, extension)

        from warnings import warn
        warn("LiteralSource is deprecated, use ScriptSource instead.",
             DeprecationWarning, stacklevel=2)


class FileSource:  # ruff:ignore[class-as-data-structure]
    """
    .. versionadded:: 2014.1
    """

    filename: str

    def __init__(self, filename: str) -> None:
        self.filename = filename


class ScriptWithFilesSource:
    """
    .. versionadded:: 2016.1

    .. attribute:: source

        The script code to be fed to gmsh.

    .. attribute:: filenames

        The names of files to be copied to the temporary directory where
        gmsh is run.
    """

    source: str
    source_name: str
    filenames: tuple[str, ...]

    def __init__(self,
                 source: str,
                 filenames: Iterable[str],
                 source_name: str = "temp.geo") -> None:
        self.source = source
        self.source_name = source_name
        self.filenames = tuple(filenames)


def get_gmsh_version(executable: str = "gmsh") -> Version | None:
    import re
    re_version = re.compile(r"[0-9]+.[0-9]+.[0-9]+")

    def get_gmsh_version_from_string(output: str) -> Version | None:
        result = re_version.search(output)

        try_version = None
        if result is not None:
            try_version = Version(result.group())

        return try_version

    from pytools.prefork import call_capture_output
    retcode, stdout, stderr = call_capture_output([executable, "-version"])

    # NOTE: gmsh has changed how it displays its version over the years, with
    # it being displayed both on stderr and stdout -- so we try to cover it all!
    version = None
    if retcode == 0:
        version = get_gmsh_version_from_string(stdout.decode().strip())
        if version is None:
            version = get_gmsh_version_from_string(stderr.decode().strip())

    return version


GmshSource: TypeAlias = ScriptSource | FileSource | ScriptWithFilesSource


class GmshRunner:
    def __init__(
            self,
            source: GmshSource,
            dimensions: int | None = None,
            order: int | None = None,
            incomplete_elements: bool | None = None,
            other_options: Sequence[str] = (),
            extension: str = "geo",
            gmsh_executable: str = "gmsh",
            output_file_name: str | None = None,
            target_unit: Literal["M", "MM"] | None = None,
            save_output_file_in: str | None = None,
            save_tmp_files_in: str | None = None) -> None:
        """
        :arg output_file_name: the base name (including extension) of the output
            mesh file.
        :arg save_output_file_in: if specified, the output mesh file will be saved to
            this directory.
        :arg save_tmp_files_in: if specified, the temporary Gmsh files will be saved
            to this directory.
        """

        if isinstance(source, str):
            from warnings import warn
            warn("passing a string as 'source' is deprecated -- use "
                 "one of the *Source classes",
                 DeprecationWarning, stacklevel=2)

            source = ScriptSource(source, extension)

        if target_unit is None:
            target_unit = "MM"
            from warnings import warn
            warn("Not specifying target_unit is deprecated. Set target_unit='MM' "
                "to retain prior behavior.", DeprecationWarning, stacklevel=2)

        if output_file_name is None:
            output_file_name = "output.msh"

        self.source: ScriptSource | FileSource | ScriptWithFilesSource = source
        self.dimensions: int | None = dimensions
        self.order: int | None = order
        self.incomplete_elements: bool | None = incomplete_elements
        self.other_options: Sequence[str] = other_options
        self.gmsh_executable: str = gmsh_executable
        self.output_file_name: str = output_file_name
        self.save_output_file_in: str | None = save_output_file_in
        self.save_tmp_files_in: str | None = save_tmp_files_in
        self.target_unit: str = target_unit.upper()

        self.temp_dir_mgr: _TempDirManager | None = None
        self.output_file: TextIO | None = None

        if self.dimensions not in [1, 2, 3, None]:
            raise RuntimeError("dimensions must be one of 1,2,3 or None")

        if self.target_unit not in ["M", "MM"]:
            raise RuntimeError("units must be 'M' (meters) or 'MM' (millimeters)")

    @property
    @memoize_method
    def version(self) -> Version:
        result = get_gmsh_version(self.gmsh_executable)
        if result is None:
            raise AttributeError("version")

        return result

    def __enter__(self) -> Self:
        self.temp_dir_mgr = None
        temp_dir_mgr = _TempDirManager()
        try:
            working_dir = temp_dir_mgr.path
            from os.path import abspath, exists, join

            if isinstance(self.source, ScriptSource):
                source_file_name = join(
                        working_dir, "temp."+self.source.extension)
                with open(source_file_name, "w", encoding="utf-8") as source_file:
                    source_file.write(self.source.source)

            elif isinstance(self.source, FileSource):
                source_file_name = abspath(self.source.filename)
                if not exists(source_file_name):
                    raise OSError(f"'{source_file_name}' does not exist")

            elif isinstance(self.source, ScriptWithFilesSource):
                source_file_name = join(
                        working_dir, self.source.source_name)
                with open(source_file_name, "w", encoding="utf-8") as source_file:
                    source_file.write(self.source.source)

                from os.path import basename
                from shutil import copyfile
                for f in self.source.filenames:
                    copyfile(f, join(working_dir, basename(f)))

            else:
                raise TypeError(f"'source' type unrecognized: {type(self.source)}")

            # gmsh uses a "~/.gmsh-tmp" by default as a temporary file name.
            # Unfortunately, GMSH also automatically prepends the home
            # directory to this.
            import tempfile
            from os.path import basename, expanduser
            with tempfile.NamedTemporaryFile(
                    delete=False, dir=expanduser("~")) as tmpf:
                gmsh_tmp_name = basename(tmpf.name)

            tmp_output_file_path = join(working_dir, self.output_file_name)

            cmdline = [
                    self.gmsh_executable,
                    "-setstring", "General.TmpFileName", gmsh_tmp_name,
                    "-o", tmp_output_file_path,
                    "-nopopup",
                    "-format", "msh2",
                    ]

            # NOTE: handle unit incompatibility introduced in GMSH4
            # https://gitlab.onelab.info/gmsh/gmsh/issues/397
            if self.version < Version("4.0.0"):
                if self.target_unit == "M":
                    cmdline.extend(["-setnumber", "Geometry.OCCScaling", "1000"])
            else:
                cmdline.extend(["-setstring",
                    "Geometry.OCCTargetUnit", self.target_unit])

            if self.dimensions is not None:
                cmdline.append(f"-{self.dimensions}")

            if self.order is not None:
                cmdline.extend(["-order", str(self.order)])

            if self.incomplete_elements is not None:
                cmdline.extend(["-setstring",
                    "Mesh.SecondOrderIncomplete", str(int(self.incomplete_elements))])

            cmdline.extend(self.other_options)
            cmdline.append(source_file_name)

            if self.dimensions is None:
                cmdline.append("-")

            logger.info("invoking gmsh: '%s'", " ".join(cmdline))
            from pytools.prefork import call_capture_output

            _retcode, stdout_b, stderr_b = call_capture_output(cmdline, working_dir)
            logger.info("return from gmsh")

            stdout = stdout_b.decode("utf-8")
            stderr = stderr_b.decode("utf-8")

            import re
            error_match = re.match(r"([0-9]+)\s+error", stdout)
            warning_match = re.match(r"([0-9]+)\s+warning", stdout)

            if error_match is not None or warning_match is not None:
                # if we have one, we expect to see both
                assert error_match is not None
                assert warning_match is not None

                num_warnings = int(warning_match.group(1))
                num_errors = int(error_match.group(1))
            else:
                num_warnings = 0
                num_errors = 0

            if num_errors:
                msg = "gmsh execution failed with message:\n\n"
                if stdout:
                    msg += stdout+"\n"
                msg += stderr+"\n"
                raise GmshError(msg)

            if num_warnings:
                from warnings import warn

                msg = "gmsh issued the following warning messages:\n\n"
                if stdout:
                    msg += stdout+"\n"
                msg += stderr+"\n"
                warn(msg, stacklevel=2)

            import shutil
            if self.save_output_file_in:
                output_file_path = join(
                    self.save_output_file_in, self.output_file_name)
                shutil.move(tmp_output_file_path, output_file_path)
            else:
                output_file_path = tmp_output_file_path

            self.output_file = open(output_file_path, encoding="utf-8")

            if self.save_tmp_files_in:
                import errno
                try:
                    shutil.copytree(working_dir, self.save_tmp_files_in)
                except FileExistsError:
                    import select
                    import sys
                    print(f"{self.save_tmp_files_in} exists! "
                        "Overwrite? (Y/N, will default to Y in 10sec).")
                    decision = None
                    while decision is None:
                        i, _o, _e = select.select([sys.stdin], [], [], 10)
                        if i:
                            resp = sys.stdin.readline().strip()
                            if resp in {"N", "n"}:
                                logger.info("Not overwriting.")
                                decision = 0
                            elif resp in {"Y", "y"} or not i:
                                decision = 1
                                logger.info("Overwriting.")
                            else:
                                print(f"Illegal input '{i}', please retry.")
                        else:
                            decision = 1  # default
                    if decision == 0:
                        pass
                    else:
                        assert decision == 1
                        shutil.rmtree(self.save_tmp_files_in)
                        shutil.copytree(working_dir, self.save_tmp_files_in)
                except OSError as exc:
                    if exc.errno == errno.ENOTDIR:
                        shutil.copy(tmp_output_file_path,
                                    join(self.save_tmp_files_in, self.output_file_name))
                    else:
                        raise

            self.temp_dir_mgr = temp_dir_mgr

            return self
        except Exception:
            temp_dir_mgr.clean_up()
            raise

    def __exit__(self,
                 type: type[BaseException] | None,
                 value: BaseException | None,
                 traceback: TracebackType | None) -> None:
        if self.output_file is not None:
            self.output_file.close()
            self.output_file = None

        if self.temp_dir_mgr is not None:
            self.temp_dir_mgr.clean_up()
            self.temp_dir_mgr = None
