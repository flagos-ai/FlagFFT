"""Ship the pinned standalone compiler and signature helper with the wheel."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithJitHelpers(build_py):
    def run(self):
        super().run()
        destination = Path(self.build_lib) / "flagfft_codegen" / "_jit"
        self.mkpath(str(destination))
        # The native launcher imports these helpers by their top-level names.
        (Path(self.build_lib) / "flagfft-codegen-jit.pth").write_text("flagfft_codegen/_jit\n")
        scripts = Path("deps/libtriton_jit/scripts")
        for name in ("standalone_compile.py", "gen_ssig.py"):
            self.copy_file(str(scripts / name), str(destination / name))


setup(cmdclass={"build_py": BuildWithJitHelpers})
