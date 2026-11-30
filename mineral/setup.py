"""Compile the two CPU matcher targets for a local checkout."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

from mineral.config import BUILD

NATIVE = Path(__file__).parent/"native"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    if sys.platform != "darwin":
        parser.exit(1, "The validated dense engine builds on macOS with Accelerate.\n")
    compiler = shlex.split(os.environ.get("CXX", "clang++"))
    cflags = shlex.split(subprocess.check_output(["pkg-config","--cflags","libpng"], text=True))
    libs = shlex.split(subprocess.check_output(["pkg-config","--libs","libpng"], text=True))
    libdir = subprocess.check_output(["pkg-config","--variable=libdir","libpng"], text=True).strip()
    BUILD.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as temporary:
        folder = Path(temporary)
        exe = folder/"mineral_navigate"
        orb = folder/"libmineral_match.dylib"
        flags = [*compiler,"-O3","-std=c++17"]
        subprocess.run([*flags,"-Wno-deprecated-declarations","-framework","Accelerate",
                        f"-Wl,-rpath,{libdir}",*cflags,str(NATIVE/"dense.cpp"),
                        "-o",str(exe),*libs],check=True)
        subprocess.run([*flags,"-dynamiclib","-fPIC",str(NATIVE/"matching.cpp"),
                        "-o",str(orb)],check=True)
        for target in (exe, orb):
            target.replace(BUILD/target.name)
    print("Built dense and ORB engines.")


if __name__ == "__main__":
    main()
