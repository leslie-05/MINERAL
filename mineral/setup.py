"""Compile the two CPU matcher targets for a local checkout."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory

from mineral.config import BUILD

NATIVE = Path(__file__).parent/"native"


def build_macos(folder):
    compiler = shlex.split(os.environ.get("CXX", "clang++"))
    cflags = shlex.split(subprocess.check_output(["pkg-config","--cflags","libpng"], text=True))
    libs = shlex.split(subprocess.check_output(["pkg-config","--libs","libpng"], text=True))
    libdir = subprocess.check_output(["pkg-config","--variable=libdir","libpng"], text=True).strip()
    exe = folder/"mineral_navigate"
    orb = folder/"libmineral_match.dylib"
    flags = [*compiler,"-O3","-std=c++17"]
    subprocess.run([*flags,"-Wno-deprecated-declarations","-framework","Accelerate",
                    f"-Wl,-rpath,{libdir}",*cflags,str(NATIVE/"dense.cpp"),
                    "-o",str(exe),*libs],check=True)
    subprocess.run([*flags,"-dynamiclib","-fPIC",str(NATIVE/"matching.cpp"),
                    "-o",str(orb)],check=True)
    return exe, orb


def build_windows(folder, toolchain):
    build = BUILD/"windows"
    generator = os.environ.get("CMAKE_GENERATOR", "Visual Studio 17 2022")
    subprocess.run(["cmake", "-S", str(NATIVE), "-B", str(build), "-G", generator,
                    "-A", "x64", f"-DCMAKE_TOOLCHAIN_FILE={toolchain.as_posix()}",
                    "-DVCPKG_TARGET_TRIPLET=x64-windows-static-md"], check=True)
    subprocess.run(["cmake", "--build", str(build), "--config", "Release", "--parallel"], check=True)
    subprocess.run(["cmake", "--install", str(build), "--config", "Release",
                    "--prefix", str(folder)], check=True)
    return folder/"mineral_navigate.exe", folder/"mineral_match.dll"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vcpkg-root", type=Path, default=os.environ.get("VCPKG_ROOT"),
                        help="Windows vcpkg checkout (defaults to VCPKG_ROOT)")
    args = parser.parse_args(argv)
    if sys.platform not in ("darwin", "win32"):
        parser.exit(1, "MINERAL builds on macOS and Windows x64.\n")
    if sys.platform == "win32":
        if sysconfig.get_platform() != "win-amd64":
            parser.error("Install x64 Python for the Windows matcher build")
        if not shutil.which("cmake"):
            parser.error("Install CMake and add it to PATH")
        toolchain = (args.vcpkg_root.resolve()/"scripts/buildsystems/vcpkg.cmake"
                     if args.vcpkg_root else None)
        if toolchain is None or not toolchain.is_file():
            parser.error("Pass --vcpkg-root with the path to a bootstrapped vcpkg checkout")
    BUILD.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as temporary:
        folder = Path(temporary)
        targets = build_windows(folder, toolchain) if sys.platform == "win32" else build_macos(folder)
        for target in targets:
            target.replace(BUILD/target.name)
    print("Built dense and ORB engines.")


if __name__ == "__main__":
    main()
