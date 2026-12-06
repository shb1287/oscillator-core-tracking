"""Optional full adaptive-model simulation using the original C++ RK4 algorithm.

Compilation requires a GNU-compatible C++ compiler. The packaged phase archives
are the publication inputs: nonlinear trajectories need not remain identical
across compiler, math-library, or floating-point settings.
"""
from pathlib import Path
import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def simulate(seed, output, duration=20000., h=.2, sample_dt=2., compiler="g++",
             archival_flags=False):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    executable = shutil.which(compiler)
    if executable is None:
        raise RuntimeError("A GNU-compatible C++ compiler is required; use --compiler with its path.")
    steps = round(duration / h)
    stride = round(sample_dt / h)
    if stride < 1 or not np.isclose(stride * h, sample_dt) or not np.isclose(steps * h, duration):
        raise ValueError("duration and sample-dt must be integer multiples of h")
    if steps % stride:
        raise ValueError("duration must be an integer multiple of sample-dt")
    library = out / ("adaptive_model.dll" if os.name == "nt" else "adaptive_model.so")
    flags = ["-O3", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    if archival_flags:
        flags += ["-march=native", "-ffast-math"]
    command = [executable, *flags, str(ROOT / "src" / "adaptive_model.cpp"), "-o", str(library)]
    subprocess.run(command, check=True)
    dll_directory = None
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        dll_directory = os.add_dll_directory(str(Path(executable).resolve().parent))
    lib = ctypes.CDLL(str(library.resolve()))
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.simulate_adaptive.argtypes = [pointer, pointer, ctypes.c_int, ctypes.c_double,
                                      pointer, pointer, ctypes.c_double, ctypes.c_int,
                                      ctypes.c_int, pointer]
    lib.simulate_adaptive.restype = None
    n = 100
    rng = np.random.default_rng(seed)
    phi = rng.uniform(-np.pi, np.pi, n)
    weights = rng.uniform(-1, 1, (n, n))
    np.fill_diagonal(weights, 0)
    beta = np.full(n, .41 * np.pi)
    populations = np.arange(n) // 50
    epsilon = np.where(populations[:, None] == populations[None, :], .01, .1)
    phase = np.empty((steps // stride + 1, n), dtype=float)
    started = time.perf_counter()
    lib.simulate_adaptive(phi, weights, n, .32 * np.pi, beta, epsilon, h, steps, stride, phase)
    elapsed = time.perf_counter() - started
    times = np.arange(len(phase)) * sample_dt
    name = f"adaptive_b0.41_0.41_seed{seed}_T{duration:g}_h{h:.2f}"
    target = out / (name + ".npz")
    np.savez_compressed(target, times=times, theta=phase, final_weights=weights,
                        seed=seed, beta1=.41, beta2=.41, h=h, alpha=.32*np.pi,
                        intra=.01, inter=.1)
    receipt = dict(seed=seed, duration=duration, h=h, sample_dt=sample_dt,
                   command=command, archival_flags=archival_flags,
                   seconds=elapsed, python=sys.version, numpy=np.__version__,
                   publication_trajectories="Use data/adaptive for exact archived analysis inputs.")
    (out / (name + "_simulation.json")).write_text(json.dumps(receipt, indent=2) + "\n")
    if dll_directory is not None:
        dll_directory.close()
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(1103, 1104, 1105), default=1103)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "resimulation")
    parser.add_argument("--duration", type=float, default=20000.)
    parser.add_argument("--h", type=float, default=.2)
    parser.add_argument("--sample-dt", type=float, default=2.)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--archival-flags", action="store_true",
                        help="Use the original -march=native -ffast-math compiler flags")
    args = parser.parse_args()
    print(json.dumps(simulate(args.seed, args.output, args.duration, args.h,
                              args.sample_dt, args.compiler, args.archival_flags), indent=2))
