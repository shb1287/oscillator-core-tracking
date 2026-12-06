"""Optional reproduction of packaged Hilbert phases from the public raw CSVs.

The original data archive is not redistributed. Obtain the archive identified
in docs/scn_data.md, then run:
    python prepare_scn.py --archive /path/to/scn-resynchronization-data-2016-master.zip

This script writes to a separate results directory and checks phases and masks
against the packaged inputs. It never overwrites data/scn/.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from src.scn_phase import extract_phase

ROOT = Path(__file__).resolve().parent
TTX = (90, 109, 82, 107, 113)
WASH = (234, 252, 224, 240, 242)


def run(archive: Path, output: Path):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    receipt = dict(archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(), recordings=[])
    with ZipFile(archive) as source:
        for index, (ttx, wash) in enumerate(zip(TTX, WASH), 1):
            suffix = f"/full_time_trajectories/scn{index}_full_data.csv"
            matches = [name for name in source.namelist() if name.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"Expected one archive member ending in {suffix}")
            raw = source.read(matches[0])
            intensity = np.loadtxt(io.BytesIO(raw), delimiter=",")
            # Original row zero is assigned 0 h, exactly as in the archived analysis.
            result = extract_phase(intensity, np.arange(len(intensity), dtype=float),
                                   ttx_h=ttx, wash_h=wash)
            selected = (result["time_h"] >= wash + 24) & (result["time_h"] <= wash + 120)
            theta, valid = result["theta"][selected], result["valid"][selected]
            peak_theta, peak_valid = result["peak_theta"][selected], result["peak_valid"][selected]
            with np.load(ROOT / "data" / "scn" / f"SCN{index}.npz") as archived:
                # Circular comparison avoids a false mismatch at the -pi/pi seam.
                error = np.abs(np.angle(np.exp(1j * (theta - archived["theta"]))))
                if not np.array_equal(valid, archived["valid"]):
                    raise AssertionError(f"SCN{index}: observation masks differ from archived inputs")
                np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(peak_valid, archived["peak_valid"])
                peak_error = np.abs(np.angle(np.exp(1j * (peak_theta - archived["peak_theta"]))))
                np.testing.assert_allclose(peak_error[peak_valid], 0, rtol=0, atol=1e-12)
            np.savez_compressed(output / f"SCN{index}_phases.npz", theta=theta, valid=valid,
                                peak_theta=peak_theta, peak_valid=peak_valid,
                                after_wash=result["time_h"][selected] - wash)
            receipt["recordings"].append(dict(recording=f"SCN{index}",
                raw_member=matches[0], raw_member_sha256=hashlib.sha256(raw).hexdigest(),
                ttx_h=ttx, wash_h=wash, cells=int(theta.shape[1]),
                phase_mask_matches=True, peak_phase_mask_matches=True,
                max_circular_phase_error=float(np.nanmax(error)),
                max_circular_peak_phase_error=float(np.nanmax(peak_error[peak_valid]))))
            print(f"SCN{index}: raw-input phase/mask comparison passed", flush=True)
    (output / "preprocessing_verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "scn_preprocessing")
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.output), indent=2))
