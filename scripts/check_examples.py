"""Exercise both sides of the relative gate and an invalid export."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile


def verify(binary, path):
    return subprocess.run(
        [binary, "verify-cert", "--bundle", path],
        capture_output=True,
        text=True,
        timeout=60,
    )


def check(binary, folder=None):
    folder = folder or Path(__file__).resolve().parents[1] / "examples"
    for tag, gap, expected in (("4p8", 0.048, True), ("5p2", 0.052, False)):
        path = folder / f"gate_boundary_{tag}pct.json"
        result = verify(binary, path)
        try:
            report = json.loads(result.stdout)
        except ValueError as exc:
            raise RuntimeError(f"{path.name}: no report. {result.stderr}") from exc
        valid = all(
            report.get(k) is True
            for k in (
                "schema_valid",
                "decision_agrees",
                "exported_bounds_consistent",
                "finite_gap_verified",
                "rel_gap_defined_indep",
            )
        )
        measured = report["relative_gap_indep"]
        if (
            not valid
            or result.returncode != int(not expected)
            or report.get("independent_certified") is not expected
            or report.get("certified_relative_5pct") is not expected
            or not math.isclose(measured, gap, abs_tol=1e-7)
        ):
            raise RuntimeError(f"{path.name}: unexpected decision. {report}")
        print(
            f"{path.name}   {measured:.2%}   {'certified' if expected else 'refused'}"
        )
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "invalid.json"
        obj = json.loads(path.read_bytes())
        obj["n"] = 0
        bad.write_text(json.dumps(obj), encoding="utf-8")
        result = verify(binary, bad)
        if result.returncode != 1 or (
            result.stdout.strip()
            and json.loads(result.stdout).get("schema_valid") is not False
        ):
            raise RuntimeError(
                f"Unexpected handling of an invalid graph. {result.stderr}"
            )
        print("invalid.json   invalid graph rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "executable", type=Path, help="Path to the built rp-cli executable"
    )
    check(parser.parse_args().executable.resolve(strict=True))
