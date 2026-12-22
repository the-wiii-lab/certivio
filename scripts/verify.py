"""Build CertiVIO and exercise the documented examples from any directory."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from xml.etree import ElementTree

from check_examples import check

ROOT = Path(__file__).resolve().parents[1]


def run(*args, capture=False):
    print("+", " ".join(map(str, args)), flush=True)
    return subprocess.run(
        args,
        cwd=ROOT,
        check=True,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE if capture else None,
    )


def check_docs():
    for file in (
        "README.md",
        "REPRODUCING.md",
        "CONTRIBUTING.md",
        "examples/README.md",
    ):
        path = ROOT / file
        text = path.read_text(encoding="utf-8")
        if text.count("```") % 2:
            raise ValueError(f"Unclosed code block in {file}")
        for match in re.finditer(r'(?:\]\(|(?:href|src)=")([^)"\s]+)', text):
            link = match[1].split("#", 1)[0]
            if not link or link.startswith("https://"):
                continue
            target = (path.parent / link).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                raise ValueError(f"Broken local link in {file}: {link}")
    chart = ElementTree.parse(ROOT / "docs/gate.svg").getroot()
    labels = " ".join(chart.itertext())
    for label in ("4.80%", "5.00%", "5.20%"):
        if label not in labels:
            raise ValueError(f"Missing chart label {label}")
    print("Local documentation links and example chart checked.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Also run regression tests and Clippy"
    )
    parser.add_argument(
        "--docs-only",
        action="store_true",
        help="Only check local links and diagram labels",
    )
    options = parser.parse_args()
    if options.docs_only and options.full:
        parser.error("--full and --docs-only are mutually exclusive")
    check_docs()
    if options.docs_only:
        return
    meta = run(
        "cargo",
        "metadata",
        "--format-version",
        "1",
        "--no-deps",
        "--locked",
        capture=True,
    )
    target = Path(json.loads(meta.stdout)["target_directory"])
    run("cargo", "build", "--release", "--locked", "-p", "rp-cli", "--bin", "rp-cli")
    binary = target / "release" / ("rp-cli.exe" if os.name == "nt" else "rp-cli")
    check(binary)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        run(binary, "export-synthetic-cert-suite", "--out-dir", directory)
        check(binary, directory)
    if options.full:
        suites = (
            (
                "rp-vision",
                "--lib",
                "--test",
                "v32_regression",
                "--test",
                "sota_algorithms",
            ),
            ("rp-cli", "--bin", "rp-cli"),
            (
                "rp-arch-tests",
                "--test",
                "architecture_boundaries",
                "--test",
                "mvcc_model_check",
                "--test",
                "zero_alloc_hotpath",
            ),
        )
        for suite in suites:
            run(
                "cargo",
                "test",
                "--locked",
                "--release",
                "-p",
                *suite,
                "--",
                "--test-threads=1",
            )
        run(
            "cargo",
            "clippy",
            "--locked",
            "--release",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        )
    print("All requested checks passed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
