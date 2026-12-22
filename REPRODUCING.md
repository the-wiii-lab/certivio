# Build and reproduce the examples

## Requirements

Install [rustup](https://rustup.rs/) and a native linker. The repository pins Rust 1.97.1, Rustfmt and Clippy in [rust-toolchain.toml](rust-toolchain.toml). The wrapper uses Python 3.11 or newer with the standard library. The Rust CLI also runs on its own.

| Platform | Build tools | Python command |
| --- | --- | --- |
| Windows | Visual Studio Build Tools with Desktop development with C++ and a Windows SDK | `python` or `py -3` |
| Linux | A C/C++ toolchain, e.g. `build-essential` on Ubuntu | `python3` |
| macOS | Xcode Command Line Tools | `python3` |

Run the commands from the repository root. Use the Python command for your platform. The first build needs a network connection for the Rust toolchain and the packages in `Cargo.lock`. On a laptop, limit parallel compilation with `$env:CARGO_BUILD_JOBS = "2"` in PowerShell or `export CARGO_BUILD_JOBS=2` in a POSIX shell.

## Run the checks

```sh
python scripts/verify.py
```

This command validates documentation links, compiles the release CLI, runs the [checked-in examples](examples/README.md) and repeats the checks on freshly generated graphs. It respects `CARGO_TARGET_DIR`. Reproducibility here means the same verdicts and relative bounds within the specified tolerance. File digests can depend on toolchain and platform.

| Command | Use |
| --- | --- |
| `python scripts/verify.py --docs-only` | Local document links and diagram labels, without a Rust build |
| `python scripts/verify.py --full` | Examples, selected tests for vision, verification and runtime behavior, then workspace Clippy |
| `cargo build --locked --release -p rp-cli --bin rp-cli` | Build the CLI without Python |

After a successful build, the CLI is `target/release/rp-cli` on Unix or `target/release/rp-cli.exe` on Windows unless you configured another target directory. Run `cargo run --quiet --release --locked -p rp-cli --bin rp-cli -- --help` to see all commands. For an offline build, cache the dependencies and pinned toolchain first, then add `--offline` to the Cargo command.

## Run a stereo sequence

Start with a calibrated EuRoC-style folder. Supply image names and timestamps in the camera CSVs, the corresponding images and timestamped IMU samples. For trajectory error, include a compatible ground-truth stream with overlapping timestamps.

```text
testdata/my-sequence/mav0/
  cam0/            data.csv, sensor.yaml, data/
  cam1/            data.csv, sensor.yaml, data/
  imu0/            data.csv
  state_groundtruth_estimate0/   data.csv
```

Replace the example path with the directory that contains `cam0` and `cam1`. Choose fresh output filenames to preserve earlier runs.

```sh
cargo run --quiet --release --locked -p rp-cli --bin rp-cli -- run-euroc --dataset testdata/my-sequence/mav0 --stereo --stereo-mode certi-vio-loop --threads 4 --report run.json --export-cert-bundle graph.json
cargo run --quiet --release --locked -p rp-cli --bin rp-cli -- verify-cert --bundle graph.json
```

A run needs a candidate registration graph to export a certificate bundle. Inspect `run.json` and the run log if no bundle appears. To investigate replay differences, record the commit, `rustc -Vv`, calibration files, input digests and thread counts. Compare trajectory digests before comparing timing. Keep recordings and generated graphs out of public issues.

## Interpret the result

With a positive denominator and successful numerical checks, the relative test asks whether further improvement is bounded by 5% of the candidate cost. A separate absolute test covers eligible near-zero residuals. Use `cert_gate_kind_indep` to distinguish the two. Check `schema_valid`, `exported_bounds_consistent` and `decision_agrees` as well as the certificate fields.

The checker starts at camera-pair statistics. It cannot test whether a physical landmark was identified correctly. Use ground truth for position accuracy and disclose which parts of the route it covers.

[Training inputs](NOTICE) · [Contributing](CONTRIBUTING.md) · [Back to CertiVIO](README.md)
