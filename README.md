# CertiVIO

**How much could another round of optimization improve a stereo registration estimate?**

CertiVIO is a Rust workspace for stereo visual–inertial odometry, loop closure and numerical verification. It records a candidate solution and the fixed graph it came from. A separate checker reconstructs the objective and bounds the cost a better solution could save.

A graph can have a tight cost bound and still put the robot in the wrong place. A bad loop closure, for example, can make the wrong poses fit the measurements well. Evaluate position error separately against ground truth.

## Try two graphs

The examples use synthetic data. The workspace pins Rust 1.97.1. Install [rustup](https://rustup.rs/) and the native build tools for your system. From the repository root, run

```sh
cargo build --locked --release -p rp-cli --bin rp-cli
cargo run --locked --release -p rp-cli --bin rp-cli -- verify-cert --bundle examples/gate_boundary_4p8pct.json
```

To check both examples and one deliberately invalid graph, run the small Python script with the path to your executable. It uses only the standard library.

```sh
python scripts/check_examples.py target/release/rp-cli
```

On Windows use `python scripts/check_examples.py target/release/rp-cli.exe`. If you set `CARGO_TARGET_DIR`, use that directory in place of `target`.

| Synthetic input | Upper bound on relative improvement | Decision | CLI exit |
| --- | ---: | --- | ---: |
| [4.8%](examples/gate_boundary_4p8pct.json) | 4.80% | Certified | 0 |
| [5.2%](examples/gate_boundary_5p2pct.json) | 5.20% | Refused | 1 |

Read `schema_valid` and `exported_bounds_consistent` before interpreting the decision. Both examples have `decision_agrees = true`. That field tells you the solver and checker agree. The actual verdict is `independent_certified`. A refusal leaves the possible improvement unresolved. A malformed input can also give a nonzero exit.

## Run a stereo sequence

Use a calibrated EuRoC-style `mav0` directory with synchronized stereo frames and IMU measurements. Replace `PATH_TO_MAV0` with the local directory.

```sh
cargo run --release --locked -p rp-cli --bin rp-cli -- run-euroc --dataset PATH_TO_MAV0 --stereo --stereo-mode certi-vio-loop --threads 4 --report run.json --export-cert-bundle graph.json
cargo run --release --locked -p rp-cli --bin rp-cli -- verify-cert --bundle graph.json
```

The verifier starts at the exported camera-pair statistics. It assumes the chosen associations, weights and graph stay fixed. It cannot recover information discarded before export. The relative gate uses a positive cost denominator. A separate absolute test handles eligible near-zero cases.

## Read the code

| Question | Start here |
| --- | --- |
| When does an update become visible? | [Stereo runtime](crates/rp-runtime/src/stereo_runtime.rs) and [pose graph](crates/rp-vision/src/pose_graph.rs) |
| How are landmarks eliminated? | [Schur reduction](crates/rp-vision/src/cert_ba_schur.rs) |
| Where is the bound computed? | [Registration](crates/rp-vision/src/cert_ba_se3.rs) and [numerical bounds](crates/rp-vision/src/cert_bound.rs) |
| How does the checker reach a verdict? | [Wire format and decisions](crates/rp-cli/src/cert_audit.rs), [assembly](crates/rp-cli/src/cert_audit_asm.rs) and [factorization](crates/rp-cli/src/cert_audit_ldlt.rs) |

See [contributing and tests](CONTRIBUTING.md) and [parameter provenance](NOTICE). The software is distributed under the [Apache License 2.0](LICENSE). Obtain benchmark data separately under the terms of each provider.
