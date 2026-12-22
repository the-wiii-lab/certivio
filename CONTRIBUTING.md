# Contributing to CertiVIO

For a numerical issue, include the OS, `rustc -Vv`, the full command, the observed decision and the field you expected to change. A minimal synthetic graph is usually enough. Remove local paths and keep private observations out of issues.

For a change to the verifier, add a regression test that would fail on the previous code. Include both sides of the threshold when changing a gate. Describe the floating-point assumptions behind a new bound.

Run the focused checks from the repository root.

```sh
cargo test --locked --release -p rp-vision --lib --test v32_regression --test sota_algorithms -- --test-threads=1
cargo test --locked --release -p rp-cli --bin rp-cli -- --test-threads=1
cargo test --locked --release -p rp-arch-tests --test architecture_boundaries --test mvcc_model_check --test zero_alloc_hotpath -- --test-threads=1
cargo clippy --locked --release --workspace --all-targets -- -D warnings
```

For a change to scheduling or replay, report your thread counts and compare the trajectory digest on the same machine, build and inputs. Measure timing separately on an idle machine. A deterministic trajectory does not imply identical wall-clock latency.
