# Two sides of the 5% threshold

The two files use the same synthetic graph structure. The [generator](../crates/rp-cli/src/cert_bench_syn.rs) varies the first translation coordinate of the second pose until the bound approaches the requested value. It disables the absolute test for these examples. They illustrate a decision boundary, so they cannot estimate success rates on real sequences.

| Output | [Graph A](gate_boundary_4p8pct.json) | [Graph B](gate_boundary_5p2pct.json) |
| --- | ---: | ---: |
| Poses | 10 | 10 |
| `relative_gap_indep`, rounded | 0.048 | 0.052 |
| `schema_valid` | true | true |
| `exported_bounds_consistent` | true | true |
| `decision_agrees` | true | true |
| `cert_gate_kind_indep` | `relative_5pct` | `uncertified` |
| `independent_certified` | true | false |
| Process exit code | 0 | 1 |

From the repository root, inspect graph B.

```sh
cargo run --quiet --release --locked -p rp-cli --bin rp-cli -- verify-cert --bundle examples/gate_boundary_5p2pct.json
```

The checker writes a JSON report to standard output before exiting with code 1. A malformed graph can also produce a nonzero exit code. If the report is missing, the schema is invalid or the exported bounds are inconsistent, investigate the input before interpreting the verdict.

For a machine-readable result, run `python scripts/verify.py`. The script tests both expected decisions, then changes the number of poses to zero in a temporary file. It expects that file to be rejected. The complete test run returns 0 on success.

## Why an upper bound matters

Imagine a candidate with cost 100. A bound of 4.8% guarantees that a better solution could save at most about 4.8 cost units. With a bound of 5.2%, the true saving could still be zero. Refusing the certificate simply leaves the requested 5% guarantee unresolved.

These bounds apply to the exported problem. Changing the associations, the weights or the observations changes the problem and calls for a fresh check.

[Setup and replay](../REPRODUCING.md) · [Back to CertiVIO](../README.md)
