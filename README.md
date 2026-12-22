<p align="center">
  <a href="https://github.com/the-wiii-lab"><img src="https://raw.githubusercontent.com/the-wiii-lab/.github/f2ad7365f5aa42e25504e4b049c7921bb5fe32af/profile/assets/avatar.png" width="68" height="68" alt="The Wiii Lab"></a>
</p>

<h1 align="center">CertiVIO</h1>

<p align="center">Stereo-inertial SLAM in Rust with independently checkable bounds on registration cost</p>

<p align="center">
  <a href="REPRODUCING.md">Setup</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="REPRODUCING.md#run-a-stereo-sequence">Run your data</a> ·
  <a href="CONTRIBUTING.md">Contribute</a> ·
  <a href="CITATION.cff">Cite</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

**If the optimizer kept running, how much could the cost still fall?**

CertiVIO saves the estimated poses and the fixed registration graph behind them. A separate checker uses the exported camera-pair statistics to bound how much a better solution could reduce the cost with the same observations, associations and weights.

Consider two synthetic graphs with ten poses each. On the first, the checker bounds any further improvement at about 4.8%. On the second, its bound reaches 5.2%. The second result leaves the 5% question open. A better solution might save much less.

![Upper bounds on possible improvement for two synthetic graphs. Graph A passes at 4.80 percent. Graph B is refused at 5.20 percent.](docs/gate.svg)

## Try it

With [Rust via rustup](https://rustup.rs/), native build tools and Python 3.11 or later, run

```sh
git clone https://github.com/the-wiii-lab/certivio.git
cd certivio
python scripts/verify.py
```

The first build downloads the locked dependencies. The script checks both files, regenerates the examples in a temporary directory and repeats the checks. It also verifies that a malformed graph is rejected. No benchmark downloads or Python packages are needed.

```text
gate_boundary_4p8pct.json   4.80%   certified
gate_boundary_5p2pct.json   5.20%   refused
invalid.json   invalid graph rejected
```

Prefer Rust alone? Check [graph A](examples/gate_boundary_4p8pct.json) directly.

```sh
cargo run --quiet --release --locked -p rp-cli --bin rp-cli -- verify-cert --bundle examples/gate_boundary_4p8pct.json
```

## Read the verdict

The verifier checks the export, constructs a feasible candidate and evaluates the bound. Compare the [two example reports](examples/README.md) before using the result in another program.

| Question | Field | Graph A | Graph B |
| --- | --- | :---: | :---: |
| Did the input pass schema checks? | `schema_valid` | true | true |
| Do the solver and checker agree? | `decision_agrees` | true | true |
| Did the relative certificate pass? | `certified_relative_5pct` | true | false |
| Did the checker issue a certificate? | `independent_certified` | true | false |

**A cost bound has no units of distance.** If a loop closure links two different corridors, the wrong trajectory can still fit that graph well. Measure trajectory error separately against ground truth.

## Follow a frame through the system

| Step | Implementation |
| --- | --- |
| Process stereo frames and IMU samples | [Stereo runtime](crates/rp-runtime/src/stereo_runtime.rs) |
| Apply graph updates | [Pose graph](crates/rp-vision/src/pose_graph.rs) |
| Eliminate landmarks and evaluate the candidate | [Schur reduction](crates/rp-vision/src/cert_ba_schur.rs) · [Registration](crates/rp-vision/src/cert_ba_se3.rs) |
| Export the fixed problem and recompute the bound | [Export](crates/rp-vision/src/cert_ba_export.rs) · [Assembly](crates/rp-cli/src/cert_audit_asm.rs) · [Factorization](crates/rp-cli/src/cert_audit_ldlt.rs) · [Verdict](crates/rp-cli/src/cert_audit.rs) |

[Run a stereo sequence](REPRODUCING.md#run-a-stereo-sequence) with your own calibration and measurements. See [NOTICE](NOTICE) for the training inputs of the bundled parameters. Cite the [software](CITATION.cff) together with the commit used for your experiment.
