use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or(manifest_dir)
}

fn parse_dependencies_section(toml_text: &str) -> Vec<String> {
    let mut deps = Vec::new();
    let mut in_deps = false;
    for raw_line in toml_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            in_deps = line == "[dependencies]";
            continue;
        }
        if in_deps && let Some((key, _)) = line.split_once('=') {
            deps.push(key.trim().to_string());
        }
    }
    deps
}

#[test]
fn enforce_strict_ddd_crate_dag_boundaries() {
    let root = workspace_root();

    let rules: &[(&str, &[&str])] = &[
        (
            "rp-domain",
            &[
                "rp-vision",
                "rp-runtime",
                "rp-replay",
                "rp-eval",
                "rp-viz",
                "rp-cli",
                "kornia-image",
                "kornia-imgproc",
                "kornia-3d",
                "kornia-apriltag",
                "rerun",
                "clap",
                "tokio",
            ],
        ),
        (
            "rp-vision",
            &[
                "rp-runtime",
                "rp-replay",
                "rp-eval",
                "rp-viz",
                "rp-cli",
                "rerun",
                "clap",
                "tokio",
            ],
        ),
        (
            "rp-runtime",
            &[
                "rp-replay",
                "rp-eval",
                "rp-viz",
                "rp-cli",
                "rerun",
                "clap",
                "tokio",
            ],
        ),
        (
            "rp-replay",
            &[
                "rp-vision",
                "rp-runtime",
                "rp-eval",
                "rp-viz",
                "rp-cli",
                "rerun",
                "clap",
            ],
        ),
        (
            "rp-eval",
            &[
                "rp-vision",
                "rp-runtime",
                "rp-replay",
                "rp-viz",
                "rp-cli",
                "rerun",
                "clap",
            ],
        ),
        (
            "rp-viz",
            &["rp-vision", "rp-runtime", "rp-replay", "rp-cli", "clap"],
        ),
    ];

    for &(crate_name, forbidden) in rules {
        let cargo_path = root.join("crates").join(crate_name).join("Cargo.toml");
        let text = fs::read_to_string(&cargo_path).ok();
        assert!(text.is_some(), "missing {}", cargo_path.display());
        let deps = parse_dependencies_section(&text.unwrap_or_default());
        for &banned in forbidden {
            assert!(
                !deps.iter().any(|d| d == banned),
                "architecture violation: crate `{crate_name}` must NOT depend on `{banned}`"
            );
        }
    }
}

#[test]
fn enforce_determinism_hygiene_in_core_crates() {
    let root = workspace_root();
    let deterministic_crates = ["rp-domain", "rp-vision", "rp-runtime"];
    let banned_tokens = [
        "HashMap",
        "HashSet",
        "thread_rng",
        "OsRng",
        "SystemTime::now",
        "Instant::now",
    ];

    for crate_name in deterministic_crates {
        let src_dir = root.join("crates").join(crate_name).join("src");
        let entries = fs::read_dir(&src_dir).ok();
        assert!(entries.is_some(), "missing {}", src_dir.display());
        if let Some(iter) = entries {
            for entry in iter.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                    continue;
                }
                let content = fs::read_to_string(&path).unwrap_or_default();
                for token in banned_tokens {
                    assert!(
                        !content.contains(token),
                        "determinism violation in {}: forbidden non-deterministic token `{token}`",
                        path.display()
                    );
                }
                let line_count = content.lines().count();
                assert!(
                    line_count <= 800,
                    "God-file violation in {}: {line_count} LOC exceeds 800-line ceiling",
                    path.display()
                );
            }
        }
    }

    // Enforce 800-LOC God-file ceiling across remaining workspace crates (Layer 1 & 2).
    let app_crates = ["rp-replay", "rp-eval", "rp-viz", "rp-cli"];
    for crate_name in app_crates {
        let src_dir = root.join("crates").join(crate_name).join("src");
        let entries = fs::read_dir(&src_dir).ok();
        assert!(entries.is_some(), "missing {}", src_dir.display());
        if let Some(iter) = entries {
            for entry in iter.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                    continue;
                }
                let content = fs::read_to_string(&path).unwrap_or_default();
                let line_count = content.lines().count();
                assert!(
                    line_count <= 800,
                    "God-file violation in {}: {line_count} LOC exceeds 800-line ceiling",
                    path.display()
                );
            }
        }
    }
}
