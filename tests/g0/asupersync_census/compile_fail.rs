//! OQ-35 census — compiler-enforced least-authority boundaries.
//!
//! This deliberately uses the pinned toolchain directly rather than adding a
//! release-graph dependency for a UI-test helper. Each fixture is compiled
//! against the exact `asupersync` rlib that built this feature-gated target.
//! This target proves only a static narrowing boundary. It does not establish
//! that ambient `Cx::current()` enforces reduced effects. Its static
//! `Cx<cap::All>` return type also does not prove enforcement is absent;
//! `runtime_semantics` probes actual native effects separately.

use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

struct CompileFailCase {
    source: &'static str,
    required_diagnostics: &'static [&'static str],
}

const CASES: [CompileFailCase; 2] = [
    CompileFailCase {
        source: "tests/g0/compile_fail/capability_widening.rs",
        // Classic rustc reports the outer `SubsetOf` bound; newer rustc with
        // `--error-format=short` surfaces the inner capability lattice leaf
        // `(Bit<true>, Bit<false>): Le`. Both prove static widening refusal.
        required_diagnostics: &["SubsetOf", "(Bit<true>, Bit<false>): Le"],
    },
    CompileFailCase {
        source: "tests/g0/compile_fail/cx_current_regain.rs",
        required_diagnostics: &[
            "no function or associated item named",
            "no associated function or constant named",
        ],
    },
];

fn dependency_dirs() -> (PathBuf, Vec<PathBuf>) {
    let exe_dir = env::current_exe()
        .expect("census test executable path is available")
        .parent()
        .expect("census test executable has a dependency directory")
        .to_path_buf();

    // Classic Cargo layout places all `.rlib`s in `<target>/<profile>/deps` alongside the test exe.
    let classic_has_asupersync = fs::read_dir(&exe_dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .any(|entry| {
            let path = entry.path();
            path.extension().is_some_and(|ext| ext == "rlib")
                && path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with("libasupersync-"))
        });
    if classic_has_asupersync {
        return (exe_dir.clone(), vec![exe_dir]);
    }

    // Cargo fine-grained build-dir layout places each crate artifact under
    // `<target>/<profile>/build/<crate>/<hash>/out/`.
    if let Some(build_root) = exe_dir
        .ancestors()
        .find(|ancestor| ancestor.file_name().is_some_and(|name| name == "build"))
    {
        let mut dirs = Vec::new();
        if let Ok(crates) = fs::read_dir(build_root) {
            for crate_entry in crates.filter_map(Result::ok) {
                if let Ok(hashes) = fs::read_dir(crate_entry.path()) {
                    for hash_entry in hashes.filter_map(Result::ok) {
                        let out_dir = hash_entry.path().join("out");
                        if out_dir.is_dir() {
                            dirs.push(out_dir);
                        }
                    }
                }
            }
        }
        dirs.sort();
        if !dirs.is_empty() {
            return (exe_dir, dirs);
        }
    }

    (exe_dir.clone(), vec![exe_dir])
}

fn asupersync_rlib(dependency_dirs: &[PathBuf]) -> PathBuf {
    let mut candidates = Vec::new();
    for dir in dependency_dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for path in entries.filter_map(Result::ok).map(|entry| entry.path()) {
            if path
                .extension()
                .is_some_and(|extension| extension == "rlib")
                && path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with("libasupersync-"))
            {
                candidates.push(path);
            }
        }
    }
    candidates.sort();
    assert_eq!(
        candidates.len(),
        1,
        "census requires one unambiguous asupersync artifact; use the isolated census target directory, found: {candidates:?}"
    );
    let rlib = candidates.pop().expect("one checked asupersync artifact");
    let rmeta = rlib.with_extension("rmeta");
    if rmeta.is_file() { rmeta } else { rlib }
}

fn compile_failure(
    case: &CompileFailCase,
    out_dir: &Path,
    dependency_dirs: &[PathBuf],
    asupersync: &Path,
) -> String {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let source = manifest_dir.join(case.source);
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| OsString::from("rustc"));
    let extern_argument = format!("asupersync={}", asupersync.display());
    let mut cmd = Command::new(rustc);
    cmd.arg("--edition=2024")
        .arg("--crate-type=bin")
        .arg("--emit=metadata")
        .arg("--error-format=short")
        .arg("--out-dir")
        .arg(out_dir);
    for dir in dependency_dirs {
        cmd.arg("-L").arg(format!("dependency={}", dir.display()));
    }
    let output = cmd
        .arg("--extern")
        .arg(extern_argument)
        .arg(&source)
        .output()
        .expect("pinned rustc starts the compile-fail fixture");
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "{} unexpectedly compiled; OQ-35 least-authority boundary regressed",
        case.source
    );
    assert!(
        case.required_diagnostics
            .iter()
            .any(|needle| diagnostics.contains(needle)),
        "{} failed for the wrong reason; expected diagnostic containing one of {:?}, got:\n{}",
        case.source,
        case.required_diagnostics,
        diagnostics
    );
    diagnostics
}

#[test]
fn static_widening_and_no_generic_restricted_current_api_fail_to_compile() {
    let (out_dir, dep_dirs) = dependency_dirs();
    let asupersync = asupersync_rlib(&dep_dirs);

    for case in &CASES {
        let diagnostics = compile_failure(case, &out_dir, &dep_dirs, &asupersync);
        println!(
            "G0_CENSUS item=compile-fail-suite case={} result=expected-failure diagnostic={:?}",
            case.source, case.required_diagnostics,
        );
        assert!(
            !diagnostics.is_empty(),
            "a rejected fixture must retain compiler diagnostics"
        );
    }

    println!(
        "G0_CENSUS item=compile-fail-suite RESULT=RATIFIED evidence=restricted-to-all-rejected+generic-restricted-current-api-absent;no-ambient-authority-claim"
    );
}
