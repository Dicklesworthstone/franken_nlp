use std::process::Command;

#[test]
fn early_argument_errors_keep_private_values_out_of_both_output_streams() {
    for args in [
        ["--private-document-name", "redact", "--rules-only"],
        ["private-document-name", "batch", "--unknown"],
        ["--private-document-name", "schema", "validate"],
        ["candidate", "--private-document-name", "generate"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_fnlp")).args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("invalid task arguments"));
        assert!(!stderr.contains("private-document-name"));
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[test]
fn redaction_rejects_the_same_file_in_either_stdin_role_before_output() {
    use std::{fs::{self, File, OpenOptions}, io::Write, os::unix::fs::{DirBuilderExt, OpenOptionsExt}};
    let dir = std::env::temp_dir().join(format!("fnlp-redact-stdio-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
    let path = dir.join("input");
    let mut fixture = OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path).unwrap();
    fixture.write_all(&[0;32]).unwrap();
    drop(fixture);
    for key_on_stdin in [false, true] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_fnlp"));
        cmd.args(["redact", "--rules-only", "--type-action", "email=pseudonymize",
            "--key-id", "fixture", "--namespace", "test"]);
        if key_on_stdin { cmd.arg("--key-stdin").arg(&path); }
        else { cmd.arg("--key-file").arg(&path).arg("-"); }
        let out = cmd.stdin(File::open(&path).unwrap()).output().unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&out.stderr).unwrap()["reason"], "key_file_is_also_document");
    }
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
}
