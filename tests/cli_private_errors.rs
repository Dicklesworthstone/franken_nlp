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
