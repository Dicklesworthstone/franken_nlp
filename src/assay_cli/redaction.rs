//! Evaluate a frozen rules-only source corpus without a model or runtime.
use super::*;
use crate::assay::redaction::{self, PROTOCOL};

#[derive(Args)]
pub(crate) struct Command {
    /// Describe the accepted manifest, rows and measurements without opening files.
    #[arg(long, exclusive = true)]
    schema: bool,
    /// Manifest pinning the exact case bytes, locked document ids and rule policy.
    #[arg(long, required_unless_present = "schema")]
    suite: Option<PathBuf>,
    /// Annotated UTF-8 NDJSON, or '-' for stdin.
    #[arg(long, default_value = "-")]
    cases: PathBuf,
    /// Owner-protected file containing exactly 32 secret commitment-key bytes.
    #[arg(long, required_unless_present = "schema")]
    key_file: Option<PathBuf>,
    #[arg(long, required_unless_present = "schema")]
    key_id: Option<String>,
    #[arg(long, required_unless_present = "schema")]
    namespace: Option<String>,
    /// Return insufficient_data below this locked population size (minimum 5).
    #[arg(long, default_value_t = 20)]
    minimum_documents: usize,
    /// New protected report file; omission or '-' writes the complete report to stdout.
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,
}

pub(super) fn definition() -> clap::Command {
    Command::augment_args(clap::Command::new("redact-rules").about(
        "Replay deterministic rules on annotated text and measure PII exposure and over-redaction"))
}

impl Command {
    pub(super) fn run(self, input: &mut impl Read, output: &mut impl Write, errors: &mut impl Write) -> ExitCode {
        match self.emit(input, output) {
            Ok(()) => ExitCode::SUCCESS,
            Err(mut failure) => {
                failure.protocol = PROTOCOL;
                if let Ok(bytes) = assay::render(&failure, Limits::default()) {
                    let _ = errors.write_all(&bytes).and_then(|()| errors.flush());
                }
                failure.code.as_process_exit()
            }
        }
    }

    fn emit(&self, input: &mut impl Read, output: &mut impl Write) -> Result<(), Failure> {
        let limits = Limits::default();
        if self.schema {
            let schema = serde_json::json!({
                "schema_version":1, "protocol":PROTOCOL, "operation":"eval",
                "manifest":{"schema_version":1,"task":"redact-rules","dataset_version":"v1",
                    "rules":{"enabled":["email","phone","url","ip_address","credit_card"]},
                    "expected_input_sha256":"lowercase SHA-256 of exact NDJSON bytes","locked_test_ids":["doc-1"]},
                "row":{"id":"doc-1","text":"a@example.org","spans":[{"kind":"email","byte_start":0,"byte_end":13}]},
                "gold":"Complete caller-annotated PII spans; ends are exclusive original UTF-8 byte offsets. Overlap is allowed. Exact duplicate typed spans, source documents, and IDs are rejected.",
                "scope":"Production rules, overlap union, scalar mask edits and fresh rule scan on edited text. No NER or model load.",
                "metrics":"Original-byte precision/recall count union coverage. Full-span recall is independent of detector label. Per-detector precision and recall require exact label and boundaries. Zero denominators give null.",
                "limits":{"max_input_bytes":limits.max_input_bytes,"max_suite_bytes":limits.max_manifest_bytes,
                    "max_line_bytes":limits.max_line_bytes,"max_rows":limits.max_rows,"max_gold_spans_per_row":4096},
                "privacy":"Report contains aggregate counts, public dataset version, rule policy and keyed bindings. Gold quality and completeness are caller declarations."
            });
            let bytes = assay::render(&schema, limits)?;
            return output.write_all(&bytes).and_then(|()| output.flush()).map_err(|_| output_failure());
        }
        let suite_path = self.suite.as_deref().ok_or_else(invalid_options)?;
        let key_path = self.key_file.as_deref().ok_or_else(invalid_options)?;
        let key_id = self.key_id.as_deref().ok_or_else(invalid_options)?;
        let namespace = self.namespace.as_deref().ok_or_else(invalid_options)?;
        if !identifier(key_id) || !identifier(namespace) || !(5..=100_000).contains(&self.minimum_documents)
            || [suite_path, key_path].iter().any(|p| p.as_os_str().is_empty() || p.as_os_str() == "-") {
            return Err(invalid_options());
        }
        let destination = self.output.as_deref().filter(|p| p.as_os_str() != "-")
            .map(Destination::prepare).transpose().map_err(file_failure)?;
        let key = read_key(key_path, key_id)?;
        let manifest = read_file(suite_path, limits.max_manifest_bytes)?;
        let cases = if self.cases.as_os_str() == "-" { read_bytes(input, limits.max_input_bytes)? }
            else { read_file(&self.cases, limits.max_input_bytes)? };
        let report = redaction::evaluate(&manifest, &cases, &key, namespace, self.minimum_documents, limits)?;
        let bytes = assay::render(&report, limits)?;
        match destination {
            Some(destination) => destination.stage(&bytes).and_then(|stage| stage.publish()).map_err(file_failure),
            None => output.write_all(&bytes).and_then(|()| output.flush()).map_err(|_| output_failure()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn schema_uses_public_command_and_requires_no_model_key_or_input() {
        let cmd = clap::Command::new("fnlp").subcommands(super::super::definitions()).try_get_matches_from(["fnlp", "eval", "redact-rules", "--schema"]).unwrap();
        let (name, args) = cmd.subcommand().unwrap();
        let selected = AssayCommand::from_matches(name, args).unwrap();
        let mut out = Vec::new(); let mut err = Vec::new();
        let code = selected.run(&mut std::io::empty(), &mut out, &mut err);
        assert_eq!(code, ExitCode::SUCCESS); assert!(err.is_empty());
        let schema: serde_json::Value = super::super::strict_json(&out).unwrap();
        assert_eq!(schema["protocol"], PROTOCOL);
    }
}
