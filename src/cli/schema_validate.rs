//! Model-free verification of externally supplied extraction results.
use std::{
    convert::Infallible,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use crate::{
    error::ErrorCode,
    grammar::{CompileLimits, compile_json_schema, runtime::SourceRuntimeLimits},
    local_io,
    textutil::{TextError, read_utf8},
    validation::{self, JsonLimits, JsonParseErrorKind, grounded_fields::{
        EvidenceMode, FieldGroundingError, GroundingBudget, GroundingScanError, SourceFieldEvidence,
        verify_source_fields_with_checkpoints,
    }},
};

mod batch;
pub(super) use batch::ValidateBatch;

#[derive(clap::Args)]
pub(super) struct Validate {
    /// Schema in the supported bounded JSON-Schema subset.
    #[arg(value_name = "SCHEMA")]
    schema: PathBuf,
    /// UTF-8 JSON instance. Use '-' for stdin on at most one input.
    #[arg(value_name = "INSTANCE", default_value = "-")]
    instance: PathBuf,
    /// Exact original UTF-8 document, required for schemas declaring verbatim fields.
    #[arg(long, value_name = "DOCUMENT")]
    source: Option<PathBuf>,
    /// Include verified byte and Unicode-scalar spans for every verbatim field.
    /// Repeated matches return every occurrence in original source order.
    #[arg(long)]
    evidence: bool,
}

#[derive(Debug, Eq, PartialEq)]
struct Failure(ErrorCode, &'static str);

fn read(path: &Path, input: &mut impl Read, cap: usize) -> Result<String, Failure> {
    let result = if path == Path::new("-") {
        read_utf8(input, cap)
    } else {
        let mut file = local_io::open_document(path)
            .map_err(|_| Failure(ErrorCode::InputDecodeOrParse, "regular_input_open_failed"))?;
        read_utf8(&mut file, cap)
    };
    result.map_err(|error| match error {
        TextError::InputBudget | TextError::AllocationRefused =>
            Failure(ErrorCode::AdmissionOrResourceLimit, "input_limit"),
        _ => Failure(ErrorCode::InputDecodeOrParse, "invalid_utf8_or_read_failed"),
    })
}

const MAX_REPORT_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, PartialEq, serde::Serialize)]
struct Report {
    schema_version: u32,
    valid: bool,
    verbatim_schema_checked: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_evidence: Option<Vec<SourceFieldEvidence>>,
}

fn validate_instance(schema: &crate::grammar::CompiledSchema, instance: &str, source: Option<&str>,
    evidence: bool) -> Result<Report, Failure> {
    validate_with_checkpoints(schema, instance, source, evidence, || Ok::<(), Infallible>(()))
        .map_err(|error| match error {
            InstanceError::Validation(failure) => failure,
            InstanceError::Stopped(never) => match never {},
        })
}

enum InstanceError<E> { Validation(Failure), Stopped(E) }

impl<E> From<Failure> for InstanceError<E> {
    fn from(failure: Failure) -> Self { Self::Validation(failure) }
}

fn read_schema(path: &Path, input: &mut impl Read) -> Result<crate::grammar::CompiledSchema, Failure> {
    let limits = CompileLimits::default();
    let text = read(path, input, limits.max_schema_bytes)?;
    compile_json_schema(&text, limits)
        .map_err(|_| Failure(ErrorCode::SchemaOrRecipeCompile, "schema_compile_failed"))
}

fn validate_with_checkpoints<E>(schema: &crate::grammar::CompiledSchema, instance: &str, source: Option<&str>,
    evidence: bool, checkpoint: impl FnMut() -> Result<(), E>) -> Result<Report, InstanceError<E>> {
    let limits = JsonLimits::for_schema_instance(CompileLimits::default().max_output_bytes);
    let value = validation::json::parse_json_with_node_limit(instance, limits, 65_536)
        .map_err(|error| match error.kind() {
            JsonParseErrorKind::Resource => Failure(ErrorCode::AdmissionOrResourceLimit, "instance_limit"),
            _ => Failure(ErrorCode::InputDecodeOrParse, "invalid_instance_json"),
        })?;
    validation::validate_value(schema.root(), &value)
        .map_err(|_| Failure(ErrorCode::StructuredTaskNoResult, "schema_constraint"))?;
    let grounded = schema.requires_verbatim_source();
    let fields = if grounded {
        let source = source.ok_or(Failure(ErrorCode::Usage, "verbatim_source_required"))?;
        let mode = if evidence { EvidenceMode::RecoverBounded { max_pointer_bytes: MAX_REPORT_BYTES } }
            else { EvidenceMode::CheckOnly };
        verify_source_fields_with_checkpoints(schema.root(), &value, source, GroundingBudget::default(),
            mode, checkpoint)
            .map_err(|err| match err {
                GroundingScanError::Checkpoint(cause) => InstanceError::Stopped(cause),
                GroundingScanError::Verification(FieldGroundingError::Absent) =>
                    Failure(ErrorCode::StructuredTaskNoResult, "verbatim_value_absent").into(),
                GroundingScanError::Verification(FieldGroundingError::Shape) =>
                    Failure(ErrorCode::Generic, "validator_shape_disagreement").into(),
                GroundingScanError::Verification(_) =>
                    Failure(ErrorCode::AdmissionOrResourceLimit, "source_verification_limit").into(),
            })?
    } else { Vec::new() };
    let report = Report { schema_version: 1, valid: true, verbatim_schema_checked: grounded,
        source_evidence: evidence.then_some(fields) };
    if evidence {
        // Include the terminating newline and refuse before writing any report.
        crate::textutil::bounded_json_len(&report, MAX_REPORT_BYTES - 1)
            .map_err(|_| Failure(ErrorCode::AdmissionOrResourceLimit, "evidence_report_limit"))?;
    }
    Ok(report)
}

impl Validate {
    fn check(&self, input: &mut impl Read) -> Result<Report, Failure> {
        let stdin_paths = [Some(self.schema.as_path()), Some(self.instance.as_path()), self.source.as_deref()]
            .into_iter().flatten().filter(|path| *path == Path::new("-")).count();
        if stdin_paths > 1 { return Err(Failure(ErrorCode::Usage, "inputs_share_stdin")); }

        let schema = read_schema(&self.schema, input)?;
        if schema.requires_verbatim_source() && self.source.is_none() {
            return Err(Failure(ErrorCode::Usage, "verbatim_source_required"));
        }
        let instance = read(&self.instance, input, JsonLimits::default().max_input_bytes)?;
        let source = self.source.as_deref().map(|path|
            read(path, input, SourceRuntimeLimits::default().index.max_source_bytes)).transpose()?;
        validate_instance(&schema, &instance, source.as_deref(), self.evidence)
    }

    pub(super) fn run(&self, input: &mut impl Read, out: &mut impl Write, err: &mut impl Write) -> ExitCode {
        match self.check(input) {
            Ok(report) => {
                if serde_json::to_writer(&mut *out, &report).is_ok()
                    && out.write_all(b"\n").and_then(|()| out.flush()).is_ok() {
                    ExitCode::SUCCESS
                } else { ErrorCode::Generic.as_process_exit() }
            }
            Err(Failure(code, reason)) => {
                let _ = writeln!(err, "SCHEMA mode=validate RESULT=FAIL reason={reason}");
                code.as_process_exit()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_nested_verbatim_values_against_original_unicode_with_repeated_occurrences() {
        let schema = compile_json_schema(
            r#"{"type":"array","maxItems":4,"items":{"type":"string","x-fnlp-source":"verbatim"}}"#,
            CompileLimits::default()).unwrap();
        let instance = r#"["\u00e9","fox"]"#;
        assert_eq!(validate_instance(&schema, instance, Some("é fox é"), false).map(|_| ()), Ok(()));
        assert_eq!(validate_instance(&schema, instance, Some("e fox"), false),
            Err(Failure(ErrorCode::StructuredTaskNoResult, "verbatim_value_absent")));
        assert_eq!(validate_instance(&schema, instance, None, false),
            Err(Failure(ErrorCode::Usage, "verbatim_source_required")));
    }

    #[test]
    fn offline_and_native_validators_agree_on_encoded_and_decoded_string_limits() {
        let limits = CompileLimits::default();
        let schema = r#"{"type":"string"}"#;
        let compiled = compile_json_schema(schema, limits).unwrap();
        let runtime = crate::grammar::runtime::JsonProgram::compile(schema, limits).unwrap();
        let verdict = |instance: &str| validate_instance(&compiled, instance, None, false).map(drop);

        for value in ["a".repeat(limits.max_string_bytes), "\n".repeat(limits.max_string_bytes)] {
            let instance = serde_json::to_string(&value).unwrap();
            assert!(instance.len() > JsonLimits::default().max_string_lexeme_bytes);
            runtime.validate_json(&instance).unwrap();
            validation::validate_json(compiled.root(), &instance).unwrap();
            assert_eq!(verdict(&instance), Ok(()));
        }

        let decoded_overflow = serde_json::to_string(&"a".repeat(limits.max_string_bytes + 1)).unwrap();
        assert!(runtime.validate_json(&decoded_overflow).is_err());
        assert_eq!(verdict(&decoded_overflow),
            Err(Failure(ErrorCode::StructuredTaskNoResult, "schema_constraint")));
        let encoded_overflow = format!(r#""{}""#, r"\u0000".repeat(limits.max_output_bytes / 6 + 1));
        assert!(runtime.validate_json(&encoded_overflow).is_err());
        assert_eq!(verdict(&encoded_overflow),
            Err(Failure(ErrorCode::AdmissionOrResourceLimit, "instance_limit")));
    }

    #[test]
    fn exact_numbers_duplicate_keys_and_schema_constraints_use_independent_validation() {
        let schema = compile_json_schema(r#"{"type":"object","properties":{"n":{"type":"integer","const":9007199254740993}},"required":["n"],"additionalProperties":false}"#,
            CompileLimits::default()).unwrap();
        assert_eq!(validate_instance(&schema, r#"{"n":9007199254740993}"#, None, false).map(|_| ()), Ok(()));
        assert_eq!(validate_instance(&schema, r#"{"n":9007199254740992}"#, None, false),
            Err(Failure(ErrorCode::StructuredTaskNoResult, "schema_constraint")));
        assert_eq!(validate_instance(&schema, r#"{"n":1,"n":9007199254740993}"#, None, false),
            Err(Failure(ErrorCode::InputDecodeOrParse, "invalid_instance_json")));
    }

    #[test]
    fn evidence_returns_original_coordinates_for_all_occurrences_without_field_values() {
        let schema = compile_json_schema(
            r#"{"type":"object","properties":{"a/b~":{"type":"array","maxItems":2,"items":{"type":"string","x-fnlp-source":"verbatim"}}},"required":["a/b~"],"additionalProperties":false}"#,
            CompileLimits::default()).unwrap();
        let instance = r#"{"a/b~":["狐狐"]}"#;
        let src = "é狐狐狐";
        let report = validate_instance(&schema, instance, Some(src), true).unwrap();
        let json = serde_json::to_value(report).unwrap();
        let entry = &json["source_evidence"][0];
        assert_eq!(entry["json_pointer"], "/a~1b~0/0");
        assert_eq!(entry["occurrence"], "ambiguous");
        assert_eq!(entry["spans"], serde_json::json!([
            {"byte_start":2,"byte_end":8,"scalar_start":1,"scalar_end":3},
            {"byte_start":5,"byte_end":11,"scalar_start":2,"scalar_end":4}
        ]));
        assert!(!json.to_string().contains('狐'));
        let plain = validate_instance(&schema, instance, Some(src), false).unwrap();
        assert_eq!(serde_json::to_string(&plain).unwrap(),
            r#"{"schema_version":1,"valid":true,"verbatim_schema_checked":true}"#);
        assert_eq!(validate_instance(&schema, instance, Some("狐"), true),
            Err(Failure(ErrorCode::StructuredTaskNoResult, "verbatim_value_absent")));
    }

    #[test]
    fn conflicting_stdin_roles_emit_no_result_and_consume_no_input() {
        let command = Validate { schema: "-".into(), instance: "-".into(), source: None, evidence: true };
        let mut input = std::io::Cursor::new(b"untouched");
        let (mut out, mut err) = (Vec::new(), Vec::new());
        assert_eq!(command.run(&mut input, &mut out, &mut err), ErrorCode::Usage.as_process_exit());
        assert!(out.is_empty());
        assert_eq!(input.position(), 0);
        assert!(String::from_utf8(err).unwrap().contains("inputs_share_stdin"));
    }
}
