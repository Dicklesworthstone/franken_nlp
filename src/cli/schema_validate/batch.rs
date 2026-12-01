//! Model-free validation over the ordered, bounded item-local batch protocol.
use std::io::BufRead;

use crate::{
    batch::{self, BatchCode, BatchDocument, BatchFault, BatchItemFailure, BatchLimits,
        BatchProcessor, BatchWork},
    grammar::CompiledSchema,
    native_engine::decode::{DecodeCancellationKind, DecodeStepControl},
};
use super::*;

#[derive(clap::Args)]
#[command(after_help = "Read one NDJSON envelope per line from stdin. The text field is the original JSON instance encoded as a string. For verbatim schemas supply task_args.source with the exact UTF-8 source for that record. A completed check emits result.valid; schema or verbatim mismatches emit valid=false and a fixed reason. Malformed or over-limit items emit doc_error. A mixed stream continues and exits nonzero. The run_complete footer is required for completeness.")]
pub(in crate::cli) struct ValidateBatch {
    /// Local schema file compiled once before the corpus is read.
    #[arg(value_name = "SCHEMA")]
    schema: PathBuf,
    /// Include bounded original byte and Unicode-scalar spans for valid verbatim fields.
    #[arg(long)]
    evidence: bool,
    /// Physical NDJSON record limit, including JSON string escaping.
    #[arg(long, default_value_t = 2 * 1024 * 1024)]
    max_line_bytes: usize,
    /// Total input bytes including delimiters, blank lines and rejected records.
    #[arg(long, default_value_t = 1024 * 1024 * 1024)]
    max_input_bytes: u64,
    /// Nonempty input records, including malformed records and explicit flushes.
    #[arg(long, default_value_t = 100_000)]
    max_requests: u64,
    /// Total emitted bytes across the whole run, including framing and evidence.
    #[arg(long, default_value_t = 1024 * 1024 * 1024)]
    max_output_bytes: u64,
    /// Shared transport and source-verification poll allowance across the entire corpus.
    #[arg(long, default_value_t = 10_000_000)]
    max_checkpoints: u64,
}

impl ValidateBatch {
    fn limits(&self) -> Result<BatchLimits, Failure> {
        if self.schema == Path::new("-") || !(1..=8 * 1024 * 1024).contains(&self.max_line_bytes)
            || self.max_checkpoints == 0 {
            return Err(Failure(ErrorCode::Usage, "invalid_corpus_configuration"));
        }
        let limits = BatchLimits { max_line_bytes: self.max_line_bytes,
            max_document_bytes: self.max_line_bytes.min(JsonLimits::default().max_input_bytes),
            max_input_bytes: self.max_input_bytes, max_requests: self.max_requests,
            max_output_bytes: self.max_output_bytes, max_output_line_bytes: MAX_REPORT_BYTES + 2048,
            max_work: BatchWork::default(), ..BatchLimits::default() };
        limits.validate().map_err(|_| Failure(ErrorCode::Usage, "invalid_corpus_limits"))?;
        Ok(limits)
    }

    pub(in crate::cli) fn run(&self, input: &mut impl BufRead, out: &mut impl Write, err: &mut impl Write) -> ExitCode {
        let result = self.limits().and_then(|limits| {
            let schema = read_schema(&self.schema, input)?;
            let mut processor = Processor { schema: &schema, evidence: self.evidence, invalid: false };
            run_stream(input, out, limits, &mut processor, &mut Quota(self.max_checkpoints))
        });
        match result {
            Ok(code) => code.as_process_exit(),
            Err(Failure(code, reason)) => {
                let _ = writeln!(err, "SCHEMA mode=validate_batch RESULT=FAIL reason={reason}");
                code.as_process_exit()
            }
        }
    }
}

struct Quota(u64);
impl DecodeStepControl for Quota {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> {
        match self.0.checked_sub(1) {
            Some(left) => { self.0 = left; None }
            None => Some(DecodeCancellationKind::PollQuota),
        }
    }
}

fn run_stream(input: &mut impl BufRead, out: &mut impl Write, limits: BatchLimits,
    processor: &mut Processor<'_>, quota: &mut Quota) -> Result<ErrorCode, Failure> {
    match batch::run_ndjson(input, out, processor, limits, quota) {
        Ok(summary) if summary.failed > 0 => Ok(ErrorCode::InputDecodeOrParse),
        Ok(_) if processor.invalid => Ok(ErrorCode::StructuredTaskNoResult),
        Ok(_) => Ok(ErrorCode::Ok),
        Err(error) => {
            let exit = match error.fault.code {
                BatchCode::Cancelled => ErrorCode::BudgetOrTimeout,
                BatchCode::InputIo => ErrorCode::InputDecodeOrParse,
                BatchCode::OutputIo | BatchCode::Serialization | BatchCode::InvalidExecution => ErrorCode::Generic,
                _ => ErrorCode::AdmissionOrResourceLimit,
            };
            Err(Failure(exit, "batch_did_not_complete"))
        }
    }
}

struct Processor<'a> { schema: &'a CompiledSchema, evidence: bool, invalid: bool }

#[derive(serde::Serialize)]
#[serde(untagged)]
enum Verdict {
    Valid(Report),
    Invalid { schema_version: u32, valid: bool, reason: &'static str },
}

impl BatchProcessor for Processor<'_> {
    // An object-only map also refuses serde's positional struct representation.
    type Args = serde_json::Map<String, serde_json::Value>;
    type Prepared = (String, Option<String>);
    type Output = Verdict;

    fn prepare(&mut self, document: BatchDocument<Self::Args>) -> Result<Self::Prepared, BatchItemFailure> {
        let mut args = document.task_args.unwrap_or_default();
        let source = match args.remove("source") {
            Some(serde_json::Value::String(source)) => Some(source),
            None => None,
            Some(_) => return Err(BatchItemFailure::reject(BatchCode::InvalidEnvelope)),
        };
        if !args.is_empty() || (self.schema.requires_verbatim_source() && source.is_none()) {
            return Err(BatchItemFailure::reject(BatchCode::InvalidEnvelope));
        }
        if source.as_ref().is_some_and(|s| s.len() > SourceRuntimeLimits::default().index.max_source_bytes) {
            return Err(BatchItemFailure::reject(BatchCode::DocumentLimit));
        }
        Ok((document.text, source))
    }

    fn planned_work(&self, _: &Self::Prepared) -> BatchWork { BatchWork::default() }

    fn execute<C: DecodeStepControl>(&mut self, (instance, source): Self::Prepared, control: &mut C)
        -> Result<Verdict, BatchItemFailure> {
        match validate_with_checkpoints(self.schema, &instance, source.as_deref(), self.evidence,
            || control.checkpoint(0).map_or(Ok(()), Err)) {
            Ok(report) => Ok(Verdict::Valid(report)),
            Err(InstanceError::Stopped(cause)) => Err(BatchItemFailure::fatal(BatchFault::cancelled(cause))),
            Err(InstanceError::Validation(Failure(ErrorCode::StructuredTaskNoResult, reason))) => {
                self.invalid = true;
                Ok(Verdict::Invalid { schema_version: 1, valid: false, reason })
            }
            Err(InstanceError::Validation(Failure(code, _))) => match code {
                ErrorCode::InputDecodeOrParse => Err(BatchItemFailure::reject(BatchCode::InvalidJson)),
                ErrorCode::AdmissionOrResourceLimit => Err(BatchItemFailure::reject(BatchCode::Admission)),
                _ => Err(BatchItemFailure::fatal(BatchCode::InvalidExecution)),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn check(schema: &str, records: Vec<Value>, evidence: bool) -> (ErrorCode, Vec<Value>) {
        let schema = compile_json_schema(schema, CompileLimits::default()).unwrap();
        let mut processor = Processor { schema: &schema, evidence, invalid: false };
        let bytes = records.into_iter().map(|row| row.to_string()).collect::<Vec<_>>().join("\n");
        let mut out = Vec::new();
        let status = run_stream(&mut bytes.as_bytes(), &mut out, BatchLimits::default(),
            &mut processor, &mut Quota(10_000)).unwrap();
        let rows = out.split(|&b| b == b'\n').filter(|r| !r.is_empty())
            .map(|r| serde_json::from_slice(r).unwrap()).collect();
        (status, rows)
    }

    #[test]
    fn corpus_checks_the_source_of_each_record_and_keeps_private_text_out_of_results() {
        let schema = r#"{"type":"string","x-fnlp-source":"verbatim"}"#;
        let instance = r#""狐狐""#;
        let (status, rows) = check(schema, vec![
            json!({"id":"first","text":instance,"task_args":{"source":"é狐狐狐"}}),
            json!({"flush":true}),
            json!({"id":"first","text":instance,"task_args":{"source":"狐"}}),
        ], true);
        assert_eq!(status, ErrorCode::StructuredTaskNoResult);
        let reports: Vec<_> = rows.iter().filter_map(|row| row.get("result")).collect();
        assert_eq!(reports.len(), 2);
        let evidence = &reports[0]["source_evidence"][0];
        assert_eq!(evidence["json_pointer"], "$");
        assert_eq!(evidence["spans"], json!([
            {"byte_start":2,"byte_end":8,"scalar_start":1,"scalar_end":3},
            {"byte_start":5,"byte_end":11,"scalar_start":2,"scalar_end":4}
        ]));
        assert_eq!(reports[1], &json!({"schema_version":1,"valid":false,"reason":"verbatim_value_absent"}));
        assert_eq!(rows.last().unwrap()["event"], "run_complete");
        assert!(!serde_json::to_string(&rows).unwrap().contains('狐'));
    }

    #[test]
    fn malformed_instances_are_isolated_and_exact_integers_survive_the_envelope() {
        let schema = r#"{"type":"object","properties":{"n":{"type":"integer","const":9007199254740993}},"required":["n"],"additionalProperties":false}"#;
        let (status, rows) = check(schema, vec![
            json!({"id":"duplicate","text":r#"{"n":0,"n":9007199254740993}"#}),
            json!({"id":"different","text":r#"{"n":9007199254740992}"#}),
            json!({"id":"exact","text":r#"{"n":9007199254740993}"#}),
        ], false);
        assert_eq!(status, ErrorCode::InputDecodeOrParse);
        let row = |id| rows.iter().find(|row| row["caller_id"].as_str() == Some(id)).unwrap();
        assert_eq!(row("duplicate")["error"]["code"], "invalid_json");
        assert_eq!(row("different")["result"]["reason"], "schema_constraint");
        assert_eq!(row("exact")["result"], json!({"schema_version":1,"valid":true,"verbatim_schema_checked":false}));
        let footer = rows.last().unwrap();
        assert_eq!(footer["summary"]["failed"], 1);
        assert_eq!(footer["summary"]["succeeded"], 2);
    }

    #[test]
    fn missing_and_unrecognized_source_arguments_cannot_inherit_prior_evidence() {
        let (status, rows) = check(r#"{"type":"string","x-fnlp-source":"verbatim"}"#, vec![
            json!({"id":"a","text":"\"x\"","task_args":{"source":"x"}}),
            json!({"id":"b","text":"\"x\""}),
            json!({"id":"c","text":"\"x\"","task_args":{"source":"x","schema":{}}}),
            json!({"id":"d","text":"\"x\"","task_args":["x"]}),
        ], false);
        assert_eq!(status, ErrorCode::InputDecodeOrParse);
        assert_eq!(rows.last().unwrap()["summary"]["failed"], 3);
        assert_eq!(rows.last().unwrap()["summary"]["succeeded"], 1);
    }
}
