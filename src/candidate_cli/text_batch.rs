//! Bounded, fail-fast text generation corpus protocol, not token streaming.
use super::*;
use crate::native_engine::{portable_int8::ProjectionWork, strict_int8::Int8Work};
use serde::Deserialize;
use std::{collections::BTreeSet, io::BufRead};

pub(super) const PROTOCOL: &str = "fnlp-candidate-text-batch-v1";
pub(super) const FOOTER_BYTES: usize = 4096;

#[derive(Clone, Copy, clap::ValueEnum)]
pub(super) enum TextTask { Generate, Chat }

#[derive(Args)]
pub(crate) struct TextBatchCommand {
    /// Input is NDJSON with unique id, optional sample_index, and prompt/messages.
    #[arg(long, value_enum, default_value = "generate")]
    pub(super) task: TextTask,
    /// Shared per-record generation and host options; input is an NDJSON file.
    #[command(flatten)]
    pub(super) common: CandidateArgs,
    /// Explicit cross-document INT8 groups, 1..=64. Omitted keeps serial records.
    /// With active-rows this is the bounded preplanned request-window size.
    #[arg(long, value_name = "ROWS")]
    pub(super) cohort_rows: Option<usize>,
    /// Opt into FIFO slot refill with at most this many live KV/sampler slots.
    /// Requires cohort-rows; accepts 1..=cohort-rows. All queued output is retained.
    #[arg(long, value_name = "ROWS")]
    pub(super) active_rows: Option<usize>,
    /// Whole-corpus record ceiling. IDs are retained only for duplicate refusal.
    #[arg(long, default_value_t = 1000)]
    pub(super) max_records: u64,
    /// Entire consumed NDJSON input, including record framing and newlines.
    #[arg(long, default_value_t = 67_108_864)]
    pub(super) max_total_input_bytes: u64,
    /// Entire output transport, including the mandatory batch_complete frame.
    #[arg(long, default_value_t = 67_108_864)]
    pub(super) max_total_output_bytes: u64,
    /// Sum of admitted worst-case native forward positions, without refunds.
    #[arg(long, default_value_t = 1_000_000)]
    pub(super) max_total_forward_positions: u64,
    /// Sum of admitted worst-case projected logits, without refunds.
    #[arg(long, default_value_t = 100_000_000_000)]
    pub(super) max_total_projected_logits: u64,
    /// Sum of all admitted QK/value attention pairs, including every decoder layer.
    #[arg(long, default_value_t = 1_000_000_000_000)]
    pub(super) max_total_attention_pairs: u64,
    /// Sum of decoder AND output-head projection dot products, without refunds.
    #[arg(long, default_value_t = 10_000_000_000_000)]
    pub(super) max_total_dot_products: u64,
    /// Sum of decoder AND output-head projection multiply-accumulates.
    #[arg(long, default_value_t = 1_000_000_000_000_000)]
    pub(super) max_total_multiply_accumulates: u64,
    /// Sum of full max-checkpoints quotas reserved once per execution window.
    /// A serial record is one window; refilling a cohort never starts a new one.
    #[arg(long, default_value_t = 1_000_000_000_000)]
    pub(super) max_total_execution_checkpoints: u64,
}

pub(super) fn definition() -> clap::Command {
    let command = input_encoding::definition(TextBatchCommand::augment_args(clap::Command::new("text-batch")
        .about("Generate or chat over bounded NDJSON with one resident local INT8 model")
        .long_about("Explicit non-certified local candidate only. Each generate record is {\"id\":\"unique\",\"prompt\":\"...\"}; chat uses a messages array instead. Optional sample_index is a u64. IDs, not physical row positions, address seeded draws. Generation options apply to every record. max-input-bytes includes each record's JSON framing; max-checkpoints is per native invocation (one record by default, one whole cohort/window with --cohort-rows); timeout-seconds covers the entire invocation. One model is loaded lazily and reused. --cohort-rows groups 1..=64 documents. With --active-rows N, that group becomes a bounded preplanned FIFO window with N live KV/sampler slots: a finished slot refills while other requests continue. N must be 1..=cohort-rows. Refilling slots each reserve the longest queued context. --prefill-rows bounds TOTAL prompt/decode token rows per pack, not tokens per document; when refilling, omission uses the actual live-slot ceiling as the token width. Preparation and all retained outputs still scale with the entire queued window, not active-rows; extra packed scratch is separately admitted. Without active-rows the existing fixed-cohort modes are unchanged. Output is ordered completed-result NDJSON, never provisional tokens. Every request in the current window must finish and validate before its first result is published. The batch_complete frame plus successful process exit is required for whole-corpus success. Invalid input, duplicate IDs, budgets, native failure or a broken output stream stop the corpus without retries; earlier completed windows remain valid. No slot refill renews work or checkpoint budgets. Empty input completes without opening the model. Input is read in bounded windows, not during native execution. Blocking IO is cooperative, not preemptible. No network or tool execution."))
        .after_help("--input-encoding safe-bpe-v1 opts every complete record into bounded byte-preserving, control-excluding BPE. One tokenizer work allowance covers all messages in that record; the next record gets a fresh allowance. The five --max-total-* native work ceilings cover forward positions, projected logits, attention pairs, decoder/head dot products and multiply-accumulates across the ENTIRE invocation. Exact worst-case compiled work is reserved before inference and never refunded for early EOS or failed execution. --max-total-execution-checkpoints separately bounds the sum of full --max-checkpoints allowances: one per serial record or whole cohort/refilling window, never per live slot or prompt morsel. All work axes and checkpoint quota are admitted together before a window can execute. Native work, total input/output, record count and the invocation deadline never reset. The same exact record plans execute in serial, fixed cohorts and refilling windows. batch_complete reports complete reserved_native_work and reserved_execution_checkpoints, not actual work. The selected encoding and its limits are reported on results and batch_complete; byte-fallback adds no encoding field. Per-record encoding overrides are not accepted."));
    generation_policy::sampling(compute::definition(command).mut_arg("compute_threads", |arg| arg.help(
        "Coordinator plus persistent INT8 row workers, 1..=64. Widths above 1 require --cohort-rows. One fixed team covers the complete admitted window, including packed prompts and every --active-rows refill; it joins before any result is published. The next window forms its own team. Worker capacity covers both live documents and total --prefill-rows. Aggregate native, worker, preparation and retained-result memory is checked before input/model IO. Each result's optional compute receipt describes its whole completed window; do not sum repeated window receipts. Width 1 preserves serial execution and wire frames.")))
}

impl TextBatchCommand {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let mut command = Self::from_arg_matches(matches)?;
        command.common.input_encoding = input_encoding::InputEncodingArgs::from_matches(matches)?;
        command.common.compute = compute::Args::from_matches(matches)?;
        Ok(command)
    }

    pub(super) fn validate(&self) -> Result<Limits, CandidateError> {
        let limits = self.common.validate()?;
        let _ = self.common.policy.prefill()?;
        if let Some(rows) = self.cohort_rows {
            if rows == 0 || rows > crate::native_engine::portable_int8::batch::MAX_BATCH_ROWS {
                return Err(CandidateError::Arguments);
            }
        }
        self.refill_strategy(self.cohort_rows.unwrap_or(1))?;
        if self.max_records == 0 || self.max_records > 1_000_000
            || self.max_total_input_bytes == 0 || self.max_total_input_bytes > 16 * 1024 * MIB
            || self.max_total_output_bytes < FOOTER_BYTES as u64
            || self.max_total_output_bytes > 16 * 1024 * MIB
            || self.max_total_forward_positions == 0 || self.max_total_projected_logits == 0
            || self.max_total_attention_pairs == 0 || self.max_total_dot_products == 0
            || self.max_total_multiply_accumulates == 0 || self.max_total_execution_checkpoints == 0
            || self.common.max_checkpoints > self.max_total_execution_checkpoints {
            return Err(CandidateError::Arguments);
        }
        // Shared tokenizer and whole-corpus ID set remain single charges;
        // all simultaneously retained document plans and staging scale by M.
        // Conservative declared payload model, not allocator/RSS certification.
        let rows = self.cohort_rows.unwrap_or(1) as u64;
        let inputs = (self.common.max_input_bytes as u64).checked_mul(32)
            .and_then(|bytes| bytes.checked_mul(rows)).ok_or(CandidateError::Arguments)?;
        let staging = (limits.result_bytes as u64).checked_add(8192)
            .and_then(|bytes| bytes.checked_mul(2)).and_then(|bytes| bytes.checked_mul(rows))
            .ok_or(CandidateError::Arguments)?;
        let tokenizer_workspace = self.common.input_encoding.workspace_bytes(
            self.common.max_input_bytes, limits.max_prompt_tokens)?;
        let floor = self.max_records.checked_mul(1024)
            .and_then(|n| n.checked_add(128 * MIB))
            .and_then(|n| n.checked_add(inputs))
            .and_then(|n| n.checked_add(staging))
            // Planning is sequential even for a cohort. Its temporary BPE
            // workspace is reused; retained plans are already charged above.
            .and_then(|n| n.checked_add(tokenizer_workspace))
            .and_then(|n| n.checked_add(65_536)).ok_or(CandidateError::Arguments)?;
        if floor > limits.preparation_bytes { return Err(CandidateError::Arguments); }
        self.admit_cohort_team(limits)
    }
    fn work_ceiling(&self) -> Int8Work {
        Int8Work { forward_positions: self.max_total_forward_positions,
            projected_logits: self.max_total_projected_logits,
            attention_pairs: self.max_total_attention_pairs,
            projections: ProjectionWork { dot_products: self.max_total_dot_products,
                multiply_accumulates: self.max_total_multiply_accumulates } }
    }
    pub(super) fn execute(self, input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
        let limits = self.validate()?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::text_batch::execute(self, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, limits, input, output); Err(CandidateError::Unavailable) }
    }
}

pub(super) enum Content { Generate(String), Chat(Vec<ChatMessage>) }
pub(super) struct Record { pub id: String, pub sample_index: u64, pub content: Content }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateLine { id: String, #[serde(default)] sample_index: u64, prompt: String }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatLine { id: String, #[serde(default)] sample_index: u64, messages: Vec<ChatMessage> }

pub(super) fn parse_record(task: TextTask, line: &str, cap: usize) -> Result<Record, CandidateError> {
    if line.len() > cap { return Err(CandidateError::Input); }
    let value = canonjson::parse_str_with_limits(line, canonjson::ParseLimits {
        max_depth: 6, max_string_bytes: cap,
    }).map_err(|_| CandidateError::Input)?;
    let record = match task {
        TextTask::Generate => {
            let row: GenerateLine = serde_json::from_value(value).map_err(|_| CandidateError::Input)?;
            Record { id: row.id, sample_index: row.sample_index, content: Content::Generate(row.prompt) }
        }
        TextTask::Chat => {
            let row: ChatLine = serde_json::from_value(value).map_err(|_| CandidateError::Input)?;
            if row.messages.is_empty() || row.messages.len() > 128
                || row.messages.last().is_none_or(|m| m.role != ChatRole::User) {
                return Err(CandidateError::Input);
            }
            let mut expected = ChatRole::User;
            for (index, message) in row.messages.iter().enumerate() {
                if index == 0 && message.role == ChatRole::System { continue; }
                if message.role != expected { return Err(CandidateError::Input); }
                expected = if expected == ChatRole::User { ChatRole::Assistant } else { ChatRole::User };
            }
            Record { id: row.id, sample_index: row.sample_index, content: Content::Chat(row.messages) }
        }
    };
    if record.id.trim().is_empty() || record.id.len() > 256 || record.id.chars().any(char::is_control) {
        return Err(CandidateError::Input);
    }
    Ok(record)
}

/// Does not drain an oversized record. Caps include CR/LF framing; a final
/// nonempty record without LF is accepted, while a blank record is not skipped.
pub(super) fn read_line(input: &mut impl BufRead, cap: usize, total: &mut u64, total_cap: u64)
    -> Result<Option<String>, CandidateError> {
    let mut bytes = Vec::new();
    loop {
        let available = input.fill_buf().map_err(|_| CandidateError::Input)?;
        if available.is_empty() { break; }
        let end = available.iter().position(|&b| b == b'\n').map(|i| i + 1);
        let take = end.unwrap_or(available.len());
        let length = bytes.len().checked_add(take).filter(|&n| n <= cap).ok_or(CandidateError::Input)?;
        let next = total.checked_add(take as u64).filter(|&n| n <= total_cap).ok_or(CandidateError::Input)?;
        bytes.try_reserve_exact(length - bytes.len()).map_err(|_| CandidateError::Memory)?;
        bytes.extend_from_slice(&available[..take]);
        input.consume(take);
        *total = next;
        if end.is_some() { break; }
    }
    if bytes.is_empty() { return Ok(None); }
    String::from_utf8(bytes).map(Some).map_err(|_| CandidateError::Input)
}

#[derive(Default)]
pub(super) struct Ledger {
    ids: BTreeSet<String>, pub records: u64, pub work: Int8Work,
    pub execution_checkpoints: u64,
}
impl Ledger {
    /// Reserve the whole compiled request, not its eventual early-stop cost.
    /// Only the first record in a native invocation charges its full poll quota;
    /// fixed cohorts and refilling windows share that single allowance. Check
    /// every axis before changing IDs, counts, work or checkpoints. No refunds.
    pub(super) fn admit(&mut self, id: &str, work: Int8Work, starts_execution: bool,
        command: &TextBatchCommand) -> Result<(), CandidateError> {
        if self.records >= command.max_records || self.ids.contains(id) { return Err(CandidateError::Batch); }
        let reserved = self.work.checked_add(work).map_err(|_| CandidateError::Batch)?;
        let ceiling = command.work_ceiling();
        if reserved.forward_positions > ceiling.forward_positions
            || reserved.projected_logits > ceiling.projected_logits
            || reserved.attention_pairs > ceiling.attention_pairs
            || !reserved.projections.fits(ceiling.projections) {
            return Err(CandidateError::Batch);
        }
        let quota = if starts_execution { command.common.max_checkpoints } else { 0 };
        let checkpoints = self.execution_checkpoints.checked_add(quota)
            .filter(|&n| n <= command.max_total_execution_checkpoints).ok_or(CandidateError::Batch)?;
        let records = self.records.checked_add(1).ok_or(CandidateError::Batch)?;
        self.ids.insert(id.to_owned());
        self.records = records;
        self.work = reserved;
        self.execution_checkpoints = checkpoints;
        Ok(())
    }
}

/// Counts actual transport bytes. A partial write or failed flush is fatal;
/// nothing retries a record, and no completion frame follows an error.
pub(super) struct Output<'a, W: Write> { inner: &'a mut W, cap: u64, pub written: u64 }
impl<'a, W: Write> Output<'a, W> {
    pub(super) fn new(inner: &'a mut W, cap: u64) -> Self { Self { inner, cap, written: 0 } }
    pub(super) fn admit_frame(&self, frame_cap: usize) -> Result<(), CandidateError> {
        let needed = (frame_cap as u64).checked_add(FOOTER_BYTES as u64).ok_or(CandidateError::Output)?;
        if needed > self.cap - self.written { return Err(CandidateError::Output); }
        Ok(())
    }
}
impl<W: Write> Write for Output<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() as u64 > self.cap - self.written { return Err(io::Error::other("text batch output budget")); }
        let count = self.inner.write(bytes)?;
        if count > bytes.len() { return Err(io::Error::other("invalid writer count")); }
        self.written += count as u64;
        Ok(count)
    }
    fn flush(&mut self) -> io::Result<()> { self.inner.flush() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, BufReader};

    fn command(extra: &[&str]) -> TextBatchCommand {
        let mut argv = vec!["text-batch", "--model", "local.fnlpq", "--memory-mib", "8192"];
        argv.extend_from_slice(extra);
        TextBatchCommand::from_matches(&definition().try_get_matches_from(argv).unwrap()).unwrap()
    }
    #[test]
    fn cli_has_shared_generation_controls_and_bounded_corpus_defaults() {
        let command = command(&["--task", "chat", "--stop", "END", "--min-new-tokens", "3"]);
        assert!(command.validate().is_ok());
        assert!(matches!(command.task, TextTask::Chat));
        assert_eq!(command.common.options(166_101).unwrap().min_new_tokens, 3);
        let matches = super::super::definition().try_get_matches_from(["candidate", "text-batch",
            "--model", "local.fnlpq", "--memory-mib", "8192"]).unwrap();
        assert!(matches!(CandidateCommand::from_matches(&matches).unwrap(), CandidateCommand::TextBatch(_)));
    }
    #[test]
    fn root_parser_retains_one_encoding_policy_for_every_batch_schedule() {
        use crate::tokenizer::untrusted::UntrustedEncoding;
        for task in ["generate", "chat"] {
            for schedule in [vec![], vec!["--cohort-rows", "4"],
                vec!["--cohort-rows", "4", "--active-rows", "2", "--prefill-rows", "4"]] {
                let mut argv = vec!["candidate", "text-batch", "--task", task,
                    "--model", "local.fnlpq", "--memory-mib", "8192",
                    "--input-encoding", "safe-bpe-v1", "--max-tokenizer-pair-checks", "1024",
                    "--max-tokenizer-pair-bytes", "8192"];
                argv.extend(schedule);
                let matches = super::super::definition().try_get_matches_from(argv).unwrap();
                let CandidateCommand::TextBatch(command) = CandidateCommand::from_matches(&matches).unwrap()
                    else { panic!("text-batch route") };
                let limits = command.validate().unwrap();
                let UntrustedEncoding::SafeBpeV1(policy) = command.common.input_encoding_policy(limits).unwrap()
                    else { panic!("batch discarded input policy") };
                assert_eq!(policy.max_pair_checks, 1024); assert_eq!(policy.max_pair_bytes, 8192);
                assert_eq!(policy.max_output_tokens, limits.max_prompt_tokens);
                assert_eq!(policy.max_input_bytes, command.common.max_input_bytes);
            }
        }
        for flag in ["--max-tokenizer-pair-checks", "--max-tokenizer-pair-bytes"] {
            let matches = definition().try_get_matches_from(["text-batch", "--model", "local.fnlpq",
                "--memory-mib", "8192", flag, "1"]);
            assert!(matches.is_err() || TextBatchCommand::from_matches(&matches.unwrap()).is_err());
        }
    }
    #[test]
    fn compact_batch_prices_encoder_workspace_and_the_entire_retained_window_before_io() {
        struct NoIo;
        impl Read for NoIo {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("input before admission") }
        }
        impl Write for NoIo {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("output before admission") }
            fn flush(&mut self) -> io::Result<()> { panic!("flush before admission") }
        }
        command(&["--max-input-bytes", "1048576"]).validate().unwrap();
        assert!(command(&["--max-input-bytes", "1048576", "--input-encoding", "safe-bpe-v1"])
            .execute(&mut NoIo, &mut NoIo).is_err());
        command(&["--max-input-bytes", "1048576", "--input-encoding", "safe-bpe-v1",
            "--preparation-mib", "512"]).validate().unwrap();
        // One live slot still retains every queued plan and output. It cannot
        // use the smaller serial admission quote to hide a full input window.
        assert!(command(&["--max-input-bytes", "1048576", "--input-encoding", "safe-bpe-v1",
            "--preparation-mib", "512", "--cohort-rows", "8", "--active-rows", "1"])
            .execute(&mut NoIo, &mut NoIo).is_err());
        command(&["--max-input-bytes", "1048576", "--input-encoding", "safe-bpe-v1",
            "--preparation-mib", "768", "--cohort-rows", "8", "--active-rows", "1"])
            .validate().unwrap();
    }
    #[test]
    fn source_bytes_and_semantic_sample_addresses_are_preserved() {
        let row = parse_record(TextTask::Generate, r#"{"id":"doc-1","sample_index":7,"prompt":" é\n上海 "}"#, 4096).unwrap();
        assert_eq!(row.id, "doc-1"); assert_eq!(row.sample_index, 7);
        let Content::Generate(text) = row.content else { panic!("wrong task") };
        assert_eq!(text, " é\n上海 ");
    }
    #[test]
    fn chat_requires_a_complete_alternating_transcript() {
        assert!(parse_record(TextTask::Chat, r#"{"id":"c","messages":[{"role":"system","content":"s"},{"role":"user","content":"u"},{"role":"assistant","content":"a"},{"role":"user","content":"v"}]}"#, 4096).is_ok());
        for messages in ["[]", r#"[{"role":"assistant","content":"a"}]"#,
            r#"[{"role":"user","content":"u"},{"role":"user","content":"v"}]"#] {
            assert!(parse_record(TextTask::Chat, &format!(r#"{{"id":"c","messages":{messages}}}"#), 4096).is_err());
        }
    }
    #[test]
    fn ambiguous_records_and_policy_overrides_are_refused() {
        for row in [r#"{"id":"a","id":"b","prompt":"x"}"#, r#"{"id":" ","prompt":"x"}"#,
            r#"{"id":"a\n","prompt":"x"}"#, r#"{"id":"a","prompt":"x","seed":"1"}"#,
            r#"{"id":"a","prompt":"x","sample_index":-1}"#, r#"{"id":"a","messages":[]}"#,
            r#"{"id":"a","prompt":"x","input_encoding":"safe-bpe-v1"}"#,
            r#"{"id":"a","prompt":"x","max_tokenizer_pair_checks":1}"#] {
            assert!(parse_record(TextTask::Generate, row, 4096).is_err());
        }
    }
    #[test]
    fn record_and_total_byte_limits_include_line_endings() {
        let mut reader = BufReader::with_capacity(2, Cursor::new(b"a\r\nb\n")); let mut total = 0;
        assert_eq!(read_line(&mut reader, 3, &mut total, 4).unwrap().as_deref(), Some("a\r\n"));
        assert_eq!(total, 3);
        assert!(read_line(&mut reader, 3, &mut total, 4).is_err());
        let mut total = 0; let mut reader = Cursor::new(b"abcd\nmore\n");
        assert!(read_line(&mut reader, 4, &mut total, 100).is_err());
        assert_eq!(reader.position(), 0);
    }
    #[test]
    fn final_record_without_newline_and_empty_corpus_are_distinct_from_blank_rows() {
        let mut reader = Cursor::new("é"); let mut total = 0;
        assert_eq!(read_line(&mut reader, 2, &mut total, 2).unwrap().as_deref(), Some("é"));
        assert!(read_line(&mut reader, 2, &mut total, 2).unwrap().is_none());
        assert!(parse_record(TextTask::Generate, "\n", 10).is_err());
        let mut reader = Cursor::new([0xff]); let mut total = 0;
        assert!(read_line(&mut reader, 2, &mut total, 2).is_err());
    }
    #[test]
    fn duplicate_ids_and_whole_corpus_work_limits_do_not_reset_per_record() {
        let command = command(&["--max-total-forward-positions", "10", "--max-total-projected-logits", "20"]);
        let mut ledger = Ledger::default();
        assert!(ledger.admit("a", Int8Work { forward_positions: 6, projected_logits: 10,
            ..Int8Work::default() }, true, &command).is_ok());
        assert!(ledger.admit("a", Int8Work::default(), true, &command).is_err());
        assert!(ledger.admit("b", Int8Work { forward_positions: 5, projected_logits: 1,
            ..Int8Work::default() }, true, &command).is_err());
        assert_eq!(ledger.records, 1); assert_eq!(ledger.work.forward_positions, 6);
        assert_eq!(ledger.execution_checkpoints, command.common.max_checkpoints);
        assert!(ledger.admit("b", Int8Work { forward_positions: 4, projected_logits: 10,
            ..Int8Work::default() }, true, &command).is_ok());
        assert_eq!(ledger.records, 2);
    }
    #[test]
    fn record_limit_and_id_memory_are_admitted_before_io() {
        let command = command(&["--max-records", "1"]); let mut ledger = Ledger::default();
        ledger.admit("a", Int8Work::default(), true, &command).unwrap();
        assert!(ledger.admit("b", Int8Work::default(), true, &command).is_err());
        assert!(super::tests::command(&["--max-records", "1000000"]).validate().is_err());
        assert!(super::tests::command(&["--max-total-output-bytes", "1"]).validate().is_err());
    }
    #[test]
    fn zero_work_axes_and_unpayable_execution_quota_refuse_before_io() {
        struct NoIo;
        impl Read for NoIo {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("input before work admission") }
        }
        impl Write for NoIo {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("output before work admission") }
            fn flush(&mut self) -> io::Result<()> { panic!("flush before work admission") }
        }
        for flag in ["--max-total-forward-positions", "--max-total-projected-logits",
            "--max-total-attention-pairs", "--max-total-dot-products",
            "--max-total-multiply-accumulates", "--max-total-execution-checkpoints"] {
            assert_eq!(command(&[flag, "0"]).execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
        }
        assert_eq!(command(&["--max-checkpoints", "9", "--max-total-execution-checkpoints", "8"])
            .execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
        command(&["--max-checkpoints", "9", "--max-total-execution-checkpoints", "9"]).validate().unwrap();
    }
    fn axis_work(axis: usize, value: u64) -> Int8Work {
        let mut work = Int8Work::default();
        match axis {
            0 => work.forward_positions = value,
            1 => work.projected_logits = value,
            2 => work.attention_pairs = value,
            3 => work.projections.dot_products = value,
            4 => work.projections.multiply_accumulates = value,
            _ => panic!("native work axis"),
        }
        work
    }
    fn cap_axis(command: &mut TextBatchCommand, axis: usize, value: u64) {
        match axis {
            0 => command.max_total_forward_positions = value,
            1 => command.max_total_projected_logits = value,
            2 => command.max_total_attention_pairs = value,
            3 => command.max_total_dot_products = value,
            4 => command.max_total_multiply_accumulates = value,
            _ => panic!("native work axis"),
        }
    }
    #[test]
    fn every_native_axis_checks_the_complete_sum_before_any_ledger_mutation() {
        let work = Int8Work { forward_positions: 2, projected_logits: 3, attention_pairs: 5,
            projections: ProjectionWork { dot_products: 7, multiply_accumulates: 11 } };
        for (axis, one) in [2, 3, 5, 7, 11].into_iter().enumerate() {
            let mut command = command(&["--max-checkpoints", "7", "--max-total-execution-checkpoints", "21"]);
            cap_axis(&mut command, axis, 2 * one - 1);
            let mut ledger = Ledger::default();
            ledger.admit("first", work, true, &command).unwrap();
            assert_eq!(ledger.admit("second", work, true, &command), Err(CandidateError::Batch));
            assert_eq!(ledger.work, work); assert_eq!(ledger.records, 1);
            assert_eq!(ledger.execution_checkpoints, 7); assert_eq!(ledger.ids.len(), 1);
            assert!(!ledger.ids.contains("second"));
            // A rejected mixed-axis reservation neither consumes the ID nor
            // charges its already-valid native axes or checkpoint allowance.
            cap_axis(&mut command, axis, 2 * one);
            ledger.admit("second", work, true, &command).unwrap();
            assert_eq!(ledger.work, work.checked_add(work).unwrap());
            assert_eq!(ledger.records, 2); assert_eq!(ledger.execution_checkpoints, 14);
        }
    }
    #[test]
    fn overflowing_native_sums_cannot_wrap_or_charge_other_axes() {
        for axis in 0..5 {
            let mut command = command(&["--max-checkpoints", "2"]);
            cap_axis(&mut command, axis, u64::MAX);
            let mut ledger = Ledger::default();
            let work = axis_work(axis, u64::MAX);
            ledger.admit("first", work, true, &command).unwrap();
            assert_eq!(ledger.admit("overflow", axis_work(axis, 1), true, &command), Err(CandidateError::Batch));
            assert_eq!(ledger.work, work); assert_eq!(ledger.records, 1);
            assert_eq!(ledger.execution_checkpoints, 2); assert!(!ledger.ids.contains("overflow"));
        }
    }
    #[test]
    fn whole_execution_quotas_are_nonrefundable_and_refills_do_not_renew_them() {
        let command = command(&["--max-checkpoints", "4", "--max-total-execution-checkpoints", "8"]);
        let mut ledger = Ledger::default();
        let work = Int8Work { forward_positions: 1, projected_logits: 1, attention_pairs: 1,
            projections: ProjectionWork { dot_products: 1, multiply_accumulates: 1 } };
        for (id, starts_execution) in [("a", true), ("b", false), ("c", false)] {
            ledger.admit(id, work, starts_execution, &command).unwrap();
        }
        assert_eq!(ledger.execution_checkpoints, 4);
        // A later window gets its own full quota, even if the preceding one
        // would have completed at EOS with fewer actual native checkpoints.
        ledger.admit("d", work, true, &command).unwrap();
        ledger.admit("e", work, false, &command).unwrap();
        assert_eq!(ledger.execution_checkpoints, 8);
        let reserved = ledger.work;
        assert_eq!(ledger.admit("f", work, true, &command), Err(CandidateError::Batch));
        assert_eq!(ledger.work, reserved); assert_eq!(ledger.records, 5);
        assert_eq!(ledger.execution_checkpoints, 8); assert!(!ledger.ids.contains("f"));
    }
    #[test]
    fn checkpoint_sum_overflow_preserves_ids_and_complete_native_reservations() {
        let mut command = command(&[]);
        command.common.max_checkpoints = u64::MAX;
        command.max_total_execution_checkpoints = u64::MAX;
        let mut ledger = Ledger::default();
        ledger.admit("a", axis_work(0, 1), true, &command).unwrap();
        let reserved = ledger.work;
        assert_eq!(ledger.admit("b", axis_work(0, 1), true, &command), Err(CandidateError::Batch));
        assert_eq!(ledger.work, reserved); assert_eq!(ledger.records, 1);
        assert_eq!(ledger.execution_checkpoints, u64::MAX); assert!(!ledger.ids.contains("b"));
    }
    #[test]
    fn output_budget_reserves_completion_and_counts_short_writes() {
        struct Short(Vec<u8>);
        impl Write for Short {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> { let n = bytes.len().min(2); self.0.extend_from_slice(&bytes[..n]); Ok(n) }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }
        let mut inner = Short(Vec::new()); let mut output = Output::new(&mut inner, FOOTER_BYTES as u64 + 4);
        assert!(output.admit_frame(4).is_ok());
        output.write_all(b"data").unwrap(); assert_eq!(output.written, 4);
        assert!(output.admit_frame(1).is_err());
        output.write_all(b"{}\n").unwrap(); assert_eq!(output.written, 7);
    }
}
#[cfg(test)] mod cohort_tests;
mod refill;
mod team;
