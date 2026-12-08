//! Finite structured populations through the existing native cohort finalizers.
//! Private input, original prepared plans and guarded publication have one owner.
use super::*;
use std::io::BufReader;
use serde::{Serializer, ser::SerializeSeq};
use crate::{
    batch::{BatchCode, BatchDocument, BatchFault,
        extract::quantized::Int8ExtractionBatchPlanner,
        source::quantized::{Int8SourceBatchPlanner, MAX_SOURCE_ARGUMENT_BYTES}},
    candidate_cli::{batch::IO_BUFFER_BYTES, structured_cohort::{
        self as wire, Defaults, Envelope, Records, StructuredCohortCommand}},
    hosted::{Int8StructuredCohortRequirements, int8_extract_cohort_requirements,
        int8_source_cohort_requirements},
    native_engine::{constrained_int8::sparse::Int8JsonSparseLimits, strict_int8::Int8Work},
    tasks::{
        extract::quantized::{Int8ExtractPlan, Int8ExtractRun,
            cohort::{Int8ExtractCohortRun, INT8_EXTRACT_COHORT_EXECUTION}},
        source_planning::quantized::{Int8SourceTaskRun,
            cohort::{Int8SourceCohortRun, INT8_SOURCE_COHORT_EXECUTION}},
    },
    tokenizer::untrusted::UntrustedEncoding,
};

enum Population {
    Extract(Vec<Int8ExtractPlan>),
    Source(Vec<PreparedInt8SourceTask>),
}
struct PreparedPopulation {
    ids: Vec<String>, tasks: Population, vocabulary: Arc<ExtractionVocabulary>,
    work: Int8Work, output_tokens: u64,
}

pub(in crate::candidate_cli) fn execute(command: StructuredCohortCommand, admitted: Limits,
    admitted_envelope: Envelope, input: &mut impl Read, output: &mut impl Write)
    -> Result<(), CandidateError> {
    let (args, limits, envelope) = command.validate()?;
    if limits != admitted || envelope != admitted_envelope { return Err(CandidateError::Arguments); }
    let encoding = command.encoding_policy(limits)?;
    let declared = command.requirements(limits)?;
    // Declared first and dropped last. Original input, fixed defaults, IDs,
    // compiler/vocabulary and serialization coexist under this reservation.
    let session = Session::new_with_cohort_rows(&args, limits, envelope.max_documents)?;
    let schema = command.schema.as_ref().map(|path|
        session.read(path, input, crate::candidate_cli::extract::SCHEMA_BYTES)).transpose()?;
    let defaults_text = command.defaults.as_ref().map(|path|
        session.read(path, input, MAX_SOURCE_ARGUMENT_BYTES)).transpose()?;
    let defaults = stage(&session, || command.parse_defaults(schema, defaults_text.as_deref(), limits))?;
    drop(defaults_text);
    let (records, input_bytes) = if args.input.as_os_str() == "-" {
        wire::read_records(&command, &mut BufReader::with_capacity(IO_BUFFER_BYTES, input),
            &|| session.remaining().map(|_| ()))?
    } else {
        let file = stage(&session, || File::open(&args.input).map_err(|_| CandidateError::Input))?;
        wire::read_records(&command, &mut BufReader::with_capacity(IO_BUFFER_BYTES, file),
            &|| session.remaining().map(|_| ()))?
    };
    stage(&session, || validate_records(&command, envelope, &records, &defaults, &mut session.control()))?;
    // The complete wire population is accepted before opening model metadata.
    // Every exact executable and the simultaneous quote precede weight loading.
    let facts = session.facts(&args)?;
    let prepared = stage(&session, || prepare(&command, limits, envelope, records,
        defaults, &facts, &encoding, &mut session.control()))?;
    let native = source_limits(&session, &command, &args, limits)?;
    let threads = (limits.compute.threads > 1).then_some(limits.compute.threads);
    let actual = prepared.requirements(native, envelope, threads)?;
    check_quote(&prepared, envelope, actual, declared)?;
    if command.peak_bytes(limits, actual)? > limits.memory_bytes { return Err(CandidateError::Memory); }
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let native = source_limits(&session, &command, &args, limits)?;
    let kernel = crate::native_engine::simd::config::process_kernel();
    let PreparedPopulation { ids, tasks, vocabulary, work, .. } = prepared;
    match tasks {
        Population::Extract(plans) => {
            let completed = stage(&session, || Ok(if let Some(width) = threads {
                compute::Completion::Team(session.engine.execute_int8_extract_cohort_with_threads(
                    &model, plans, vocabulary, native, envelope.output_bytes, kernel, width,
                    cancellation.clone()).map_err(CandidateError::from)?)
            } else {
                compute::Completion::Serial(session.engine.execute_int8_extract_cohort(
                    &model, plans, vocabulary, native, envelope.output_bytes,
                    cancellation.clone()).map_err(CandidateError::from)?)
            }))?;
            deliver(&session, &facts, &command.task, &ids, work, input_bytes,
                command.max_selected_rows, &completed, &encoding,
                envelope.output_bytes as usize, output, &cancellation)
        }
        Population::Source(plans) => {
            let completed = stage(&session, || Ok(if let Some(width) = threads {
                compute::Completion::Team(session.engine.execute_int8_source_cohort_with_threads(
                    &model, plans, vocabulary, native, envelope.output_bytes, kernel, width,
                    cancellation.clone()).map_err(CandidateError::from)?)
            } else {
                compute::Completion::Serial(session.engine.execute_int8_source_cohort(
                    &model, plans, vocabulary, native, envelope.output_bytes,
                    cancellation.clone()).map_err(CandidateError::from)?)
            }))?;
            deliver(&session, &facts, &command.task, &ids, work, input_bytes,
                command.max_selected_rows, &completed, &encoding,
                envelope.output_bytes as usize, output, &cancellation)
        }
    }
}

fn source_limits(session: &Session, command: &StructuredCohortCommand, args: &CandidateArgs,
    limits: Limits) -> Result<SourceLimits, CandidateError> {
    Ok(SourceLimits { native: session.native(args)?, preparation_reserve_bytes: limits.preparation_bytes,
        mask_limits: command.host.masks(), max_mask_node_visits: command.host.max_mask_node_visits })
}

impl PreparedPopulation {
    fn requirements(&self, native: SourceLimits, cap: Envelope, threads: Option<usize>)
        -> Result<Int8StructuredCohortRequirements, CandidateError> {
        match &self.tasks {
            Population::Extract(plans) => int8_extract_cohort_requirements(
                plans, native, cap.work, cap.output_bytes, threads),
            Population::Source(plans) => int8_source_cohort_requirements(
                plans, native, cap.work, cap.output_bytes, threads),
        }.map_err(CandidateError::from)
    }
}
fn check_quote(prepared: &PreparedPopulation, cap: Envelope, actual: Int8StructuredCohortRequirements,
    declared: Int8StructuredCohortRequirements) -> Result<(), CandidateError> {
    if actual.documents != prepared.ids.len() || actual.work != prepared.work
        || actual.output_tokens != prepared.output_tokens || actual.documents == 0
        || actual.documents > cap.max_documents || !fits(actual.work, cap.work)
        || actual.input_bytes > declared.input_bytes || actual.native.kv_bytes > declared.native.kv_bytes
        || actual.native_workspace_bytes > declared.native_workspace_bytes
        || actual.team_workspace_bytes > declared.team_workspace_bytes
        || actual.output_bytes > declared.output_bytes || actual.output_tokens > declared.output_tokens {
        return Err(CandidateError::Memory);
    }
    Ok(())
}

fn validate_records(command: &StructuredCohortCommand, cap: Envelope, records: &Records,
    defaults: &Defaults, control: &mut impl DecodeStepControl) -> Result<(), CandidateError> {
    match (records, defaults) {
        (Records::Extract(records), Defaults::Extract(defaults)) if command.task == "extract" => {
            for record in records {
                checkpoint(control)?;
                if let Some(args) = &record.task_args {
                    crate::candidate_cli::batch::validate_extract_record(args, cap.task, &command.host)?;
                } else if defaults.is_none() { return Err(CandidateError::Planning); }
            }
        }
        (Records::Source(records), Defaults::Source(defaults)) if command.task != "extract" => {
            let kind = command.kind()?;
            for record in records {
                checkpoint(control)?;
                if let Some(args) = &record.task_args {
                    crate::candidate_cli::batch::validate_source_record(kind, &command.host, args, cap.task)?;
                } else if defaults.is_none() { return Err(CandidateError::Planning); }
            }
        }
        _ => return Err(CandidateError::Arguments),
    }
    checkpoint(control)
}

#[allow(clippy::too_many_arguments)]
fn prepare(command: &StructuredCohortCommand, limits: Limits, cap: Envelope,
    records: Records, defaults: Defaults, facts: &ArtifactIdentity,
    encoding: &UntrustedEncoding, control: &mut impl DecodeStepControl)
    -> Result<PreparedPopulation, CandidateError> {
    let sparse = command.selected_rows()?;
    if cap.task != command.host.task_budget(limits) { return Err(CandidateError::Arguments); }
    let (ids, tasks, vocabulary, work, output_tokens) = match (records, defaults) {
        (Records::Extract(records), Defaults::Extract(defaults)) if command.task == "extract" => {
            let compiler: Int8ExtractionBatchPlanner = super::super::extraction::planner(
                facts, &command.host, limits, defaults)?.with_document_encoding(encoding.clone())
                .map_err(batch_fault)?;
            let vocabulary = super::super::extraction::vocabulary()?;
            let (ids, plans, work, output_tokens) = compile_records(records, cap, sparse, control,
                |document, control| compiler.prepare_with_control(document, control)
                    .map_err(|error| batch_fault(error.fault))?
                    .with_selected_rows(sparse).map(|prepared| prepared.into_extraction_plan())
                    .map_err(|error| CandidateError::from(HostedError::Extraction(error))))?;
            (ids, Population::Extract(plans), vocabulary, work, output_tokens)
        }
        (Records::Source(records), Defaults::Source(defaults)) if command.task != "extract" => {
            let (planner, vocabulary) = super::planner()?;
            let planner = planner.with_document_encoding(encoding.clone()).map_err(|_| CandidateError::Planning)?;
            let identity = super::source_identity(facts, &planner, command.task()?)?;
            let compiler = Int8SourceBatchPlanner::new(&planner, identity, cap.task,
                command.host.planning(), defaults).map_err(batch_fault)?;
            let (ids, plans, work, output_tokens) = compile_records(records, cap, sparse, control,
                |document, control| compiler.prepare_with_control(document, control)
                    .map_err(|error| batch_fault(error.fault))?
                    .with_selected_rows(sparse).map_err(|error| CandidateError::from(HostedError::Source(error))))?;
            (ids, Population::Source(plans), Arc::new(vocabulary), work, output_tokens)
        }
        _ => return Err(CandidateError::Arguments),
    };
    Ok(PreparedPopulation { ids, tasks, vocabulary, work, output_tokens })
}

trait CohortPlan {
    fn work(&self) -> Int8Work;
    fn output_tokens(&self) -> u64;
    fn selected_rows(&self) -> Option<Int8JsonSparseLimits>;
}
impl CohortPlan for Int8ExtractPlan {
    fn work(&self) -> Int8Work { self.planned_work() }
    fn output_tokens(&self) -> u64 { self.options().max_new_tokens as u64 }
    fn selected_rows(&self) -> Option<Int8JsonSparseLimits> { self.selected_rows() }
}
impl CohortPlan for PreparedInt8SourceTask {
    fn work(&self) -> Int8Work { self.planned_work() }
    fn output_tokens(&self) -> u64 { u64::from(self.task_budget().max_output_tokens) }
    fn selected_rows(&self) -> Option<Int8JsonSparseLimits> { self.selected_rows() }
}
fn compile_records<A, P: CohortPlan, C: DecodeStepControl>(records: Vec<BatchDocument<A>>,
    cap: Envelope, sparse: Int8JsonSparseLimits, control: &mut C,
    mut compile: impl FnMut(BatchDocument<A>, &mut C) -> Result<P, CandidateError>)
    -> Result<(Vec<String>, Vec<P>, Int8Work, u64), CandidateError> {
    if records.is_empty() || records.len() > cap.max_documents { return Err(CandidateError::Input); }
    let mut ids = Vec::new(); let mut plans = Vec::new();
    ids.try_reserve_exact(records.len()).map_err(|_| CandidateError::Memory)?;
    plans.try_reserve_exact(records.len()).map_err(|_| CandidateError::Memory)?;
    let mut work = Int8Work::default(); let mut output_tokens = 0_u64;
    for record in records {
        checkpoint(control)?;
        let mut id = String::new();
        id.try_reserve_exact(record.id.len()).map_err(|_| CandidateError::Memory)?;
        id.push_str(&record.id);
        let prepared = compile(record, control);
        let terminal = checkpoint(control);
        if let Err(error) = &prepared {
            if error.cancellation().is_some() { return Err(*error); }
        }
        terminal?;
        let prepared = prepared?;
        if prepared.selected_rows() != Some(sparse) { return Err(CandidateError::Identity); }
        let next = work.checked_add(prepared.work())
            .map_err(|_| CandidateError::classified(ErrorCode::BudgetOrTimeout))?;
        if !fits(next, cap.work) {
            return Err(CandidateError::classified(ErrorCode::BudgetOrTimeout));
        }
        output_tokens = output_tokens.checked_add(prepared.output_tokens())
            .ok_or_else(|| CandidateError::classified(ErrorCode::AdmissionOrResourceLimit))?;
        ids.push(id); plans.push(prepared); work = next;
    }
    Ok((ids, plans, work, output_tokens))
}
fn fits(work: Int8Work, cap: Int8Work) -> bool {
    work.forward_positions <= cap.forward_positions && work.projected_logits <= cap.projected_logits
        && work.attention_pairs <= cap.attention_pairs && work.projections.fits(cap.projections)
}
fn checkpoint(control: &mut impl DecodeStepControl) -> Result<(), CandidateError> {
    control.prefill_checkpoint(0).map_or(Ok(()), |cause| Err(CandidateError::cancelled(cause)))
}
fn stage<T>(session: &Session, action: impl FnOnce() -> Result<T, CandidateError>) -> Result<T, CandidateError> {
    checked_session_stage(action, || session.remaining().map(|_| ()))
}
fn batch_fault(fault: BatchFault) -> CandidateError {
    if let Some(cause) = fault.cancellation { return CandidateError::cancelled(cause); }
    match fault.code {
        BatchCode::InvalidLimits => CandidateError::Arguments,
        BatchCode::InvalidUtf8 | BatchCode::InvalidJson | BatchCode::InvalidEnvelope
            | BatchCode::LineLimit | BatchCode::DocumentLimit | BatchCode::InvalidId
            | BatchCode::DuplicateId | BatchCode::EpochIdLimit | BatchCode::InputLimit
            | BatchCode::RequestLimit | BatchCode::InputIo => CandidateError::Input,
        BatchCode::WorkLimit | BatchCode::OutputLineLimit | BatchCode::OutputLimit =>
            CandidateError::classified(ErrorCode::BudgetOrTimeout),
        BatchCode::Planning => CandidateError::Planning,
        BatchCode::Admission | BatchCode::Allocation => CandidateError::Memory,
        BatchCode::OutputIo => CandidateError::Output,
        BatchCode::Cancelled => CandidateError::classified(ErrorCode::Cancelled),
        _ => CandidateError::Execution,
    }
}

trait CompletedCohort {
    type Row: Serialize;
    fn schema_version(&self) -> u32;
    fn execution(&self) -> &str;
    fn expected_execution() -> &'static str;
    fn rows(&self) -> &[Self::Row];
    fn row_work(row: &Self::Row) -> Int8Work;
    fn group_steps(&self) -> u64;
    fn planned_work(&self) -> Int8Work;
    fn model_work(&self) -> Int8Work;
}
impl CompletedCohort for Int8ExtractCohortRun {
    type Row = Int8ExtractRun;
    fn schema_version(&self) -> u32 { self.schema_version }
    fn execution(&self) -> &str { &self.execution }
    fn expected_execution() -> &'static str { INT8_EXTRACT_COHORT_EXECUTION }
    fn rows(&self) -> &[Self::Row] { &self.sequences }
    fn row_work(row: &Self::Row) -> Int8Work { row.model_work }
    fn group_steps(&self) -> u64 { self.group_steps }
    fn planned_work(&self) -> Int8Work { self.planned_work }
    fn model_work(&self) -> Int8Work { self.model_work }
}
impl CompletedCohort for Int8SourceCohortRun {
    type Row = Int8SourceTaskRun;
    fn schema_version(&self) -> u32 { self.schema_version }
    fn execution(&self) -> &str { &self.execution }
    fn expected_execution() -> &'static str { INT8_SOURCE_COHORT_EXECUTION }
    fn rows(&self) -> &[Self::Row] { &self.sequences }
    fn row_work(row: &Self::Row) -> Int8Work { row.model_work }
    fn group_steps(&self) -> u64 { self.group_steps }
    fn planned_work(&self) -> Int8Work { self.planned_work }
    fn model_work(&self) -> Int8Work { self.model_work }
}
fn check_completed<T: CompletedCohort>(run: &T, count: usize, planned: Int8Work)
    -> Result<(), CandidateError> {
    if count == 0 || run.rows().len() != count || run.schema_version() != 1
        || run.execution() != T::expected_execution() || run.planned_work() != planned
        || !fits(run.model_work(), planned) { return Err(CandidateError::Execution); }
    let mut observed = Int8Work::default(); let mut longest = 0;
    for row in run.rows() {
        let work = T::row_work(row);
        observed = observed.checked_add(work).map_err(|_| CandidateError::Execution)?;
        longest = longest.max(work.forward_positions);
    }
    if observed != run.model_work() || longest != run.group_steps() {
        return Err(CandidateError::Execution);
    }
    Ok(())
}

#[derive(Serialize)]
struct CohortOutput<'a, T: Serialize> {
    schema_version: u32, execution: &'a str, group_steps: u64,
    planned_work: Int8Work, model_work: Int8Work, documents: DocumentResults<'a, T>,
}
struct DocumentResults<'a, T> { ids: &'a [String], results: &'a [T] }
impl<T: Serialize> Serialize for DocumentResults<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.ids.len() != self.results.len() {
            return Err(serde::ser::Error::custom("incomplete structured cohort"));
        }
        #[derive(Serialize)] struct Item<'a, T: Serialize> { id: &'a str, result: &'a T }
        let mut sequence = serializer.serialize_seq(Some(self.ids.len()))?;
        for (id, result) in self.ids.iter().zip(self.results) { sequence.serialize_element(&Item { id, result })?; }
        sequence.end()
    }
}
#[derive(Serialize)]
struct Metadata<'a, T: Serialize> {
    #[serde(flatten)] response: &'a T,
    protocol: &'static str, task: &'a str, status: &'static str,
    document_count: usize, input_bytes: u64, max_selected_rows: usize,
    #[serde(skip_serializing_if = "Option::is_none")] input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")] compute: Option<&'a crate::hosted::Int8ComputeReceipt>,
}
#[allow(clippy::too_many_arguments)]
fn deliver<T: CompletedCohort>(session: &Session, facts: &ArtifactIdentity, task: &str, ids: &[String],
    planned: Int8Work, input_bytes: u64, max_selected_rows: usize, completed: &compute::Completion<T>,
    encoding: &UntrustedEncoding, cap: usize, output: &mut impl Write, cancellation: &CancellationToken)
    -> Result<(), CandidateError> {
    let result = completed.result();
    check_completed(result, ids.len(), planned)?;
    let result = CohortOutput { schema_version: result.schema_version(), execution: result.execution(),
        group_steps: result.group_steps(), planned_work: result.planned_work(), model_work: result.model_work(),
        documents: DocumentResults { ids, results: result.rows() } };
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: &result };
    let report = Metadata { response: &response, protocol: wire::PROTOCOL, task, status: "complete",
        document_count: ids.len(), input_bytes, max_selected_rows,
        input_encoding: input_encoding::reported_policy(encoding), compute: completed.compute() };
    // Both owners remain alive through complete staging, checked write and
    // checked flush. A transport error cannot authorize retry or another result.
    publish_checked(&report, cap, output, &|| {
        if let Some(cause) = cancellation.cause() { return Err(CandidateError::cancelled(cause)); }
        session.remaining().map(|_| ())
    })
}

#[cfg(test)] mod tests;
