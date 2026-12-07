//! Finite document scoring through the existing sealed native cohort adapters.
use super::*;
use std::io::BufReader;
use serde::{Serializer, ser::SerializeSeq};
use crate::{
    batch::BatchDocument,
    candidate_cli::{batch::IO_BUFFER_BYTES, scored_cohort::{self as wire, Envelope, Records, ScoreCohortCommand}},
    hosted::{HostedError, NativeLimits, Int8ScoredDocumentCohortRequirements,
        int8_classify_document_cohort_requirements, int8_sentiment_document_cohort_requirements,
        int8_judge_document_cohort_requirements},
    native_engine::{decode::DecodeCancellationKind, strict_int8::{Int8Work, scoring::cohort::Int8ScoredCohort}},
    tasks::{classify::ClassificationRequest, sentiment::SentimentRequest,
        judge::quantized::{PreparedInt8Judge, Int8JudgeError}},
};
use super::batch::Corpus;

enum Population {
    Classify(Vec<PreparedInt8Classification>),
    Sentiment(Vec<PreparedInt8Sentiment>),
    Judge(Vec<PreparedInt8Judge>),
}
struct PreparedPopulation { ids: Vec<String>, tasks: Population, heads: usize, work: Int8Work }

pub(in crate::candidate_cli) fn execute(command: ScoreCohortCommand, admitted: Limits,
    admitted_envelope: Envelope, input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let (args, limits, envelope) = command.validate()?;
    if limits != admitted || envelope != admitted_envelope { return Err(CandidateError::Arguments); }
    let encoding = command.encoding_policy()?;
    let declared = command.requirements(limits)?;
    // Declared first, dropped last. Parsed records, defaults, compiler owners,
    // IDs and serialization all remain under this preparation reservation.
    let session = Session::new_with_cohort_rows(&args, limits, envelope.max_heads)?;
    let text = command.defaults.as_ref().map(|path| session.read(path, input, wire::DEFAULTS_BYTES)).transpose()?;
    let defaults = stage(&session, || command.parse_defaults(text.as_deref(), limits))?;
    drop(text);
    let (records, input_bytes) = if args.input.as_os_str() == "-" {
        wire::read_records(&command, &mut BufReader::with_capacity(IO_BUFFER_BYTES, input),
            &|| session.remaining().map(|_| ()))?
    } else {
        let file = stage(&session, || File::open(&args.input).map_err(|_| CandidateError::Input))?;
        wire::read_records(&command, &mut BufReader::with_capacity(IO_BUFFER_BYTES, file),
            &|| session.remaining().map(|_| ()))?
    };
    // The whole wire population is valid before even model metadata is opened.
    let facts = session.facts(&args)?;
    let corpus = stage(&session, || super::batch::configure_scored_with_encoding(
        command.kind()?, &command.host, &facts, limits, defaults, &encoding))?;
    let prepared = stage(&session, || prepare(records, corpus, envelope, &mut session.control()))?;
    let native = session.native(&args)?;
    let threads = (limits.compute.threads > 1).then_some(limits.compute.threads);
    let actual = prepared.requirements(native, limits.preparation_bytes, envelope, threads)?;
    check_quote(&prepared, envelope, actual, declared)?;
    if command.peak_bytes(limits, actual)? > limits.memory_bytes { return Err(CandidateError::Memory); }
    let cancellation = CancellationToken::default();
    let model = session.load(&args, limits, &facts, cancellation.clone())?;
    let native = session.native(&args)?;
    let kernel = crate::native_engine::simd::config::process_kernel();
    let PreparedPopulation { ids, tasks, heads, work } = prepared;
    match tasks {
        Population::Classify(documents) => {
            let completed = stage(&session, || Ok(if let Some(width) = threads {
                compute::Completion::Team(session.engine.execute_int8_classify_document_cohort_with_threads(
                    &model, documents, native, limits.preparation_bytes, envelope.work, envelope.output_bytes,
                    kernel, width, cancellation.clone()).map_err(host_error)?)
            } else {
                compute::Completion::Serial(session.engine.execute_int8_classify_document_cohort(
                    &model, documents, native, limits.preparation_bytes, envelope.work, envelope.output_bytes,
                    cancellation.clone()).map_err(host_error)?)
            }))?;
            deliver(&session, &facts, &command.task, &ids, heads, work, input_bytes, &completed,
                &encoding, envelope.output_bytes as usize, output, &cancellation)
        }
        Population::Sentiment(documents) => {
            let completed = stage(&session, || Ok(if let Some(width) = threads {
                compute::Completion::Team(session.engine.execute_int8_sentiment_document_cohort_with_threads(
                    &model, documents, native, limits.preparation_bytes, envelope.work, envelope.output_bytes,
                    kernel, width, cancellation.clone()).map_err(host_error)?)
            } else {
                compute::Completion::Serial(session.engine.execute_int8_sentiment_document_cohort(
                    &model, documents, native, limits.preparation_bytes, envelope.work, envelope.output_bytes,
                    cancellation.clone()).map_err(host_error)?)
            }))?;
            deliver(&session, &facts, &command.task, &ids, heads, work, input_bytes, &completed,
                &encoding, envelope.output_bytes as usize, output, &cancellation)
        }
        Population::Judge(documents) => {
            let completed = stage(&session, || Ok(if let Some(width) = threads {
                compute::Completion::Team(session.engine.execute_int8_judge_document_cohort_with_threads(
                    &model, documents, native, limits.preparation_bytes, envelope.work, envelope.output_bytes,
                    kernel, width, cancellation.clone()).map_err(host_error)?)
            } else {
                compute::Completion::Serial(session.engine.execute_int8_judge_document_cohort(
                    &model, documents, native, limits.preparation_bytes, envelope.work, envelope.output_bytes,
                    cancellation.clone()).map_err(host_error)?)
            }))?;
            deliver(&session, &facts, &command.task, &ids, heads, work, input_bytes, &completed,
                &encoding, envelope.output_bytes as usize, output, &cancellation)
        }
    }
}

impl PreparedPopulation {
    fn requirements(&self, native: NativeLimits, preparation: u64, cap: Envelope, threads: Option<usize>)
        -> Result<Int8ScoredDocumentCohortRequirements, CandidateError> {
        match &self.tasks {
            Population::Classify(documents) => int8_classify_document_cohort_requirements(
                documents, native, preparation, cap.work, cap.output_bytes, threads),
            Population::Sentiment(documents) => int8_sentiment_document_cohort_requirements(
                documents, native, preparation, cap.work, cap.output_bytes, threads),
            Population::Judge(documents) => int8_judge_document_cohort_requirements(
                documents, native, preparation, cap.work, cap.output_bytes, threads),
        }.map_err(host_error)
    }
}
fn check_quote(prepared: &PreparedPopulation, cap: Envelope, actual: Int8ScoredDocumentCohortRequirements,
    declared: Int8ScoredDocumentCohortRequirements) -> Result<(), CandidateError> {
    if actual.documents != prepared.ids.len() || actual.heads != prepared.heads || actual.work != prepared.work
        || actual.documents == 0 || actual.documents > cap.max_documents || actual.heads > cap.max_heads
        || actual.input_bytes > declared.input_bytes || actual.native.kv_bytes > declared.native.kv_bytes
        || actual.native_workspace_bytes > declared.native_workspace_bytes
        || actual.team_workspace_bytes > declared.team_workspace_bytes || actual.output_bytes != declared.output_bytes {
        return Err(CandidateError::Memory);
    }
    Ok(())
}

fn prepare(records: Records, corpus: Corpus, cap: Envelope, control: &mut impl DecodeStepControl)
    -> Result<PreparedPopulation, CandidateError> {
    let (ids, tasks, heads, work) = match (records, corpus) {
        (Records::Classify(records), Corpus::Classify(planner, config)) => {
            let context = PlanContext::new(&config.identity, config.task_ceiling).map_err(|_| CandidateError::Identity)?;
            let (ids, plans, heads, work) = compile_records(records, cap, control, |text, args, control| {
                let args = args.or_else(|| config.defaults.clone()).ok_or(CandidateError::Planning)?;
                let request = ClassificationRequest { document: text, labels: args.labels,
                    mode: args.mode, policy: args.policy, budget: args.budget };
                planner.plan_int8_with_control(&request, &context, config.planning, control)
                    .map_err(|error| host_error(HostedError::Classification(error)))
            })?;
            (ids, Population::Classify(plans), heads, work)
        }
        (Records::Sentiment(records), Corpus::Sentiment(planner, config)) => {
            let context = PlanContext::new(&config.identity, config.task_ceiling).map_err(|_| CandidateError::Identity)?;
            let (ids, plans, heads, work) = compile_records(records, cap, control, |text, args, control| {
                let args = args.or_else(|| config.defaults.clone()).ok_or(CandidateError::Planning)?;
                let request = SentimentRequest { document: text, axes: args.axes, budget: args.budget };
                planner.plan_int8_with_control(&request, &context, config.planning, control)
                    .map_err(|error| host_error(HostedError::Sentiment(error)))
            })?;
            (ids, Population::Sentiment(plans), heads, work)
        }
        (Records::Judge(records), Corpus::Judge(planner, config)) => {
            let context = PlanContext::new(&config.identity, config.task_ceiling).map_err(|_| CandidateError::Identity)?;
            let (ids, plans, heads, work) = compile_records(records, cap, control, |text, args, control| {
                let request = args.or_else(|| config.defaults.clone()).ok_or(CandidateError::Planning)?.into_request(text);
                planner.plan_int8_with_control(&request, &context, config.planning, control)
                    .map_err(|error| host_error(HostedError::Judge(error)))
            })?;
            (ids, Population::Judge(plans), heads, work)
        }
        _ => return Err(CandidateError::Arguments),
    };
    Ok(PreparedPopulation { ids, tasks, heads, work })
}
trait CohortPlan {
    fn heads(&self) -> usize;
    fn work(&self) -> Int8Work;
}
impl CohortPlan for PreparedInt8Classification {
    fn heads(&self) -> usize { self.head_count() }
    fn work(&self) -> Int8Work { self.planned_work() }
}
impl CohortPlan for PreparedInt8Sentiment {
    fn heads(&self) -> usize { self.head_count() }
    fn work(&self) -> Int8Work { self.planned_work() }
}
impl CohortPlan for PreparedInt8Judge {
    fn heads(&self) -> usize { self.head_count() }
    fn work(&self) -> Int8Work { self.planned_work() }
}
fn compile_records<A, P: CohortPlan, C: DecodeStepControl>(records: Vec<BatchDocument<A>>,
    cap: Envelope, control: &mut C,
    mut compile: impl FnMut(String, Option<A>, &mut C) -> Result<P, CandidateError>)
    -> Result<(Vec<String>, Vec<P>, usize, Int8Work), CandidateError> {
    if records.is_empty() || records.len() > cap.max_documents { return Err(CandidateError::Input); }
    let mut ids = Vec::new(); let mut plans = Vec::new();
    ids.try_reserve_exact(records.len()).map_err(|_| CandidateError::Memory)?;
    plans.try_reserve_exact(records.len()).map_err(|_| CandidateError::Memory)?;
    let mut heads = 0_usize; let mut work = Int8Work::default();
    for record in records {
        checkpoint(control)?;
        let BatchDocument { id, text, task_args } = record;
        let prepared = compile(text, task_args, control);
        let terminal = checkpoint(control);
        if let Err(error) = &prepared {
            if error.cancellation().is_some() { return Err(*error); }
        }
        terminal?;
        let prepared = prepared?;
        let next_heads = heads.checked_add(prepared.heads()).filter(|&n| n <= cap.max_heads)
            .ok_or_else(|| CandidateError::classified(ErrorCode::AdmissionOrResourceLimit))?;
        let next_work = work.checked_add(prepared.work())
            .map_err(|_| CandidateError::classified(ErrorCode::BudgetOrTimeout))?;
        if prepared.heads() == 0 || !fits(next_work, cap.work) {
            return Err(CandidateError::classified(ErrorCode::BudgetOrTimeout));
        }
        ids.push(id); plans.push(prepared); heads = next_heads; work = next_work;
    }
    Ok((ids, plans, heads, work))
}
fn fits(work: Int8Work, cap: Int8Work) -> bool {
    work.forward_positions <= cap.forward_positions && work.projected_logits <= cap.projected_logits
        && work.attention_pairs <= cap.attention_pairs && work.projections.fits(cap.projections)
}
fn checkpoint(control: &mut impl DecodeStepControl) -> Result<(), CandidateError> {
    control.prefill_checkpoint(0).map_or(Ok(()), |cause| Err(CandidateError::cancelled(cause)))
}
fn stage<T>(session: &Session, action: impl FnOnce() -> Result<T, CandidateError>) -> Result<T, CandidateError> {
    super::super::source_tasks::checked_session_stage(action, || session.remaining().map(|_| ()))
}
fn host_error(error: HostedError) -> CandidateError {
    match error {
        HostedError::Judge(error) => {
            if let Some(cause) = error.cancellation() { return CandidateError::cancelled(cause); }
            match error {
                Int8JudgeError::Identity => CandidateError::Identity,
                Int8JudgeError::WorkBudget => CandidateError::classified(ErrorCode::BudgetOrTimeout),
                Int8JudgeError::Native(error) => CandidateError::from(HostedError::Native(error)),
                _ => CandidateError::Execution,
            }
        }
        HostedError::Stopped { stop, task_error } => {
            if matches!(stop.kind, DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit) {
                if let Some(error) = task_error {
                    return CandidateError::Classified { code: host_error(*error).code(), cancellation: Some(stop.kind) };
                }
            }
            CandidateError::cancelled(stop.kind)
        }
        HostedError::Join { physical_error: Some(error), .. }
            | HostedError::Scope { physical_error: Some(error), .. } => host_error(*error),
        other => CandidateError::from(other),
    }
}

#[derive(Serialize)]
struct CohortOutput<'a, T: Serialize> {
    schema_version: u32, execution: &'a str, group_steps: u64, projection_groups: u64,
    documents: DocumentResults<'a, T>,
}
struct DocumentResults<'a, T> { ids: &'a [String], results: &'a [T] }
impl<T: Serialize> Serialize for DocumentResults<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.ids.len() != self.results.len() {
            return Err(serde::ser::Error::custom("incomplete document cohort"));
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
    document_count: usize, head_count: usize, input_bytes: u64, planned_model_work: Int8Work,
    #[serde(skip_serializing_if = "Option::is_none")] input_encoding: Option<&'a UntrustedEncoding>,
    #[serde(skip_serializing_if = "Option::is_none")] compute: Option<&'a crate::hosted::Int8ComputeReceipt>,
}
#[allow(clippy::too_many_arguments)]
fn deliver<T: Serialize>(session: &Session, facts: &ArtifactIdentity, task: &str, ids: &[String],
    heads: usize, work: Int8Work, input_bytes: u64,
    completed: &compute::Completion<Int8ScoredCohort<Vec<T>>>, encoding: &UntrustedEncoding,
    cap: usize, output: &mut impl Write, cancellation: &CancellationToken) -> Result<(), CandidateError> {
    let result = completed.result();
    if result.output.len() != ids.len() || ids.is_empty() { return Err(CandidateError::Execution); }
    let result = CohortOutput { schema_version: result.schema_version, execution: &result.execution,
        group_steps: result.group_steps, projection_groups: result.projection_groups,
        documents: DocumentResults { ids, results: &result.output } };
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: &result };
    let report = Metadata { response: &response, protocol: wire::PROTOCOL, task, status: "complete",
        document_count: ids.len(), head_count: heads, input_bytes, planned_model_work: work,
        input_encoding: input_encoding::reported_policy(encoding), compute: completed.compute() };
    // The actual hosted completion and preparation owners outlive staging,
    // external write AND flush, including a rejected or truncated publication.
    publish_checked(&report, cap, output, &|| {
        if let Some(cause) = cancellation.cause() { return Err(CandidateError::cancelled(cause)); }
        session.remaining().map(|_| ())
    })
}

#[cfg(test)] mod tests;
