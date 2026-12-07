//! Candidate classification/sentiment reuse the same admitted model and host.
pub(in crate::candidate_cli) mod batch;
pub(in crate::candidate_cli) mod cohort;
use super::*;
use super::source_tasks::Session;
use crate::{
    candidate_cli::scored::{self as command, Request, ScoredArgs, ScoredCommand},
    hosted::SentimentHostLimits,
    native_engine::decode::DecodeStepControl,
    tasks::{ir::PlanContext,
        classify::{ClassificationPlanner, quantized::PreparedInt8Classification},
        sentiment::{SentimentPlanner, SentimentOptions, quantized::PreparedInt8Sentiment}},
};
use crate::native_engine::lmhead::scoring::ScoringMode;
use crate::tokenizer::untrusted::UntrustedEncoding;

enum Prepared { Classify(PreparedInt8Classification), Sentiment(PreparedInt8Sentiment) }
fn prepare(request: &Request, facts: &ArtifactIdentity, args: &ScoredArgs,
    encoding: &UntrustedEncoding, control: &mut impl DecodeStepControl)
    -> Result<Prepared, CandidateError> {
    if let Some(cause) = control.prefill_checkpoint(0) { return Err(CandidateError::cancelled(cause)); }
    let mut identity = candidate_identity(facts)?;
    let registry = pinned_controls::pinned().map_err(|_| CandidateError::Identity)?;
    let controls = registry.template_controls();
    let eos = controls.entries().iter().find(|e| e.special && e.surface == crate::template::IM_END)
        .map(|e| e.id).ok_or(CandidateError::Identity)?;
    let prepared = match request {
        Request::Classify(request) => {
            let planner = ClassificationPlanner::pinned(controls, eos)
                .and_then(|planner| planner.with_document_encoding(encoding.clone()))
                .map_err(|_| CandidateError::Planning)?;
            identity.task_spec = "classify-v1".to_owned();
            identity.template_digest = *planner.template_digest();
            identity.tokenizer_digest = planner.tokenizer_digest();
            let context = PlanContext::new(&identity, request.budget).map_err(|_| CandidateError::Planning)?;
            let plan = planner.plan_int8_with_control(request, &context, args.classification_limits(), control)
                .map_err(|e| e.cancellation().map_or(CandidateError::Planning, CandidateError::cancelled))?;
            args.admit_plan(plan.required_context(), plan.planned_work())?;
            Prepared::Classify(plan)
        }
        Request::Sentiment { request, policy } => {
            let planner = SentimentPlanner::pinned(controls, SentimentOptions {
                mode: ScoringMode::FullVocabulary, eos_token_id: eos, policy: *policy,
            }).and_then(|planner| planner.with_document_encoding(encoding.clone()))
                .map_err(|_| CandidateError::Planning)?;
            identity.task_spec = "sentiment-v1".to_owned();
            identity.template_digest = *planner.template_digest();
            identity.tokenizer_digest = planner.tokenizer_digest();
            let context = PlanContext::new(&identity, request.budget).map_err(|_| CandidateError::Planning)?;
            let plan = planner.plan_int8_with_control(request, &context, args.sentiment_limits(), control)
                .map_err(|e| e.cancellation().map_or(CandidateError::Planning, CandidateError::cancelled))?;
            args.admit_plan(plan.required_context(), plan.planned_work())?;
            Prepared::Sentiment(plan)
        }
    };
    if let Some(cause) = control.prefill_checkpoint(0) { return Err(CandidateError::cancelled(cause)); }
    Ok(prepared)
}

pub(in crate::candidate_cli) fn execute(command: ScoredCommand, common: CandidateArgs, limits: Limits,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let prefill = command.prefill.limits()?;
    if limits.compute != command.compute.admit_prefill(prefill)? { return Err(CandidateError::Arguments); }
    let encoding = command.args.encoding_policy(&command.encoding)?;
    // Session precedes every input, planner and output allocation. Its modeled
    // preparation charge survives all returned failures and final delivery.
    let session = Session::new_with_prefill(&common, limits, prefill)?;
    let budget = command.args.budget(limits);
    let recipe = command.recipe.as_deref().map(|path|
        session.read_recipe(path, "classify", common.max_input_bytes, budget)).transpose()?;
    let text = session.read(&command.args.input, input, common.max_input_bytes)?;
    let request = match recipe {
        Some(recipe) => {
            if text.is_empty() { return Err(CandidateError::Input); }
            recipe.classification_request(&text).map(Request::Classify).map_err(|_| CandidateError::Input)
        }
        None => match command.labels {
            Some(labels) => labels.request(text, budget, common.max_input_bytes).map(Request::Classify),
            None => command::request(command.kind, &text, budget, common.max_input_bytes),
        },
    };
    session.remaining()?;
    let request = request?;
    let facts = session.facts(&common)?;
    let prepared = prepare(&request, &facts, &command.args, &encoding, &mut session.control())?;
    session.remaining()?;
    // Only a complete bound plan with ALL work axes admitted can load weights.
    let cancellation = CancellationToken::default();
    let model = session.load(&common, limits, &facts, cancellation.clone())?;
    let cap = command.args.max_result_bytes + 4096;
    match prepared {
        Prepared::Classify(plan) => {
            let native = session.native(&common)?;
            let result = if limits.compute.threads == 1 {
                compute::Completion::Serial(match prefill {
                    Some(prefill) => session.engine.execute_int8_classify_layer_major(&model, plan, native, prefill, cancellation),
                    None => session.engine.execute_int8_classify(&model, plan, native, cancellation),
                }.map_err(CandidateError::from)?)
            } else {
                let kernel = crate::native_engine::simd::config::process_kernel();
                compute::Completion::Team(match prefill {
                    Some(prefill) => session.engine.execute_int8_classify_layer_major_with_threads(
                        &model, plan, native, kernel, limits.compute.threads, prefill, cancellation),
                    None => session.engine.execute_int8_classify_with_threads(
                        &model, plan, native, kernel, limits.compute.threads, cancellation),
                }.map_err(CandidateError::from)?)
            };
            deliver(&session, &facts, &result, &encoding, cap, output)
        }
        Prepared::Sentiment(plan) => {
            let host = SentimentHostLimits {
                native: session.native(&common)?, preparation_reserve_bytes: limits.preparation_bytes,
                max_model_work: command.args.work_ceiling(),
            };
            let result = if limits.compute.threads == 1 {
                compute::Completion::Serial(match prefill {
                    Some(prefill) => session.engine.execute_int8_sentiment_layer_major(&model, plan, host, prefill, cancellation),
                    None => session.engine.execute_int8_sentiment(&model, plan, host, cancellation),
                }.map_err(CandidateError::from)?)
            } else {
                let kernel = crate::native_engine::simd::config::process_kernel();
                compute::Completion::Team(match prefill {
                    Some(prefill) => session.engine.execute_int8_sentiment_layer_major_with_threads(
                        &model, plan, host, kernel, limits.compute.threads, prefill, cancellation),
                    None => session.engine.execute_int8_sentiment_with_threads(
                        &model, plan, host, kernel, limits.compute.threads, cancellation),
                }.map_err(CandidateError::from)?)
            };
            deliver(&session, &facts, &result, &encoding, cap, output)
        }
    }
}
fn deliver<T: Serialize>(session: &Session, facts: &ArtifactIdentity, guarded: &compute::Completion<T>,
    encoding: &UntrustedEncoding, cap: usize, output: &mut impl Write) -> Result<(), CandidateError> {
    session.remaining()?;
    let response = CandidateResponse { schema_version: 1, scope: "real-artifact-current-candidate",
        evidence: "non_authoritative", model_id: &facts.model_id, source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256, logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id, output: guarded.result() };
    // The completion keeps the ordinary output guard alive through external
    // write and flush. A team's physical receipt is separate from task identity.
    let response = compute::Response { response: &response, compute: guarded.compute() };
    let response = input_encoding::Response { response: &response,
        input_encoding: input_encoding::reported_policy(encoding) };
    publish_checked(&response, cap, output, &|| session.remaining().map(|_| ()))
}

#[cfg(test)] mod tests;
