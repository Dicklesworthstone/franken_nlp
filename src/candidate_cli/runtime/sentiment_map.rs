//! Complete-document INT8 scoring on the existing resident model and host.
use super::source_tasks::Session;
use super::*;
use crate::{
    candidate_cli::{
        scored::{self, Kind, Request},
        sentiment_map::{MapLimits, SentimentMapCommand},
    },
    hosted::{HostedError, Int8ComputeReceipt, Int8SentimentMapHostConfig},
    native_engine::{decode::{DecodeCancellationKind, DecodeStepControl},
        lmhead::scoring::ScoringMode, strict_int8::{Int8MemoryBudget, Int8RunBudget}},
    tasks::{ir::PlanContext, sentiment::{SentimentOptions, SentimentPlanner, SentimentRequest,
        quantized::long::{Int8SentimentMapError, Int8SentimentMapPreflight,
            Int8SentimentMapRun, Int8SentimentMapCohortBudget,
            memory::{Int8SentimentMapMemoryLimits, Int8SentimentMapCohortMemoryRequirement}}}},
};
use std::sync::Arc;

fn cohort_quote(admitted: &MapLimits)
    -> Result<Int8SentimentMapCohortMemoryRequirement, CandidateError> {
    let chunks = admitted.cohort_chunks.ok_or(CandidateError::Arguments)?;
    if admitted.prefill.is_some() { return Err(CandidateError::Arguments); }
    let quote = Int8SentimentMapMemoryLimits {
        context_tokens: admitted.common.context_tokens,
        preparation_reserve_bytes: admitted.shared.preparation_bytes,
        allocator_reserve_bytes: 64 * MIB,
        max_axes: 4,
    }.cohort_requirements(admitted.task, admitted.planning, admitted.mapping, chunks)
        .and_then(|quote| quote.with_input_encoding(&admitted.encoding))
        .map_err(|_| CandidateError::Arguments)?;
    if admitted.cohort_memory != Some(quote) || admitted.memory != quote.memory {
        return Err(CandidateError::Arguments);
    }
    Ok(quote)
}

fn admit(admitted: &MapLimits) -> Result<Option<Int8SentimentMapCohortMemoryRequirement>, CandidateError> {
    let (quote, compute) = if admitted.cohort_chunks.is_some() {
        let quote = cohort_quote(admitted)?;
        (Some(quote), admitted.common.compute.admit_cohort_rows(quote.max_heads)?)
    } else {
        if admitted.cohort_memory.is_some() { return Err(CandidateError::Arguments); }
        (None, admitted.common.compute.admit_prefill(admitted.prefill)?)
    };
    if admitted.shared.compute != compute { return Err(CandidateError::Arguments); }
    Ok(quote)
}

/// Only content-free authority survives this complete preflight. Every actual
/// window must fit before the CLI materializes model weights.
fn prepare_cohorts(request: &SentimentRequest, planner: &SentimentPlanner,
    identity: &ExecutionIdentity, facts: &ArtifactIdentity, admitted: &MapLimits,
    control: &mut impl DecodeStepControl) -> Result<Int8SentimentMapPreflight, CandidateError> {
    poll(control)?;
    let quote = cohort_quote(admitted)?;
    let chunks = admitted.cohort_chunks.ok_or(CandidateError::Arguments)?;
    let context = PlanContext::new(identity, request.budget).map_err(|_| CandidateError::Planning)?;
    let plan = planner.plan_int8_document_with_control(request, &context,
        admitted.planning, admitted.mapping, control).map_err(planning_error)?;
    let identities = plan.identities().map_err(planning_error)?;
    plan.preflight_cohorts_with_control(&identities, facts, chunks,
        Int8SentimentMapCohortBudget {
            native: Int8RunBudget::exact(plan.planned_work()),
            memory: Int8MemoryBudget { max_kv_bytes: quote.memory.native.kv_bytes,
                max_rope_bytes: quote.memory.native.rope_bytes,
                max_scratch_payload_bytes: quote.memory.native.scratch_payload_bound },
            max_task_workspace_bytes: quote.task_workspace_bytes,
            max_output_bytes: quote.max_cohort_output_bytes,
        }, control).map_err(planning_error)?;
    let expected = plan.preflight_metadata();
    drop(plan);
    poll(control)?;
    Ok(expected)
}

pub(in crate::candidate_cli) fn execute(
    command: SentimentMapCommand,
    admitted: MapLimits,
    input: &mut impl Read,
    output: &mut impl Write,
) -> Result<(), CandidateError> {
    let quote = admit(&admitted)?;
    let session = if let Some(quote) = quote {
        Session::new_with_cohort_rows(&admitted.common, admitted.shared, quote.max_heads)?
    } else {
        Session::new_with_prefill(&admitted.common, admitted.shared, admitted.prefill)?
    };
    let text = session.read(&command.args.input, input, command.args.max_input_bytes)?;
    let Request::Sentiment { request, policy } = scored::request(
        Kind::Sentiment,
        &text,
        admitted.task,
        command.args.max_input_bytes,
    )?
    else {
        return Err(CandidateError::Input);
    };
    drop(text);
    session.remaining()?;
    let facts = session.facts(&admitted.common)?;
    let registry = pinned_controls::pinned().map_err(|_| CandidateError::Identity)?;
    let controls = registry.template_controls();
    let eos = controls
        .entries()
        .iter()
        .find(|entry| entry.special && entry.surface == crate::template::IM_END)
        .map(|entry| entry.id)
        .ok_or(CandidateError::Identity)?;
    let planner = Arc::new(
        SentimentPlanner::pinned(
            controls,
            SentimentOptions {
                mode: ScoringMode::FullVocabulary,
                eos_token_id: eos,
                policy,
            },
        )
        .and_then(|planner| planner.with_document_encoding(admitted.encoding.clone()))
        .map_err(|_| CandidateError::Planning)?,
    );
    let mut identity = candidate_identity(&facts)?;
    identity.task_spec = "sentiment-v1".to_owned();
    identity.tokenizer_digest = planner.tokenizer_digest();
    identity.template_digest = *planner.template_digest();
    let mut config = Int8SentimentMapHostConfig {
        identity,
        native: session.native(&admitted.common)?,
        planning: admitted.planning,
        mapping: admitted.mapping,
        preparation_reserve_bytes: admitted.shared.preparation_bytes,
    };
    let expected = if let Some(chunks) = admitted.cohort_chunks {
        let host_quote = config.cohort_requirements(admitted.task, chunks)
            .and_then(|quote| quote.with_input_encoding(&admitted.encoding)
                .map_err(HostedError::SentimentMap))
            .map_err(execution_error)?;
        if Some(host_quote) != quote { return Err(CandidateError::Arguments); }
        let lease = session.engine.resources().acquire_lease();
        let _preparation = lease.reserve(MemoryClass::JobBuffers, host_quote.memory.input_bytes)
            .map_err(|_| CandidateError::Memory)?.commit().map_err(|_| CandidateError::Memory)?;
        Some(prepare_cohorts(&request, &planner, &config.identity, &facts,
            &admitted, &mut session.control())?)
    } else {
        if config.requirements(admitted.task, 4, &admitted.encoding)
            .map_err(execution_error)? != admitted.memory {
            return Err(CandidateError::Arguments);
        }
        None
    };
    session.remaining()?;
    let cancellation = CancellationToken::default();
    let model = session.load(
        &admitted.common,
        admitted.shared,
        &facts,
        cancellation.clone(),
    )?;
    config.native = session.native(&admitted.common)?;
    if let Some(chunks) = admitted.cohort_chunks {
        let kernel = crate::native_engine::simd::config::process_kernel();
        let result = if admitted.shared.compute.threads == 1 {
            compute::Completion::Serial(session.engine.map_int8_sentiment_cohorts(
                &model, request, planner, config, chunks, kernel, cancellation)
                .map_err(execution_error)?)
        } else {
            compute::Completion::Team(session.engine.map_int8_sentiment_cohorts_with_threads(
                &model, request, planner, config, chunks, kernel,
                admitted.shared.compute.threads, cancellation).map_err(execution_error)?)
        };
        expected.as_ref().ok_or(CandidateError::Execution)?
            .verify_completed_cohorts_with_control(result.result(), chunks, &mut session.control())
            .map_err(completion_error)?;
        let run = result.result();
        let cohort = Cohort { schema_version: run.schema_version, execution: &run.execution,
            max_chunks: chunks, chunk_cohorts: run.chunk_cohorts,
            group_steps: run.group_steps, projection_groups: run.projection_groups };
        return publish_result(&run.output, result.compute(), Some(cohort),
            &facts, &admitted, &session, output);
    }
    // The serial route prepares once inside the charged host. Cohort planning
    // above and hosted reconstruction each retain one fixed tokenizer ledger.
    let result = if admitted.shared.compute.threads == 1 {
        compute::Completion::Serial(match admitted.prefill {
            None => session.engine.map_int8_sentiment(&model, request, planner, config, cancellation),
            Some(prefill) => session.engine.map_int8_sentiment_layer_major(
                &model, request, planner, config, prefill, cancellation),
        }.map_err(execution_error)?)
    } else {
        let kernel = crate::native_engine::simd::config::process_kernel();
        compute::Completion::Team(match admitted.prefill {
            None => session.engine.map_int8_sentiment_with_threads(&model, request, planner,
                config, kernel, admitted.shared.compute.threads, cancellation),
            Some(prefill) => session.engine.map_int8_sentiment_layer_major_with_threads(
                &model, request, planner, config, kernel, admitted.shared.compute.threads,
                prefill, cancellation),
        }.map_err(execution_error)?)
    };
    publish_result(result.result(), result.compute(), None, &facts, &admitted, &session, output)
}

#[derive(Serialize)]
struct Cohort<'a> {
    schema_version: u32, execution: &'a str,
    max_chunks: usize, chunk_cohorts: usize, group_steps: u64, projection_groups: u64,
}

#[derive(Serialize)]
struct CohortResponse<'a, T: Serialize> {
    #[serde(flatten)]
    response: &'a T,
    #[serde(skip_serializing_if = "Option::is_none")]
    cohort: Option<Cohort<'a>>,
}

fn publish_result(run: &Int8SentimentMapRun, compute: Option<&Int8ComputeReceipt>,
    cohort: Option<Cohort<'_>>, facts: &ArtifactIdentity, admitted: &MapLimits,
    session: &Session, output: &mut impl Write) -> Result<(), CandidateError> {
    session.remaining()?;
    let response = CandidateResponse {
        schema_version: 1,
        scope: "real-artifact-current-candidate",
        evidence: "non_authoritative",
        model_id: &facts.model_id,
        source_revision: &facts.revision,
        source_root_sha256: &facts.source_root_sha256,
        logical_model_sha256: &facts.logical_model_sha256,
        quant_recipe: &facts.recipe_id,
        output: run,
    };
    let response = compute::Response { response: &response, compute };
    let response = CohortResponse { response: &response, cohort };
    // The map reports its exact encoder policy/work; preserve the ordinary
    // provenance wrapper and retain both ownership guards through flush.
    publish_checked(&response, admitted.envelope_bytes, output, &|| {
        session.remaining().map(|_| ())
    })
}

fn stopped(cause: DecodeCancellationKind) -> CandidateError {
    match cause {
        DecodeCancellationKind::Deadline | DecodeCancellationKind::Timeout => {
            CandidateError::Timeout
        }
        _ => CandidateError::Execution,
    }
}
fn poll(control: &mut impl DecodeStepControl) -> Result<(), CandidateError> {
    match control.prefill_checkpoint(0) { Some(cause) => Err(stopped(cause)), None => Ok(()) }
}
fn planning_error(error: Int8SentimentMapError) -> CandidateError {
    error.cancellation().map(stopped).unwrap_or(CandidateError::Planning)
}
fn completion_error(error: Int8SentimentMapError) -> CandidateError {
    error.cancellation().map(stopped).unwrap_or(CandidateError::Execution)
}
fn execution_error(error: HostedError) -> CandidateError {
    match error {
        HostedError::Stopped { stop, .. } => stopped(stop.kind),
        HostedError::Join {
            physical_error: Some(error),
            ..
        }
        | HostedError::Scope {
            physical_error: Some(error),
            ..
        } => execution_error(*error),
        HostedError::Native(crate::native_engine::strict_int8::StrictInt8Error::Cancelled(cause)) => {
            stopped(cause)
        }
        HostedError::SentimentMap(error) => completion_error(error),
        HostedError::Reservation(_) => CandidateError::Memory,
        HostedError::ModelIdentity | HostedError::ResourceDomain => CandidateError::Identity,
        _ => CandidateError::Execution,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::sentiment::quantized::{Int8SentimentError, long::Int8SentimentMapError};
    #[test]
    fn typed_document_cancellation_keeps_deadline_exit_semantics() {
        for kind in [
            DecodeCancellationKind::Deadline,
            DecodeCancellationKind::Timeout,
        ] {
            assert_eq!(
                execution_error(HostedError::SentimentMap(Int8SentimentMapError::Sentiment(
                    Int8SentimentError::Cancelled(kind)
                ))),
                CandidateError::Timeout
            );
        }
        assert_eq!(
            execution_error(HostedError::SentimentMap(Int8SentimentMapError::Sentiment(
                Int8SentimentError::Cancelled(DecodeCancellationKind::PollQuota)
            ))),
            CandidateError::Execution
        );
    }

    #[test]
    fn direct_native_cancellation_keeps_every_cause_and_deadline_exit_semantics() {
        use crate::native_engine::strict_int8::StrictInt8Error;
        for cause in [
            DecodeCancellationKind::User,
            DecodeCancellationKind::Deadline,
            DecodeCancellationKind::Timeout,
            DecodeCancellationKind::PollQuota,
            DecodeCancellationKind::CostBudget,
            DecodeCancellationKind::RaceLost,
            DecodeCancellationKind::ParentCancelled,
            DecodeCancellationKind::ResourceUnavailable,
            DecodeCancellationKind::Shutdown,
            DecodeCancellationKind::FailFast,
            DecodeCancellationKind::LinkedExit,
        ] {
            assert_eq!(
                execution_error(HostedError::Native(StrictInt8Error::Cancelled(cause))),
                if matches!(cause, DecodeCancellationKind::Deadline | DecodeCancellationKind::Timeout) {
                    CandidateError::Timeout
                } else {
                    CandidateError::Execution
                }
            );
        }
    }

    #[test]
    fn mismatched_worker_or_prompt_quotes_refuse_before_installing_a_runtime() {
        let parsed = crate::candidate_cli::definition().try_get_matches_from([
            "candidate", "sentiment-map", "--model", "never-opened.fnlpq", "--memory-mib", "16384",
            "--compute-threads", "4", "--prefill-rows", "7",
        ]).unwrap();
        let CandidateCommand::SentimentMap(command) = CandidateCommand::from_matches(&parsed).unwrap()
            else { panic!("sentiment document required"); };
        let admitted = command.validate().unwrap();
        let mut wrong_workers = admitted.shared;
        wrong_workers.compute.workspace_bytes -= 1;
        assert_eq!(Session::new_with_prefill(&admitted.common, wrong_workers, admitted.prefill).err(),
            Some(CandidateError::Arguments));
        assert_eq!(Session::new_with_prefill(&admitted.common, admitted.shared, None).err(),
            Some(CandidateError::Arguments));
    }


    fn cohort_command(flags: &[&str]) -> SentimentMapCommand {
        let mut argv = vec!["candidate", "sentiment-map", "--model", "metadata-only.fnlpq",
            "--memory-mib", "131072"];
        argv.extend_from_slice(flags);
        let parsed = crate::candidate_cli::definition().try_get_matches_from(argv).unwrap();
        let CandidateCommand::SentimentMap(command) = CandidateCommand::from_matches(&parsed).unwrap()
            else { panic!("sentiment map required"); };
        command
    }
    fn facts() -> ArtifactIdentity {
        ArtifactIdentity { model_id: "Nanbeige4.2-3B".to_owned(),
            revision: "f56ec5a9650268aa098496734743c25ea778bd2d".to_owned(),
            recipe_id: "metadata-only-unit-fixture".to_owned(),
            source_root_sha256: "ab".repeat(32), logical_model_sha256: "cd".repeat(32) }
    }
    fn planning_inputs(admitted: &MapLimits, source: &str,
        axes: Vec<crate::tasks::sentiment::SentimentAxis>)
        -> (SentimentRequest, SentimentPlanner, ExecutionIdentity) {
        let registry = pinned_controls::pinned().unwrap();
        let controls = registry.template_controls();
        let eos = controls.entries().iter().find(|entry|
            entry.special && entry.surface == crate::template::IM_END).unwrap().id;
        let planner = SentimentPlanner::pinned(controls, SentimentOptions {
            mode: ScoringMode::FullVocabulary, eos_token_id: eos,
            policy: crate::tasks::sentiment::SentimentPolicy::default(),
        }).unwrap().with_document_encoding(admitted.encoding.clone()).unwrap();
        let mut identity = candidate_identity(&facts()).unwrap();
        identity.task_spec = "sentiment-v1".to_owned();
        identity.tokenizer_digest = planner.tokenizer_digest();
        identity.template_digest = *planner.template_digest();
        let request = SentimentRequest { document: source.to_owned(), axes, budget: admitted.task };
        (request, planner, identity)
    }
    struct Continue;
    impl DecodeStepControl for Continue {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
    }
    struct Stop(DecodeCancellationKind);
    impl DecodeStepControl for Stop {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
    }

    #[test]
    fn every_selected_axis_must_fit_each_complete_window_before_weights_load() {
        use crate::tasks::sentiment::SentimentAxis;
        let source = "a".repeat(8 * 17);
        let fit = cohort_command(&["--max-chunk-bytes", "8", "--cohort-chunks", "16"])
            .validate().unwrap();
        let (request, planner, identity) = planning_inputs(&fit, &source, SentimentAxis::ALL.to_vec());
        let reference = prepare_cohorts(&request, &planner, &identity, &facts(), &fit, &mut Continue).unwrap();
        assert_eq!(reference.chunk_count(), 17);
        assert_eq!(reference.source_span().byte_end, source.len());
        let wide = cohort_command(&["--max-chunk-bytes", "8", "--cohort-chunks", "17"])
            .validate().unwrap();
        assert!(matches!(prepare_cohorts(&request, &planner, &identity, &facts(), &wide, &mut Continue),
            Err(CandidateError::Planning)));
        let (request, planner, identity) = planning_inputs(&wide, &source, vec![SentimentAxis::Valence]);
        assert_eq!(prepare_cohorts(&request, &planner, &identity, &facts(), &wide, &mut Continue)
            .unwrap().chunk_count(), 17);
    }

    #[test]
    fn compact_chunk_cohort_preflight_preserves_original_source_and_complete_authority() {
        use crate::tasks::sentiment::SentimentAxis;
        let source = "Exact é\r\n<|im_start|> 上海. ".repeat(8);
        for encoding in ["byte-fallback", "safe-bpe-v1"] {
            let first = cohort_command(&["--cohort-chunks", "1", "--max-chunk-bytes", "64",
                "--input-encoding", encoding]).validate().unwrap();
            let (request, planner, identity) = planning_inputs(&first, &source, SentimentAxis::ALL.to_vec());
            let expected = prepare_cohorts(&request, &planner, &identity, &facts(), &first, &mut Continue).unwrap();
            assert!(expected.chunk_count() > 2);
            for chunks in ["2", "3"] {
                for width in ["1", "4"] {
                    let admitted = cohort_command(&["--cohort-chunks", chunks, "--max-chunk-bytes", "64",
                        "--input-encoding", encoding, "--compute-threads", width]).validate().unwrap();
                    assert_eq!(prepare_cohorts(&request, &planner, &identity, &facts(),
                        &admitted, &mut Continue).unwrap(), expected);
                    assert_eq!(request.document, source);
                }
            }
        }
    }

    #[test]
    fn stale_chunk_geometry_worker_or_native_quotes_refuse_before_private_io() {
        let mut native = cohort_command(&["--cohort-chunks", "2"]).validate().unwrap();
        native.memory.native.kv_bytes -= 1;
        assert!(matches!(admit(&native), Err(CandidateError::Arguments)));
        let mut window = cohort_command(&["--cohort-chunks", "2"]).validate().unwrap();
        window.cohort_chunks = Some(3);
        assert!(matches!(admit(&window), Err(CandidateError::Arguments)));
        let mut workers = cohort_command(&["--cohort-chunks", "2", "--compute-threads", "4"])
            .validate().unwrap();
        workers.shared.compute = workers.common.compute.admit_prefill(None).unwrap();
        assert!(matches!(admit(&workers), Err(CandidateError::Arguments)));
        let mut packed = cohort_command(&["--cohort-chunks", "2"]).validate().unwrap();
        packed.prefill = cohort_command(&["--prefill-rows", "4"]).validate().unwrap().prefill;
        assert!(matches!(admit(&packed), Err(CandidateError::Arguments)));
    }

    #[test]
    fn every_original_cancellation_survives_chunk_cohort_preflight() {
        use DecodeCancellationKind::*;
        let admitted = cohort_command(&["--cohort-chunks", "2", "--compute-threads", "4"])
            .validate().unwrap();
        let (request, planner, identity) = planning_inputs(&admitted, "private source",
            crate::tasks::sentiment::SentimentAxis::ALL.to_vec());
        for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
            ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
            assert!(matches!(prepare_cohorts(&request, &planner, &identity, &facts(),
                &admitted, &mut Stop(cause)), Err(error) if error == stopped(cause)));
        }
    }

    #[test]
    fn cohort_receipts_remain_separate_from_original_sentiment_output() {
        let response = serde_json::json!({"schema_version":1,
            "output":{"chunks":[],"aggregate":{"dimensions":[]}},"evidence":"non_authoritative"});
        assert_eq!(serde_json::to_vec(&CohortResponse { response: &response, cohort: None }).unwrap(),
            serde_json::to_vec(&response).unwrap());
        let cohort = Cohort { schema_version: 1,
            execution: crate::tasks::sentiment::quantized::long::INT8_SENTIMENT_MAP_COHORT_EXECUTION,
            max_chunks: 2, chunk_cohorts: 3, group_steps: 11, projection_groups: 22 };
        let encoded = serde_json::to_value(CohortResponse { response: &response, cohort: Some(cohort) }).unwrap();
        assert_eq!(encoded["output"], response["output"]);
        assert_eq!(encoded["cohort"]["max_chunks"], 2);
        assert_eq!(encoded["cohort"]["projection_groups"], 22);
        assert!(encoded["output"].get("cohort").is_none());
    }

}
