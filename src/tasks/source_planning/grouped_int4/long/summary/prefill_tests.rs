//! Public reducer admission without entering synthetic projection weights.
use super::*;
use super::super::{tests as fixtures,
    keyphrases::{Int4CorpusKeyphraseError, Int4KeyphraseLimits}, question::SourceQuestion};
use crate::native_engine::{generation::grouped_int4::bind_candidate_model,
    strict_int4::{Int4MemoryBudget, weights::projection_fixture}};

struct Stop(DecodeCancellationKind);
impl DecodeStepControl for Stop {
    fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
}
fn prefill() -> Int4PrefillLimits {
    Int4PrefillLimits { max_batch_rows: 4,
        max_extra_scratch_bytes: Int4PrefillLimits::required_extra_scratch_bytes(4).unwrap() }
}

#[test]
fn exact_reducers_keep_complete_plan_admission_and_cancellation_before_forward() {
    let planner = fixtures::planner(); let (weights, _) = projection_fixture(32);
    let required = Int4MemoryRequirement::for_context(1, 32).unwrap();
    let mut engine = StrictInt4Engine::new(&weights, 1, Int4MemoryBudget {
        max_kv_bytes: required.kv_bytes, max_rope_bytes: required.rope_bytes,
        max_scratch_payload_bytes: required.scratch_payload_bound,
    }).unwrap();
    let controls = crate::tokenizer::pinned_controls::pinned().unwrap();
    let vocabulary = ExtractionVocabulary::pinned(controls.template_controls()).unwrap();
    for summary in [true, false] {
        let task = if summary { SourceMapTask::Summarize(Default::default()) }
            else { SourceMapTask::Keyphrases(Default::default()) };
        let identity = bind_candidate_model(fixtures::identity(&planner, &task, 32), weights.identity()).unwrap();
        let budget = fixtures::budget();
        let prepare = || planner.plan_int4_map_with_control("Alpha Beta Gamma", &task, budget,
            &PlanContext::new(&identity, budget).unwrap(), SourcePlanningLimits::default(),
            fixtures::limits(), 32, &mut fixtures::Continue).unwrap();
        for missing_identity in [false, true] {
            let prepared = prepare(); assert!(prepared.chunk_count() > 1);
            let mut identities = fixtures::admitted(&prepared);
            if missing_identity { identities.pop(); }
            if summary {
                let error = prepared.execute_summary_layer_major_with_control(&identities, &mut engine,
                    &vocabulary, Int4SummaryLimits::default(), prefill(), &mut fixtures::Continue)
                    .err().expect("complete summary capacity must refuse before the first chunk");
                assert!(matches!(error, Int4CorpusSummaryError::Map(Int4SourceMapError::Admission)));
            } else {
                let error = prepared.execute_keyphrases_layer_major_with_control(&identities, &mut engine,
                    &vocabulary, Int4KeyphraseLimits::default(), prefill(), &mut fixtures::Continue)
                    .err().expect("complete keyphrase capacity must refuse before the first chunk");
                assert!(matches!(error, Int4CorpusKeyphraseError::Map(Int4SourceMapError::Admission)));
            }
            assert!(!engine.is_poisoned()); assert!(engine.kv_cache().all_slots_have_len(0));
        }
        for cause in [DecodeCancellationKind::ParentCancelled, DecodeCancellationKind::Deadline] {
            let prepared = prepare(); let identities = fixtures::admitted(&prepared);
            let invalid = Int4PrefillLimits { max_batch_rows: 0, max_extra_scratch_bytes: 0 };
            let cancellation = if summary {
                prepared.execute_summary_layer_major_with_control(&identities, &mut engine, &vocabulary,
                    Int4SummaryLimits::default(), invalid, &mut Stop(cause)).err().unwrap().cancellation()
            } else {
                prepared.execute_keyphrases_layer_major_with_control(&identities, &mut engine, &vocabulary,
                    Int4KeyphraseLimits::default(), invalid, &mut Stop(cause)).err().unwrap().cancellation()
            };
            assert_eq!(cancellation, Some(cause));
            assert!(!engine.is_poisoned()); assert!(engine.kv_cache().all_slots_have_len(0));
        }
    }
}

#[test]
fn question_prefill_admits_all_nonblank_passages_before_any_native_mutation() {
    let planner = fixtures::planner(); let (weights, _) = projection_fixture(32);
    let required = Int4MemoryRequirement::for_context(1, 32).unwrap();
    let mut engine = StrictInt4Engine::new(&weights, 1, Int4MemoryBudget {
        max_kv_bytes: required.kv_bytes, max_rope_bytes: required.rope_bytes,
        max_scratch_payload_bytes: required.scratch_payload_bound,
    }).unwrap();
    let controls = crate::tokenizer::pinned_controls::pinned().unwrap();
    let vocabulary = ExtractionVocabulary::pinned(controls.template_controls()).unwrap();
    let mut identity = fixtures::identity(&planner, &SourceMapTask::Ner(Default::default()), 32);
    identity.task_spec = crate::tasks::answer::ANSWER_TASK_VERSION.to_owned();
    let identity = bind_candidate_model(identity, weights.identity()).unwrap();
    let question = SourceQuestion { question: "Who is named?".to_owned(),
        options: Default::default(), verification: Default::default() };
    let budget = fixtures::budget();
    let prepare = || planner.plan_int4_question_with_control("Alpha                Beta", &question, budget,
        &PlanContext::new(&identity, budget).unwrap(), SourcePlanningLimits::default(),
        fixtures::limits(), 32, &mut fixtures::Continue).unwrap();
    for missing_identity in [false, true] {
        let prepared = prepare();
        assert!(prepared.preflight_metadata().chunk_count() > prepared.preflight_metadata().native_chunks());
        let mut identities: Vec<_> = prepared.execution_identities().cloned().collect();
        if missing_identity { identities.pop(); }
        let error = prepared.execute_layer_major_with_control(&identities, &mut engine, &vocabulary,
            prefill(), &mut fixtures::Continue).err().expect("whole-question admission must precede native work");
        assert!(matches!(error, Int4SourceMapError::Admission));
        assert!(!engine.is_poisoned()); assert!(engine.kv_cache().all_slots_have_len(0));
    }
    let prepared = prepare(); let identities: Vec<_> = prepared.execution_identities().cloned().collect();
    let error = prepared.execute_layer_major_with_control(&identities, &mut engine, &vocabulary,
        prefill(), &mut Stop(DecodeCancellationKind::ParentCancelled)).err().unwrap();
    assert_eq!(error.cancellation(), Some(DecodeCancellationKind::ParentCancelled));
    assert!(!engine.is_poisoned()); assert!(engine.kv_cache().all_slots_have_len(0));
}
