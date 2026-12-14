//! Admission and ownership contracts; these fixtures do not execute a model.
use super::*;
use crate::tokenizer::untrusted::{SafeBpeLimits, SafeBpeWorkLimits, UntrustedEncoding};

fn config() -> SourceMapConfig<SourceSummarySynthesis> { super::super::super::tests::config() }
fn planner() -> SourceTaskPlanner {
    let controls = crate::tokenizer::pinned_controls::pinned().unwrap();
    SourceTaskPlanner::pinned(controls.template_controls(), 166_101).unwrap()
}

#[test]
fn every_hierarchy_transcript_and_level_remains_charged_after_discovery() {
    let mut c = config(); let chunks = 3;
    let one = Hierarchy(SummaryHierarchyLimits { max_passes: 1, max_levels: 1, ..SummaryHierarchyLimits::default() });
    let many = Hierarchy(SummaryHierarchyLimits { max_passes: 4, max_levels: 3, ..SummaryHierarchyLimits::default() });
    assert_eq!(many.output_tokens(&c, chunks).unwrap(), 7 * u64::from(c.budget.max_output_tokens));
    let extra_pass = c.budget.max_output_bytes * 4 + u64::from(c.budget.max_output_tokens) * 8 + 256;
    assert_eq!(many.workspace_bytes(&c, chunks).unwrap() - one.workspace_bytes(&c, chunks).unwrap(),
        3 * extra_pass + 2 * 128);
    let complete = many.workspace_bytes(&c, chunks).unwrap();
    c.task.synthesis_options.max_bullets = 1;
    assert_eq!(many.workspace_bytes(&c, chunks).unwrap(), complete);
    assert!(many.workspace_bytes(&c, 0).is_err());
    let invalid = Hierarchy(SummaryHierarchyLimits { max_passes: 0, ..SummaryHierarchyLimits::default() });
    assert!(invalid.workspace_bytes(&c, chunks).is_err());
    assert!(invalid.output_tokens(&c, chunks).is_err());
    c.budget.max_output_bytes = u64::MAX;
    assert!(many.workspace_bytes(&c, chunks).is_err());
}

#[test]
fn source_and_one_shared_encoder_remain_owned_without_renewing_row_kv_authority() {
    let mut c = config(); let mode = Hierarchy(SummaryHierarchyLimits::default());
    let row = requirements(c.native).unwrap(); c.budget.max_kv_bytes = row.kv_bytes;
    c.mapping.reduction.map_batch_chunks = 3;
    let original = c.budget;
    assert_eq!(c.synthesis_cohort_requirements().unwrap().native.kv_bytes, 3 * row.kv_bytes);
    mode.validate(&c, 10, row.kv_bytes, &planner()).unwrap(); assert_eq!(c.budget, original);
    let policy = UntrustedEncoding::SafeBpeV1(SafeBpeLimits { max_input_bytes: 4096,
        max_output_tokens: 4096, max_pair_checks: 1 << 24, max_pair_bytes: 1 << 28 });
    let work = SafeBpeWorkLimits { max_input_bytes: 65_536, max_output_tokens: 65_536,
        max_pair_checks: 1 << 26, max_pair_bytes: 1 << 30 };
    let compact = planner().with_map_document_encoding(policy.clone(), work).unwrap();
    assert_eq!(mode.input_bytes(&c, 65_536, &compact).unwrap(),
        65_536 + c.preparation_reserve_bytes + compact.map_document_encoding_workspace_bytes().unwrap());
    assert!(mode.input_bytes(&c, 65_536, &planner().with_document_encoding(policy).unwrap()).is_err());
    c.budget.max_kv_bytes -= 1;
    assert!(c.synthesis_cohort_requirements().is_err());
}

#[test]
fn hierarchy_outputs_cross_the_physical_team_join_boundary() {
    fn send<T: Send + 'static>() {}
    send::<Int8SummaryHierarchyCohortRun>();
    send::<HostedOutput<Int8SummaryHierarchyCohortRun>>();
    send::<HostedInt8TeamResult<Int8SummaryHierarchyCohortRun>>();
    let _ = NlpEngine::synthesize_int8_summary_hierarchical_cohorts;
    let _ = NlpEngine::synthesize_int8_summary_hierarchical_cohorts_with_threads;
}
