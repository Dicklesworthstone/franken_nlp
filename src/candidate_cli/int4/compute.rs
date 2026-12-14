//! Explicit physical team selection for complete native tasks and resident streams.
use super::*;
use crate::native_engine::strict_int4::projection::{int4_team_workspace_bytes, int4_prefill_team_workspace_bytes};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Args { threads: usize }
impl Default for Args { fn default() -> Self { Self { threads: 1 } } }
impl Args {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let threads = *matches.get_one::<usize>("compute_threads").ok_or_else(||
            clap::Error::raw(clap::error::ErrorKind::InvalidValue, "explicit compute width required"))?;
        Ok(Self { threads })
    }
    pub(super) fn threads(self) -> usize { self.threads }
    pub(super) fn admit(self, group_width: usize) -> Result<Admission, CandidateError> {
        self.admit_with_prefill(group_width, None)
    }
    /// A finite document cohort can project all live heads simultaneously even
    /// when its prompt pack is narrower. Price the largest live row rail.
    pub(super) fn admit_cohort_rows(self, group_width: usize, rows: usize)
        -> Result<Admission, CandidateError> {
        if !(1..=crate::native_engine::strict_int4::cohort::MAX_INT4_SEQUENCES).contains(&rows) {
            return Err(CandidateError::Arguments);
        }
        let workspace_bytes = if self.threads == 1 { 0 } else {
            int4_prefill_team_workspace_bytes(self.threads, group_width, rows)
                .map_err(|_| CandidateError::Arguments)?
        };
        Ok(Admission { threads: self.threads, workspace_bytes })
    }
    pub(super) fn admit_with_prefill(self, group_width: usize, prefill: Option<Int4PrefillLimits>)
        -> Result<Admission, CandidateError> {
        let workspace_bytes = if self.threads == 1 { 0 }
            else { match prefill {
                None => int4_team_workspace_bytes(self.threads, group_width),
                Some(limits) => int4_prefill_team_workspace_bytes(self.threads, group_width, limits.max_batch_rows),
            }.map_err(|_| CandidateError::Arguments)? };
        Ok(Admission { threads: self.threads, workspace_bytes })
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Admission { pub threads: usize, pub workspace_bytes: u64 }

pub(super) fn definition(command: clap::Command) -> clap::Command {
    command.arg(clap::Arg::new("compute_threads").long("compute-threads")
        .value_name("N").value_parser(clap::value_parser!(usize)).default_value("1")
        .help("Coordinator plus persistent INT4 row workers, 1..=64; 1 is serial. One team serves the complete request or supported resident batch across all documents, heads, tokens and flushes. One-shot generate/chat/classify/sentiment/judge/extract/ner/keyphrases/summarize/answer/redact, redact-document/redact-corpus/redact-job, NER/keyphrase maps and exact reducers, independent answer maps, live text streams, finite text-batch/text-corpus windows (including active-slot refill), score-batch, extraction/source streams and retained text/scored/extraction/source jobs can also use --prefill-rows. Extraction/source streams support --cohort-documents with the same persistent team, including packed prompts; worker capacity covers the larger document/prompt row count. Dependent source synthesis, hierarchies and general document populations keep their separate prompt schedules. Scored-head, chunk and hierarchy cohorts retain their separate APIs. Runtime threads are additional. Worker scratch is admitted before IO"))
}

/// The same admitted team width determines the process envelope for every
/// resident stream. There is one runtime thread beyond the compute team.
#[cfg(feature = "asupersync-runtime")]
pub(super) fn resource_config(limits: Int4Limits) -> crate::ResourceHostConfig {
    crate::ResourceHostConfig {
        runtime_preset: crate::RuntimePreset::CurrentThread, runtime_workers: 1,
        max_blocking_coordinators: 1, scoped_cpu_children_per_coordinator: limits.compute.threads - 1,
        helper_threads: 0, thread_ceiling: limits.compute.threads + 1,
        memory_ceiling_bytes: limits.memory_bytes,
        leak_response_policy: crate::LeakResponsePolicy::RecordAndEscalate,
    }
}

/// Selected physical schedule only. Semantic results and execution identities
/// do not absorb worker count, and no unobserved projection receipt is invented.
#[cfg(feature = "asupersync-runtime")]
#[derive(Serialize)]
pub(super) struct Schedule { execution: &'static str, declared_compute_threads: usize }
#[cfg(feature = "asupersync-runtime")]
impl Schedule {
    pub(super) fn for_threads(threads: usize) -> Option<Self> {
        (threads > 1).then_some(Self { execution: "int4-output-row-team-v1", declared_compute_threads: threads })
    }
}

#[cfg(feature = "asupersync-runtime")]
pub(super) fn matches(task: &Int4Task, args: &Int4Args, limits: Int4Limits)
    -> Result<bool, CandidateError> {
    let threaded_prefill = matches!(task, Int4Task::Text(_) | Int4Task::Classify(_)
        | Int4Task::Sentiment(_) | Int4Task::Judge(_) | Int4Task::Extract(_) | Int4Task::Source(..));
    Ok(limits.compute == args.compute.admit_with_prefill(args.group_width,
        if threaded_prefill { limits.prefill } else { None })?
        && (limits.compute.threads == 1
            || (matches!(task, Int4Task::Text(_) | Int4Task::Classify(_) | Int4Task::Sentiment(_)
                | Int4Task::Judge(_) | Int4Task::Extract(_) | Int4Task::Source(..))
                && (limits.prefill.is_none() || threaded_prefill) && limits.cohort.is_none())))
}

/// Keep each physical schedule's complete output owner alive while callers
/// serialize a shared semantic response. The result never becomes an unguarded
/// JSON value just to choose between serial, cohort and worker-team routes.
#[cfg(feature = "asupersync-runtime")]
pub(super) enum Completion<T> {
    Scheduled(cohort::Completion<T>),
    Team(crate::hosted::HostedInt4TeamResult<T>),
}
#[cfg(feature = "asupersync-runtime")]
impl<T> Completion<T> {
    pub fn serial(output: crate::hosted::HostedOutput<T>) -> Self {
        Self::Scheduled(cohort::Completion::Serial(output))
    }
    pub fn grouped(output: crate::hosted::HostedOutput<
        crate::native_engine::strict_int4::scoring::cohort::Int4ScoredCohort<T>>) -> Self {
        Self::Scheduled(cohort::Completion::Cohort(output))
    }
    pub fn result(&self) -> &T {
        match self { Self::Scheduled(output) => output.result(), Self::Team(output) => output.result() }
    }
    pub fn compute(&self) -> Option<&crate::hosted::Int4ComputeReceipt> {
        match self { Self::Scheduled(_) => None, Self::Team(output) => Some(output.compute()) }
    }
    pub fn cohort(&self) -> Option<cohort::Summary<'_>> {
        match self { Self::Scheduled(output) => output.summary(), Self::Team(_) => None }
    }
}

#[cfg(feature = "asupersync-runtime")]
#[derive(Serialize)]
pub(super) struct Response<'a, T: Serialize> {
    #[serde(flatten)]
    pub response: &'a T,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute: Option<&'a crate::hosted::Int4ComputeReceipt>,
}
