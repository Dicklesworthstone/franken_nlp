//! Private CLI policy for checked INT8 startup and one-request native tasks.
//! Keep causes through physical drain; expose only frozen categories, never
//! nested artifact, prompt, schema, source or filesystem diagnostic payloads.

use super::{CandidateError, DecodeCancellationKind, ErrorCode};
use crate::{
    hosted::HostedError,
    native_engine::{
        artifact_bridge::ArtifactBridgeError,
        constrained::JsonDecodeError,
        constrained_int8::Int8JsonError,
        generation::{GenerationError, quantized::Int8GenerationError},
        strict_int8::{CurrentCandidateInt8Error, StrictInt8Error},
    },
    tasks::{
        chat::{ChatError, quantized::Int8ChatError},
        extract::{ExtractError, quantized::Int8ExtractError},
        source_planning::{SourcePlanningError, quantized::Int8SourceError},
    },
};

impl From<HostedError> for CandidateError {
    fn from(error: HostedError) -> Self {
        match error {
            HostedError::Stopped { stop, task_error } => {
                // A supervised failure keeps its known root category while
                // retaining the *outer* stop that ended this invocation.
                if matches!(stop.kind, DecodeCancellationKind::FailFast | DecodeCancellationKind::LinkedExit) {
                    if let Some(error) = task_error {
                        return Self::Classified { code: Self::from(*error).code(), cancellation: Some(stop.kind) };
                    }
                }
                Self::cancelled(stop.kind)
            }
            HostedError::Join { physical_error: Some(error), .. }
                | HostedError::Scope { physical_error: Some(error), .. } => Self::from(*error),
            HostedError::Model(CurrentCandidateInt8Error::Artifact(error)) => artifact(error),
            HostedError::Model(CurrentCandidateInt8Error::Engine(error))
                | HostedError::Native(error) => native(error),
            HostedError::Model(_) | HostedError::ModelIdentity | HostedError::ResourceDomain => Self::Identity,
            HostedError::Chat(error) => chat(error),
            HostedError::Source(error) => source(error),
            HostedError::SourceMap(error) => error.cancellation()
                .map(Self::cancelled).unwrap_or(Self::Execution),
            HostedError::Int8ObjectExtractionMap(error) => error.cancellation()
                .map(Self::cancelled).unwrap_or(Self::Execution),
            HostedError::Extraction(error) => extraction(error),
            HostedError::Classification(error) => {
                use crate::tasks::classify::quantized::Int8ClassificationError as E;
                if let Some(cause) = error.cancellation() { return Self::cancelled(cause); }
                match error {
                    E::Identity => Self::Identity,
                    E::WorkBudget => Self::classified(ErrorCode::BudgetOrTimeout),
                    E::Native(error) => native(error),
                    _ => Self::Execution,
                }
            }
            HostedError::Sentiment(error) => {
                use crate::tasks::sentiment::quantized::Int8SentimentError as E;
                if let Some(cause) = error.cancellation() { return Self::cancelled(cause); }
                match error {
                    E::Identity => Self::Identity,
                    E::WorkBudget | E::OutputBudget => Self::classified(ErrorCode::BudgetOrTimeout),
                    E::Allocation => Self::Memory,
                    E::Native(error) => native(error),
                    _ => Self::Execution,
                }
            }
            HostedError::Limits(_) | HostedError::Reservation(_) | HostedError::Spawn(_)
                | HostedError::Reentrant | HostedError::MissingRuntimeContext
                | HostedError::SingleCoordinatorRequired => Self::Memory,
            // Remaining task families retain their own typed adapters.
            _ => Self::Execution,
        }
    }
}

pub(super) fn artifact(error: ArtifactBridgeError) -> CandidateError {
    match error {
        ArtifactBridgeError::Cancelled(cause) => CandidateError::cancelled(cause),
        ArtifactBridgeError::Memory { .. } => CandidateError::Memory,
        _ => CandidateError::Model,
    }
}

fn native(error: StrictInt8Error) -> CandidateError {
    match error {
        StrictInt8Error::Cancelled(cause) => CandidateError::cancelled(cause),
        StrictInt8Error::Context | StrictInt8Error::Memory | StrictInt8Error::Allocation => CandidateError::Memory,
        StrictInt8Error::Work => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        StrictInt8Error::Weights => CandidateError::Identity,
        _ => CandidateError::Execution,
    }
}

pub(super) fn chat(error: Int8ChatError) -> CandidateError {
    match error {
        Int8ChatError::Chat(error) => match error {
            ChatError::Native(error) => generation(error),
            ChatError::Identity => CandidateError::Identity,
            ChatError::Limit(_) => CandidateError::classified(ErrorCode::BudgetOrTimeout),
            ChatError::Allocation => CandidateError::Memory,
            ChatError::NoResult(_) => CandidateError::classified(ErrorCode::StructuredTaskNoResult),
            _ => CandidateError::Execution,
        },
        Int8ChatError::Native(error) => match error {
            Int8GenerationError::Generation(error) => generation(error),
            Int8GenerationError::Native(error) => native(error),
            Int8GenerationError::ModelIdentity => CandidateError::Identity,
            Int8GenerationError::WorkMismatch => CandidateError::Execution,
        },
        Int8ChatError::WorkMismatch => CandidateError::Execution,
    }
}

fn generation(error: GenerationError) -> CandidateError {
    match error {
        GenerationError::Cancelled(cause) => CandidateError::cancelled(cause),
        GenerationError::Limit(_) => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        GenerationError::Allocation => CandidateError::Memory,
        GenerationError::Identity => CandidateError::Identity,
        GenerationError::NoLegalToken => CandidateError::classified(ErrorCode::StructuredTaskNoResult),
        GenerationError::Stream => CandidateError::Output,
        _ => CandidateError::Execution,
    }
}

fn json(error: JsonDecodeError) -> CandidateError {
    use crate::grammar::mask::MaskOracleError;
    match error {
        JsonDecodeError::Cancelled(cause) => CandidateError::cancelled(cause),
        JsonDecodeError::BudgetExceeded(_)
            | JsonDecodeError::Mask(MaskOracleError::WorkBudgetExceeded { .. }) =>
            CandidateError::classified(ErrorCode::BudgetOrTimeout),
        JsonDecodeError::AllocationRefused
            | JsonDecodeError::Mask(MaskOracleError::AllocationRefused) => CandidateError::Memory,
        JsonDecodeError::NoLegalToken | JsonDecodeError::IndependentValidation =>
            CandidateError::classified(ErrorCode::StructuredTaskNoResult),
        _ => CandidateError::Execution,
    }
}

fn extract(error: ExtractError) -> CandidateError {
    match error {
        ExtractError::Decode(error) => json(error),
        ExtractError::Schema(_) => CandidateError::classified(ErrorCode::SchemaOrRecipeCompile),
        ExtractError::AllocationRefused => CandidateError::Memory,
        ExtractError::OutputBudgetExceeded => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        ExtractError::InvalidResult => CandidateError::classified(ErrorCode::StructuredTaskNoResult),
        ExtractError::Tokenizer => CandidateError::Identity,
        _ => CandidateError::Execution,
    }
}

fn extraction(error: Int8ExtractError) -> CandidateError {
    match error {
        Int8ExtractError::Extraction(error) => extract(error),
        Int8ExtractError::Identity => CandidateError::Identity,
        Int8ExtractError::Native(error) => match error {
            Int8JsonError::Decode(error) => json(error),
            Int8JsonError::Native(error) => native(error),
            Int8JsonError::ModelIdentity => CandidateError::Identity,
            Int8JsonError::WorkMismatch => CandidateError::Execution,
        },
    }
}

pub(super) fn source(error: Int8SourceError) -> CandidateError {
    match error {
        Int8SourceError::Cancelled(cause) => CandidateError::cancelled(cause),
        Int8SourceError::Extraction(error) => extraction(error),
        Int8SourceError::Planning(error) => source_planning(error),
        Int8SourceError::InvalidResult => CandidateError::classified(ErrorCode::StructuredTaskNoResult),
    }
}

fn source_planning(error: SourcePlanningError) -> CandidateError {
    use crate::tasks::{answer::AnswerError, keyphrases::KeyphraseError, ner::NerError, summarize::SummaryError};
    use SourcePlanningError as Planning;
    match error {
        Planning::Extraction(error) | Planning::Ner(NerError::Extraction(error))
            | Planning::Keyphrases(KeyphraseError::Extraction(error))
            | Planning::Summary(SummaryError::Extraction(error))
            | Planning::Answer(AnswerError::Extraction(error)) => extract(error),
        Planning::InputBudget | Planning::ContextBudget | Planning::AllocationRefused
            | Planning::Ner(NerError::AllocationRefused) | Planning::Keyphrases(KeyphraseError::AllocationRefused)
            | Planning::Summary(SummaryError::AllocationRefused)
            | Planning::Answer(AnswerError::AllocationRefused | AnswerError::InputBudgetExceeded) => CandidateError::Memory,
        Planning::OutputBudget | Planning::Ner(NerError::OutputBudgetExceeded)
            | Planning::Keyphrases(KeyphraseError::OutputBudgetExceeded)
            | Planning::Summary(SummaryError::OutputBudgetExceeded)
            | Planning::Answer(AnswerError::OutputBudgetExceeded) => CandidateError::classified(ErrorCode::BudgetOrTimeout),
        Planning::Ner(NerError::InvalidResult) | Planning::Keyphrases(KeyphraseError::InvalidResult)
            | Planning::Summary(SummaryError::InvalidResult)
            | Planning::Answer(AnswerError::InvalidResult) => CandidateError::classified(ErrorCode::StructuredTaskNoResult),
        Planning::Ner(NerError::InvalidOptions | NerError::UnknownType)
            | Planning::Keyphrases(KeyphraseError::InvalidOptions)
            | Planning::Summary(SummaryError::InvalidOptions) | Planning::Answer(AnswerError::InvalidOptions) =>
            CandidateError::Arguments,
        Planning::Answer(AnswerError::MissingPassages | AnswerError::InvalidInput) => CandidateError::Input,
        _ => CandidateError::Execution,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stopped(cause: DecodeCancellationKind, error: Option<HostedError>) -> HostedError {
        HostedError::Stopped { stop: crate::hosted::RunStop { kind: cause,
            runtime_reason: None, runtime_checkpoint_error: None }, task_error: error.map(Box::new) }
    }

    #[test]
    fn every_original_cause_survives_host_model_text_and_source_layers() {
        use DecodeCancellationKind::*;
        for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
            RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
            let original = CandidateError::cancelled(cause);
            for error in [stopped(cause, None),
                HostedError::Native(StrictInt8Error::Cancelled(cause)),
                HostedError::Classification(crate::tasks::classify::quantized::Int8ClassificationError::Native(
                    StrictInt8Error::Cancelled(cause))),
                HostedError::Sentiment(crate::tasks::sentiment::quantized::Int8SentimentError::Cancelled(cause)),
                HostedError::Model(CurrentCandidateInt8Error::Engine(StrictInt8Error::Cancelled(cause))),
                HostedError::Model(CurrentCandidateInt8Error::Artifact(ArtifactBridgeError::Cancelled(cause))),
                HostedError::Chat(Int8ChatError::Native(Int8GenerationError::Generation(GenerationError::Cancelled(cause)))),
                HostedError::Chat(Int8ChatError::Chat(ChatError::Native(GenerationError::Cancelled(cause)))),
                HostedError::Source(Int8SourceError::Extraction(Int8ExtractError::Native(
                    Int8JsonError::Decode(JsonDecodeError::Cancelled(cause))))),
                HostedError::SourceMap(Int8SourceError::Cancelled(cause).into()),
                HostedError::Int8ObjectExtractionMap(
                    crate::batch::extract::quantized::long::object::Int8ObjectExtractionMapError::Map(
                        Int8SourceError::Cancelled(cause).into())),
                HostedError::Int8ObjectExtractionMap(
                    crate::batch::extract::quantized::long::object::Int8ObjectExtractionMapError::Reconciliation(
                        crate::tasks::extract::object_reconcile::RootObjectError::Cancelled(cause))),
                HostedError::Source(Int8SourceError::Planning(SourcePlanningError::Summary(
                    crate::tasks::summarize::SummaryError::Extraction(ExtractError::Decode(JsonDecodeError::Cancelled(cause))))))] {
                let classified = CandidateError::from(error);
                assert_eq!(classified, original);
                assert_eq!(classified.cancellation(), Some(cause));
            }
        }
    }

    #[test]
    fn supervised_stop_preserves_known_root_category_and_its_outer_cause() {
        for cause in [DecodeCancellationKind::FailFast, DecodeCancellationKind::LinkedExit] {
            for (error, expected) in [
                (HostedError::ModelIdentity, ErrorCode::ArtifactIntegrityOrFormatOrVersion),
                (HostedError::Classification(crate::tasks::classify::quantized::Int8ClassificationError::WorkBudget), ErrorCode::BudgetOrTimeout),
                (HostedError::Sentiment(crate::tasks::sentiment::quantized::Int8SentimentError::Allocation), ErrorCode::AdmissionOrResourceLimit),
                (HostedError::Native(StrictInt8Error::Memory), ErrorCode::AdmissionOrResourceLimit),
                (HostedError::Native(StrictInt8Error::Work), ErrorCode::BudgetOrTimeout),
                (HostedError::Chat(Int8ChatError::Chat(ChatError::NoResult("private-detail"))), ErrorCode::StructuredTaskNoResult),
            ] {
                let failure = CandidateError::from(stopped(cause, Some(error)));
                assert_eq!(failure.code(), expected);
                assert_eq!(failure.cancellation(), Some(cause));
                let mut diagnostic = Vec::new(); failure.write_diagnostic(&mut diagnostic).unwrap();
                assert!(!String::from_utf8(diagnostic).unwrap().contains("private-detail"));
            }
        }
        for cause in [DecodeCancellationKind::User, DecodeCancellationKind::CostBudget, DecodeCancellationKind::RaceLost] {
            let failure = CandidateError::from(stopped(cause, Some(HostedError::ModelIdentity)));
            assert_eq!(failure, CandidateError::cancelled(cause));
        }
    }

    #[test]
    fn nested_physical_scope_failures_do_not_relabel_original_cancellation() {
        use DecodeCancellationKind::*;
        for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast,
            RaceLost, ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
            for depth in 1..=3 {
                let mut error = HostedError::Native(StrictInt8Error::Cancelled(cause));
                for _ in 0..depth {
                    error = HostedError::Scope {
                        source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 },
                        physical_error: Some(Box::new(error)),
                    };
                }
                assert_eq!(CandidateError::from(error), CandidateError::cancelled(cause));
            }
        }
        let error = HostedError::Scope {
            source: asupersync::cx::ScopedCpuError::WorkerCapExceeded { cap: 1 }, physical_error: None };
        assert_eq!(CandidateError::from(error).code(), ErrorCode::Generic);
    }

    #[test]
    fn expected_refusals_keep_distinct_codes_and_private_payloads_do_not_escape() {
        for (error, expected) in [
            (HostedError::Native(StrictInt8Error::Work), ErrorCode::BudgetOrTimeout),
            (HostedError::Native(StrictInt8Error::Context), ErrorCode::AdmissionOrResourceLimit),
            (HostedError::Model(CurrentCandidateInt8Error::Artifact(ArtifactBridgeError::Memory {
                subject: "private-artifact-name", observed: 2, limit: 1 })), ErrorCode::AdmissionOrResourceLimit),
            (HostedError::Source(Int8SourceError::Planning(SourcePlanningError::Summary(
                crate::tasks::summarize::SummaryError::OutputBudgetExceeded))), ErrorCode::BudgetOrTimeout),
            (HostedError::Source(Int8SourceError::Extraction(Int8ExtractError::Native(
                Int8JsonError::Decode(JsonDecodeError::NoLegalToken)))), ErrorCode::StructuredTaskNoResult),
            (HostedError::Extraction(Int8ExtractError::Extraction(ExtractError::Schema(
                crate::grammar::schema::SchemaError::UnsupportedKeyword {
                    pointer: "private-property".to_owned(), keyword: "private-keyword".to_owned() }))),
                ErrorCode::SchemaOrRecipeCompile),
            (HostedError::Chat(Int8ChatError::Native(Int8GenerationError::ModelIdentity)), ErrorCode::ArtifactIntegrityOrFormatOrVersion),
            (HostedError::Chat(Int8ChatError::Chat(ChatError::Limit("private-prompt"))), ErrorCode::BudgetOrTimeout),
            (HostedError::Panicked, ErrorCode::Generic),
            (HostedError::CompletionMissing, ErrorCode::Generic),
        ] {
            let failure = CandidateError::from(error);
            assert_eq!(failure.code(), expected);
            let mut diagnostic = Vec::new(); failure.write_diagnostic(&mut diagnostic).unwrap();
            let diagnostic = String::from_utf8(diagnostic).unwrap();
            assert!(!diagnostic.contains("private-"));
            assert!(!diagnostic.contains("cancelled"));
        }
    }
}
