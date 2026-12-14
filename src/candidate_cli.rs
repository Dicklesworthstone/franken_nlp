//! Explicit local-candidate inference, separate from release/catalog activation.
//!
//! Nothing here selects a model implicitly, downloads data, executes tools, or
//! upgrades the candidate loader's evidence grade. The ordinary hosted runtime
//! owns model/compute admission. CLI preparation is separately charged before
//! input, metadata, tokenizer or output staging allocations.

#![cfg_attr(not(feature = "asupersync-runtime"), allow(dead_code))]

use std::{io::{self, Read, Write}, path::PathBuf, process::ExitCode};
use clap::{Args, FromArgMatches};
use serde::Serialize;
use crate::{canonjson, error::ErrorCode,
    native_engine::{generation::{GenerationLimits, GenerationOptions, GenerationSampling},
        decode::DecodeCancellationKind,
        strict_int8::Int8MemoryRequirement},
    tasks::chat::{ChatMessage, ChatRole}};

#[cfg(feature = "asupersync-runtime")]
mod runtime;
#[cfg(feature = "asupersync-runtime")]
mod failure;
#[cfg(test)]
mod tests;
mod generation_policy;
mod input_encoding;
mod compute;
mod text_batch;
mod text_samples;
mod source;
mod recipes;
mod batch;
mod scored;
mod sampled_sentiment;
mod question_corpus;
mod summary_corpus;
mod source_document_corpus;
mod sentiment_map;
mod classify_map;
mod scored_batch;
mod scored_cohort;
mod finite_records;
mod structured_cohort;
mod scored_documents;
mod extract;
mod semantic;
mod source_semantic;
mod jobs;
mod map;
mod judge;
mod faithfulness_map;
mod redact;
mod resolve;
mod stream;
mod int4;

const MIB: u64 = 1024 * 1024;
const MAX_INPUT_BYTES: usize = 1024 * 1024;
const MAX_CONTENT_BYTES: usize = 1024 * 1024;
const SAMPLER_BYTES: u64 = 32 * MIB;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Task { Generate, Chat }

#[derive(Args)]
pub(crate) struct CandidateArgs {
    /// UTF-8 prompt (generate) or JSON message array (chat); '-' reads stdin.
    #[arg(default_value = "-")]
    input: PathBuf,
    /// Explicit local current-candidate INT8 .fnlpq; never an active catalog.
    #[arg(long, value_name = "FILE")]
    model: PathBuf,
    /// Process memory-ledger ceiling, in MiB (not an operating-system RSS cap).
    #[arg(long, value_name = "MIB")]
    memory_mib: u64,
    /// Admitted native context, including the complete prompt and generation.
    #[arg(long, default_value_t = 2048)]
    context_tokens: usize,
    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,
    /// Generated content-byte ceiling; serialized result staging is additional.
    #[arg(long, default_value_t = 65_536)]
    max_output_bytes: usize,
    /// Input-byte ceiling, checked while reading, including transcript JSON.
    #[arg(long, default_value_t = 65_536)]
    max_input_bytes: usize,
    /// Maximum resident native weight payload admitted during streaming load.
    #[arg(long, default_value_t = 6144)]
    max_weight_mib: u64,
    /// Modeled input/tokenizer/planner/serialization reserve; no RSS guarantee.
    #[arg(long, default_value_t = 256)]
    preparation_mib: u64,
    /// Cooperative wall-time budget including input, preparation and loading.
    /// Blocking reads are not preempted; expiration is checked between stages.
    #[arg(long, default_value_t = 3600)]
    timeout_seconds: u64,
    /// Maximum native-execution checkpoints, separate from loader checkpoints.
    #[arg(long, default_value_t = 1_000_000_000)]
    max_checkpoints: u64,
    /// Replay seed as a decimal u64 or 64 lowercase hexadecimal digits; absent means greedy decoding.
    #[arg(long, value_name = "U64_OR_HEX")]
    seed: Option<String>,
    #[arg(long, requires = "seed")]
    temperature_milli: Option<u32>,
    #[arg(long, requires = "seed")]
    top_k: Option<usize>,
    #[arg(long, requires = "seed")]
    top_p_ppm: Option<u32>,
    /// Include raw full-vocabulary log-probabilities, not confidence scores.
    #[arg(long)]
    logprobs: bool,
    #[command(flatten)]
    policy: generation_policy::GenerationPolicyArgs,
    /// Parsed only by text routes that explicitly expose this policy. Other
    /// consumers of the shared arguments retain byte-fallback admission.
    #[arg(skip)]
    input_encoding: input_encoding::InputEncodingArgs,
    /// Supported text routes explicitly expose the physical row team.
    #[arg(skip)]
    compute: compute::Args,
}

pub(crate) enum CandidateCommand {
    Text { task: Task, args: CandidateArgs },
    TextSamples { task: Task, args: CandidateArgs, samples: text_samples::Args },
    SourceInt4(int4::Int4Command),
    TextBatch(text_batch::TextBatchCommand),
    TextJob(jobs::generation::TextJobCommand),
    Source(source::SourceCommand),
    Scored(scored::ScoredCommand),
    SampledSentiment(sampled_sentiment::SampledSentimentCommand),
    SampledSentimentMap(sampled_sentiment::map::SampledSentimentMapCommand),
    SampledSentimentBatch(sampled_sentiment::corpus::Command),
    SampledSentimentCorpus(sampled_sentiment::map::corpus::Command),
    SampledSentimentDocumentJob(sampled_sentiment::map::job::JobCommand),
    SampledSentimentJob(sampled_sentiment::job::JobCommand),
    QuestionCorpus(question_corpus::QuestionCorpusCommand),
    QuestionDocumentJob(jobs::question_document::QuestionDocumentJobCommand),
    SummaryCorpus(summary_corpus::SummaryCorpusCommand),
    SourceDocumentCorpus(source_document_corpus::SourceDocumentCorpusCommand),
    SummaryDocumentJob(jobs::summary_document::SummaryDocumentJobCommand),
    SentimentMap(sentiment_map::SentimentMapCommand),
    ClassifyMap(classify_map::ClassifyMapCommand),
    Extract(extract::ExtractCommand),
    SemanticExtract(semantic::SemanticCommand),
    SemanticObjectDocument(semantic::document::SemanticObjectDocumentCommand),
    SemanticObjectDocumentBatch(semantic::document::corpus::BatchCommand),
    SemanticObjectDocumentJob(semantic::document::jobs::JobCommand),
    SourceSemantic(source_semantic::SourceSemanticCommand),
    SummarySemanticDocument(source_semantic::document::SummarySemanticDocumentCommand),
    QuestionSemanticDocument(source_semantic::question::QuestionSemanticDocumentCommand),
    SourceSemanticDocumentCorpus(source_semantic::document_corpus::Command),
    SourceSemanticDocumentJob(source_semantic::document_jobs::JobCommand),
    SourceSemanticBatch(source_semantic::corpus::BatchCommand),
    SourceSemanticJob(source_semantic::jobs::JobCommand),
    SemanticBatch(semantic::corpus::BatchCommand),
    SemanticJob(semantic::jobs::JobCommand),
    Map(map::MapCommand),
    Judge(judge::JudgeCommand),
    FaithfulnessMap(faithfulness_map::FaithfulnessMapCommand),
    FaithfulnessCorpus(faithfulness_map::corpus::FaithfulnessCorpusCommand),
    Redact(redact::RedactCommand),
    Resolve(resolve::ResolveCommand),
    ResolveCorpus(resolve::corpus::ResolveCorpusCommand),
    Batch(batch::BatchCommand),
    ScoreBatch(scored_batch::ScoreBatchCommand),
    ScoreCohort(scored_cohort::ScoreCohortCommand),
    StructuredCohort(structured_cohort::StructuredCohortCommand),
    DocumentCorpus(scored_documents::DocumentCorpusCommand),
    Job(jobs::JobCommand),
    ScoreJob(jobs::scored::ScoreJobCommand),
    Stream(stream::StreamCommand),
}

pub(crate) fn definition() -> clap::Command {
    clap::Command::new("candidate")
        .about("Explicit non-certified local inference (requires asupersync-runtime)")
        .long_about("Execute an explicitly selected local current-candidate INT8 artifact, or use source-int4 to convert a pinned local source in memory. This is not release activation, publisher authentication, numerical qualification or a production certification. No network, automatic download, thinking mode or tool execution is available. Single requests emit a completed JSON object; batch emits ordered candidate-framed NDJSON, not token events. The explicit stream generate/chat route emits provisional token NDJSON with a required final completion frame.")
        .subcommand_required(true)
        .subcommand(int4::definition())
        .subcommands(source::definitions())
        .subcommands(scored::definitions())
        .subcommand(sampled_sentiment::definition())
        .subcommand(sampled_sentiment::map::definition())
        .subcommand(sampled_sentiment::corpus::definition())
        .subcommand(sampled_sentiment::map::corpus::definition())
        .subcommand(sampled_sentiment::map::job::definition())
        .subcommand(sampled_sentiment::job::definition())
        .subcommand(question_corpus::definition())
        .subcommand(jobs::question_document::definition())
        .subcommand(summary_corpus::definition())
        .subcommands(source_document_corpus::definitions())
        .subcommand(jobs::summary_document::definition())
        .subcommand(sentiment_map::definition())
        .subcommand(classify_map::definition())
        .subcommand(batch::definition())
        .subcommand(scored_batch::definition())
        .subcommand(scored_cohort::definition())
        .subcommand(structured_cohort::definition())
        .subcommands(scored_documents::definitions())
        .subcommand(extract::definition())
        .subcommand(semantic::one_off_definition())
        .subcommand(semantic::document::definition())
        .subcommand(semantic::document::corpus::definition())
        .subcommand(semantic::document::jobs::definition())
        .subcommands(source_semantic::definitions())
        .subcommand(source_semantic::document::definition())
        .subcommand(source_semantic::question::definition())
        .subcommands(source_semantic::document_corpus::definitions())
        .subcommands(source_semantic::document_jobs::definitions())
        .subcommands(source_semantic::corpus::definitions())
        .subcommands(source_semantic::jobs::definitions())
        .subcommand(semantic::corpus::definition())
        .subcommand(semantic::jobs::definition())
        .subcommand(jobs::definition())
        .subcommand(jobs::scored::definition())
        .subcommand(map::definition())
        .subcommand(judge::definition())
        .subcommand(faithfulness_map::definition())
        .subcommand(faithfulness_map::corpus::definition())
        .subcommand(redact::definition())
        .subcommand(resolve::definition())
        .subcommand(resolve::corpus::definition())
        .subcommand(stream::definition())
        .subcommand(text_batch::definition())
        .subcommand(jobs::generation::definition())
        .subcommand(text_samples::definition(generation_policy::sampling(compute::definition(input_encoding::definition(CandidateArgs::augment_args(clap::Command::new("generate")
            .about("Generate from a bounded UTF-8 prompt using the pinned chat template")))))))
        .subcommand(text_samples::definition(generation_policy::sampling(compute::definition(input_encoding::definition(CandidateArgs::augment_args(clap::Command::new("chat")
            .about("Complete a bounded JSON array of system/user/assistant messages")))))))
}

impl CandidateCommand {
    pub(crate) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let (name, matches) = matches.subcommand().ok_or_else(||
            clap::Error::raw(clap::error::ErrorKind::MissingSubcommand, "candidate task required"))?;
        if name == "source-int4" {
            return int4::Int4Command::from_matches(matches).map(Self::SourceInt4);
        }
        if name == "text-job" {
            return jobs::generation::TextJobCommand::from_matches(matches).map(Self::TextJob);
        }
        if name == "text-batch" {
            return text_batch::TextBatchCommand::from_matches(matches).map(Self::TextBatch);
        }
        if name == "stream" {
            return stream::StreamCommand::from_matches(matches).map(Self::Stream);
        }
        if name == "resolve" {
            return resolve::ResolveCommand::from_matches(matches).map(Self::Resolve);
        }
        if name == "resolve-corpus" {
            return resolve::corpus::ResolveCorpusCommand::from_matches(matches).map(Self::ResolveCorpus);
        }
        if name == "redact" {
            return redact::RedactCommand::from_matches(matches).map(Self::Redact);
        }
        if name == "faithfulness-map" {
            return faithfulness_map::FaithfulnessMapCommand::from_matches(matches).map(Self::FaithfulnessMap);
        }
        if name == "faithfulness-corpus" {
            return faithfulness_map::corpus::FaithfulnessCorpusCommand::from_matches(matches)
                .map(Self::FaithfulnessCorpus);
        }
        if name == "judge" {
            return judge::JudgeCommand::from_matches(matches).map(Self::Judge);
        }
        if name == "sentiment-map" {
            return sentiment_map::SentimentMapCommand::from_matches(matches).map(Self::SentimentMap);
        }
        if name == "sentiment-sampled-job" {
            return sampled_sentiment::job::JobCommand::from_matches(matches).map(Self::SampledSentimentJob);
        }
        if name == "summarize-corpus" {
            return summary_corpus::SummaryCorpusCommand::from_matches(matches).map(Self::SummaryCorpus);
        }
        if name == "summarize-job" {
            return jobs::summary_document::SummaryDocumentJobCommand::from_matches(matches).map(Self::SummaryDocumentJob);
        }
        if name == "answer-corpus" {
            return question_corpus::QuestionCorpusCommand::from_matches(matches).map(Self::QuestionCorpus);
        }
        if name == "answer-job" {
            return jobs::question_document::QuestionDocumentJobCommand::from_matches(matches).map(Self::QuestionDocumentJob);
        }
        if name == "sentiment-sampled-corpus" {
            return sampled_sentiment::map::corpus::Command::from_matches(matches).map(Self::SampledSentimentCorpus);
        }
        if name == "sentiment-sampled-document-job" {
            return sampled_sentiment::map::job::JobCommand::from_matches(matches).map(Self::SampledSentimentDocumentJob);
        }
        if name == "sentiment-sampled-batch" {
            return sampled_sentiment::corpus::Command::from_matches(matches).map(Self::SampledSentimentBatch);
        }
        if name == "sentiment-sampled" {
            return sampled_sentiment::SampledSentimentCommand::from_matches(matches).map(Self::SampledSentiment);
        }
        if name == "sentiment-sampled-map" {
            return sampled_sentiment::map::SampledSentimentMapCommand::from_matches(matches)
                .map(Self::SampledSentimentMap);
        }
        if name == "map" {
            return map::MapCommand::from_matches(matches).map(Self::Map);
        }
        if name == "classify-map" {
            return classify_map::ClassifyMapCommand::from_matches(matches).map(Self::ClassifyMap);
        }
        if name == "score-job" {
            return jobs::scored::ScoreJobCommand::from_matches(matches).map(Self::ScoreJob);
        }
        if name == "job" {
            return jobs::JobCommand::from_matches(matches).map(Self::Job);
        }
        if matches!(name, "classify-corpus" | "sentiment-corpus") {
            return scored_documents::DocumentCorpusCommand::from_matches(name, matches).map(Self::DocumentCorpus);
        }
        if matches!(name, "ner-corpus" | "keyphrases-corpus") {
            return source_document_corpus::SourceDocumentCorpusCommand::from_matches(name, matches)
                .map(Self::SourceDocumentCorpus);
        }
        if name == "score-cohort" {
            return scored_cohort::ScoreCohortCommand::from_matches(matches).map(Self::ScoreCohort);
        }
        if name == "structured-cohort" {
            return structured_cohort::StructuredCohortCommand::from_matches(matches).map(Self::StructuredCohort);
        }
        if name == "score-batch" {
            return scored_batch::ScoreBatchCommand::from_matches(matches).map(Self::ScoreBatch);
        }
        if name == "extract-semantic-job" {
            return semantic::jobs::JobCommand::from_matches(matches).map(Self::SemanticJob);
        }
        if name == "extract-semantic-batch" {
            return semantic::corpus::BatchCommand::from_matches(matches).map(Self::SemanticBatch);
        }
        if name == "extract-semantic" {
            return semantic::SemanticCommand::from_matches(matches).map(Self::SemanticExtract);
        }
        if name == "extract-semantic-map" {
            return semantic::document::SemanticObjectDocumentCommand::from_matches(matches)
                .map(Self::SemanticObjectDocument);
        }
        if name == "extract-semantic-map-batch" {
            return semantic::document::corpus::BatchCommand::from_matches(matches)
                .map(Self::SemanticObjectDocumentBatch);
        }
        if name == "extract-semantic-map-job" {
            return semantic::document::jobs::JobCommand::from_matches(matches)
                .map(Self::SemanticObjectDocumentJob);
        }
        if matches!(name, "summarize-semantic" | "answer-semantic") {
            return source_semantic::SourceSemanticCommand::from_matches(name, matches).map(Self::SourceSemantic);
        }
        if name == "summarize-semantic-map" {
            return source_semantic::document::SummarySemanticDocumentCommand::from_matches(matches)
                .map(Self::SummarySemanticDocument);
        }
        if name == "answer-semantic-map" {
            return source_semantic::question::QuestionSemanticDocumentCommand::from_matches(matches)
                .map(Self::QuestionSemanticDocument);
        }
        if matches!(name, "summarize-semantic-map-corpus" | "answer-semantic-map-corpus") {
            return source_semantic::document_corpus::Command::from_matches(name, matches).map(Self::SourceSemanticDocumentCorpus);
        }
        if matches!(name, "summarize-semantic-map-job" | "answer-semantic-map-job") {
            return source_semantic::document_jobs::JobCommand::from_matches(name, matches).map(Self::SourceSemanticDocumentJob);
        }
        if matches!(name, "summarize-semantic-batch" | "answer-semantic-batch") {
            return source_semantic::corpus::BatchCommand::from_matches(name, matches).map(Self::SourceSemanticBatch);
        }
        if matches!(name, "summarize-semantic-job" | "answer-semantic-job") {
            return source_semantic::jobs::JobCommand::from_matches(name, matches).map(Self::SourceSemanticJob);
        }
        if name == "extract" {
            return extract::ExtractCommand::from_matches(matches).map(Self::Extract);
        }
        if name == "batch" {
            return batch::BatchCommand::from_matches(matches).map(Self::Batch);
        }
        if let Some(kind) = source::Kind::named(name) {
            return source::SourceCommand::from_matches(kind, matches).map(Self::Source);
        }
        if let Some(kind) = scored::Kind::named(name) {
            return scored::ScoredCommand::from_matches(kind, matches).map(Self::Scored);
        }
        let task = match name {
            "generate" => Task::Generate,
            "chat" => Task::Chat,
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "candidate task refused")),
        };
        let args = CandidateArgs::from_text_matches(matches)?;
        Ok(match text_samples::Args::from_matches(matches)? {
            Some(samples) => Self::TextSamples { task, args, samples },
            None => Self::Text { task, args },
        })
    }

    /// Called BEFORE the root dispatcher acquires any stdio locks. Batch
    /// transfers owned handles into the one hosted blocking invocation.
    pub(crate) fn run_stdio(self) -> ExitCode {
        match self {
            Self::SourceInt4(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::Batch(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SampledSentimentBatch(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SampledSentimentCorpus(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SampledSentimentDocumentJob(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::SampledSentimentJob(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::QuestionCorpus(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::QuestionDocumentJob(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::SummaryCorpus(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SourceDocumentCorpus(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SummaryDocumentJob(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::ScoreBatch(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::DocumentCorpus(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::FaithfulnessCorpus(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SemanticBatch(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SemanticObjectDocumentBatch(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SemanticObjectDocumentJob(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::ResolveCorpus(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SourceSemanticBatch(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SourceSemanticDocumentCorpus(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::SourceSemanticDocumentJob(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::SourceSemanticJob(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::SemanticJob(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::Job(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::ScoreJob(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::TextJob(command) => command.run_owned(io::stdin(), &mut io::stdout(), &mut io::stderr()),
            Self::Stream(command) => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            Self::Redact(command) if command.corpus.ndjson => command.run_owned(io::stdin(), io::stdout(), &mut io::stderr()),
            other => other.run(&mut io::stdin(), &mut io::stdout(), &mut io::stderr()),
        }
    }

    pub(crate) fn run(self, input: &mut impl Read, output: &mut impl Write,
        diagnostics: &mut impl Write) -> ExitCode {
        // This command carries typed native cancellation and resource failures
        // through publication; do not collapse them to the legacy error enum.
        let other = match self {
            Self::SampledSentiment(command) => return command.run(input, output, diagnostics),
            Self::SampledSentimentMap(command) => return command.run(input, output, diagnostics),
            other => other,
        };
        let result = other.execute(input, output);
        match result {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                // No nested parser, IO, artifact, runtime or model diagnostic
                // may echo paths, argv values, prompts or generated content.
                let _ = error.write_diagnostic(diagnostics);
                error.exit_code()
            }
        }
    }

    fn execute(self, input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
        let (task, args) = match self {
            Self::TextSamples { task, args, samples } => return text_samples::execute(task, args, samples, input, output),
            Self::SourceInt4(command) => return command.execute(input, output),
            Self::TextBatch(command) => return command.execute(input, output),
            Self::Source(command) => return command.execute(input, output),
            Self::Scored(command) => return command.execute(input, output),
            Self::ScoreCohort(command) => return command.execute(input, output),
            Self::StructuredCohort(command) => return command.execute(input, output),
            Self::SentimentMap(command) => return command.execute(input, output),
            Self::ClassifyMap(command) => return command.execute(input, output),
            Self::Extract(command) => return command.execute(input, output),
            Self::SemanticExtract(command) => return command.execute(input, output),
            Self::SemanticObjectDocument(command) => return command.execute(input, output),
            Self::SourceSemantic(command) => return command.execute(input, output),
            Self::SummarySemanticDocument(command) => return command.execute(input, output),
            Self::QuestionSemanticDocument(command) => return command.execute(input, output),
            Self::Map(command) => return command.execute(input, output),
            Self::Judge(command) => return command.execute(input, output),
            Self::FaithfulnessMap(command) => return command.execute(input, output),
            Self::Redact(command) => return command.execute(input, output),
            Self::Resolve(command) => return command.execute(input, output),
            // The executable uses the typed command route in run above.
            Self::SampledSentiment(_) | Self::SampledSentimentMap(_) => return Err(CandidateError::Arguments),
            // A borrowed stream cannot outlive the hosted blocking closure.
            // The executable dispatcher always takes run_stdio for owned IO.
            Self::Batch(_) | Self::SampledSentimentBatch(_) | Self::SampledSentimentCorpus(_)
                | Self::SampledSentimentDocumentJob(_) | Self::ScoreBatch(_) | Self::DocumentCorpus(_) | Self::FaithfulnessCorpus(_)
                | Self::SemanticBatch(_) | Self::SemanticObjectDocumentBatch(_) | Self::SemanticObjectDocumentJob(_) | Self::ResolveCorpus(_)
                | Self::SourceSemanticBatch(_) | Self::SourceSemanticDocumentCorpus(_) | Self::SourceSemanticDocumentJob(_) | Self::SourceSemanticJob(_)
                | Self::SemanticJob(_) | Self::QuestionCorpus(_) | Self::QuestionDocumentJob(_)
                | Self::SummaryCorpus(_) | Self::SummaryDocumentJob(_) | Self::SourceDocumentCorpus(_)
                | Self::Job(_) | Self::ScoreJob(_) | Self::TextJob(_) | Self::SampledSentimentJob(_) | Self::Stream(_) => return Err(CandidateError::Arguments),
            Self::Text { task, args } => (task, args),
        };
        let limits = args.validate()?;
        #[cfg(feature = "asupersync-runtime")]
        { runtime::execute(task, args, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        {
            let _ = (task, limits, input, output);
            // Feature refusal is BEFORE opening even the input or model path.
            Err(CandidateError::Unavailable)
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Limits {
    memory_bytes: u64,
    weight_bytes: u64,
    preparation_bytes: u64,
    result_bytes: usize,
    max_prompt_tokens: usize,
    kv_bytes: u64,
    compute: compute::Admission,
}

impl CandidateArgs {
    fn from_text_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let mut args = Self::from_arg_matches(matches)?;
        args.input_encoding = input_encoding::InputEncodingArgs::from_matches(matches)?;
        args.compute = compute::Args::from_matches(matches)?;
        Ok(args)
    }

    fn input_encoding_policy(&self, limits: Limits)
        -> Result<crate::tokenizer::untrusted::UntrustedEncoding, CandidateError> {
        self.input_encoding.policy(self.max_input_bytes, limits.max_prompt_tokens)
    }

    fn validate(&self) -> Result<Limits, CandidateError> {
        if self.max_input_bytes == 0 || self.max_input_bytes > MAX_INPUT_BYTES
            || self.max_output_bytes == 0 || self.max_output_bytes > MAX_CONTENT_BYTES
            || self.max_new_tokens == 0 || self.max_new_tokens > 1024
            || self.max_new_tokens > self.context_tokens
            || self.timeout_seconds == 0 || self.timeout_seconds > 86_400
            || self.max_checkpoints < 2 || self.max_checkpoints > 1_000_000_000_000
            || self.model.as_os_str().is_empty() || self.input.as_os_str().is_empty()
        { return Err(CandidateError::Arguments); }
        let memory = Int8MemoryRequirement::for_context(self.context_tokens)
            .map_err(|_| CandidateError::Arguments)?;
        let mib = |value: u64| value.checked_mul(MIB).filter(|&bytes| bytes != 0)
            .ok_or(CandidateError::Arguments);
        let memory_bytes = mib(self.memory_mib)?;
        let weight_bytes = mib(self.max_weight_mib)?;
        let preparation_bytes = mib(self.preparation_mib)?;
        // Covers worst-case JSON escaping, token/score vectors and fixed task
        // metadata. The bounded writer also enforces this cap during delivery.
        let result_bytes = self.max_output_bytes.checked_mul(8)
            .and_then(|bytes| bytes.checked_add(self.max_new_tokens.checked_mul(64)?))
            .and_then(|bytes| bytes.checked_add(65_536)).ok_or(CandidateError::Arguments)?;
        let max_prompt_tokens = self.context_tokens - self.max_new_tokens + 1;
        // One transient encoder workspace covers the complete request or
        // transcript. Its policy is validated before any input/model IO and
        // its allocations remain covered by the session's preparation lease.
        let encoding_bytes = self.input_encoding.workspace_bytes(self.max_input_bytes, max_prompt_tokens)?;
        let preparation_floor = (128 * MIB + self.max_input_bytes as u64 * 32
            + (result_bytes as u64 + 4096) * 2).checked_add(encoding_bytes)
            .ok_or(CandidateError::Arguments)?;
        if preparation_bytes < preparation_floor || preparation_bytes > memory_bytes
            || weight_bytes > memory_bytes { return Err(CandidateError::Arguments); }
        let compute = self.compute.admit_prefill(self.policy.prefill()?)?;
        let limits = Limits { memory_bytes, weight_bytes, preparation_bytes, result_bytes,
            max_prompt_tokens, kv_bytes: memory.kv_bytes, compute };
        compute::check_memory(self, limits, memory)?;
        self.options(166_101)?.validate(self.generation_limits(limits))
            .map_err(|_| CandidateError::Arguments)?;
        Ok(limits)
    }

    fn generation_limits(&self, limits: Limits) -> GenerationLimits {
        GenerationLimits { max_prompt_tokens: limits.max_prompt_tokens,
            max_new_tokens: self.max_new_tokens, max_output_bytes: self.max_output_bytes,
            max_sampler_bytes: SAMPLER_BYTES }
    }

    fn options(&self, eos: u32) -> Result<GenerationOptions, CandidateError> {
        let mut options = GenerationOptions::greedy(self.max_new_tokens, self.max_output_bytes, eos);
        self.policy.apply(&mut options)?;
        options.capture_logprobs = self.logprobs;
        options.sampling = match &self.seed {
            Some(seed) => GenerationSampling::Seeded { effective_seed: parse_seed(seed)?,
                temperature_milli: self.temperature_milli.unwrap_or(1000), top_k: self.top_k,
                top_p_ppm: self.top_p_ppm.unwrap_or(1_000_000) },
            None => {
                if self.temperature_milli.is_some() || self.top_k.is_some() || self.top_p_ppm.is_some() {
                    return Err(CandidateError::Arguments);
                }
                GenerationSampling::Greedy
            }
        };
        Ok(options)
    }
}

fn parse_seed(value: &str) -> Result<[u8; 32], CandidateError> {
    crate::native_engine::sampler::Seed256::parse_cli(value)
        .map(|seed| *seed.as_bytes()).map_err(|_| CandidateError::Arguments)
}

fn parse_model_digest(value: &str) -> Result<[u8; 32], CandidateError> {
    if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return Err(CandidateError::Arguments);
    }
    let mut seed = [0_u8; 32];
    for (index, byte) in seed.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .map_err(|_| CandidateError::Arguments)?;
    }
    Ok(seed)
}

/// Read at most cap+1 bytes, including on a pipe with no metadata. This never
/// reads the rest of an oversized stream just to discover its final length.
fn read_input(input: &mut impl Read, cap: usize) -> Result<String, CandidateError> {
    let size = cap.checked_add(1).ok_or(CandidateError::Input)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|_| CandidateError::Memory)?;
    input.take(size as u64).read_to_end(&mut bytes).map_err(|_| CandidateError::Input)?;
    if bytes.len() > cap { return Err(CandidateError::Input); }
    String::from_utf8(bytes).map_err(|_| CandidateError::Input)
}

fn parse_messages(input: &str, cap: usize) -> Result<Vec<ChatMessage>, CandidateError> {
    let value = canonjson::parse_str_with_limits(input, canonjson::ParseLimits {
        max_depth: 4, max_string_bytes: cap,
    }).map_err(|_| CandidateError::Input)?;
    let values = value.as_array().ok_or(CandidateError::Input)?;
    if values.is_empty() || values.len() > 128 { return Err(CandidateError::Input); }
    let messages: Vec<ChatMessage> = serde_json::from_value(value).map_err(|_| CandidateError::Input)?;
    if messages.last().is_none_or(|message| message.role != ChatRole::User)
        || messages.iter().enumerate().any(|(index, message)| index != 0 && message.role == ChatRole::System)
    { return Err(CandidateError::Input); }
    Ok(messages)
}

/// A complete response is staged before its first stdout write. The caller
/// retains the hosted output guard through write AND flush. A broken pipe can
/// still truncate transport bytes; it is always an error, never task success.
fn publish<T: Serialize>(value: &T, cap: usize, output: &mut impl Write) -> Result<(), CandidateError> {
    publish_checked(value, cap, output, &|| Ok(()))
}

/// Publish a complete response only while the caller's original run control
/// remains valid. Check before staging, after serialization but before the
/// first external byte, and after write/flush before reporting success.
/// Blocking IO is cooperative: an expired write cannot retract bytes already
/// delivered, but it must never return successful command completion.
/// A terminal caller refusal also wins over a coincident staging or delivery
/// failure; those errors must not hide the original run control's decision.
fn publish_checked<T: Serialize>(value: &T, cap: usize, output: &mut impl Write,
    check: &impl Fn() -> Result<(), CandidateError>) -> Result<(), CandidateError> {
    check()?;
    let staged: Result<BoundedOutput, CandidateError> = (|| {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(cap).map_err(|_| CandidateError::Memory)?;
        let mut stage = BoundedOutput { bytes, cap };
        serde_json::to_writer(&mut stage, value).map_err(|_| CandidateError::Output)?;
        stage.write_all(b"\n").map_err(|_| CandidateError::Output)?;
        Ok(stage)
    })();
    check()?;
    let stage = staged?;
    let delivered = output.write_all(&stage.bytes).and_then(|()| output.flush())
        .map_err(|_| CandidateError::Output);
    check()?;
    delivered
}
struct BoundedOutput { bytes: Vec<u8>, cap: usize }
impl Write for BoundedOutput {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let next = self.bytes.len().checked_add(bytes.len())
            .filter(|&next| next <= self.cap)
            .ok_or_else(|| io::Error::other("candidate output limit"))?;
        self.bytes.try_reserve_exact(next - self.bytes.len())
            .map_err(|_| io::Error::other("candidate output allocation"))?;
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CandidateError {
    Arguments,
    #[cfg(not(feature = "asupersync-runtime"))]
    Unavailable,
    Input, Memory, Runtime, Model, Identity, Planning, Timeout, Execution, Output, Batch,
    /// Retains the original terminal cause after native workers and their
    /// runtime wrappers have drained. No private error payload is retained.
    Classified { code: ErrorCode, cancellation: Option<DecodeCancellationKind> },
}
impl CandidateError {
    fn message(self) -> &'static str {
        match self {
            Self::Arguments => "invalid or inconsistent finite limits/options",
            #[cfg(not(feature = "asupersync-runtime"))]
            Self::Unavailable => "this build requires the asupersync-runtime feature for candidate inference",
            Self::Input => "input refused: check byte limits, UTF-8 and the selected task input/options contract",
            Self::Memory => "process preparation memory admission failed",
            Self::Runtime => "process runtime initialization refused",
            Self::Model => "explicit local current-candidate model loading refused",
            Self::Identity => "candidate model identity changed or is incompatible",
            Self::Planning => "prompt, schema or task contract refused",
            Self::Timeout => "cooperative request deadline expired; successful completion not confirmed",
            Self::Execution => "native execution failed; successful completion not confirmed",
            Self::Output => "completed result could not be delivered",
            Self::Batch => "corpus stopped or contains failed records; earlier completed frames may exist",
            Self::Classified { code, .. } => match code {
                ErrorCode::Usage => "invalid or inconsistent task options",
                ErrorCode::ModelNotFound => "explicit local candidate model was not found",
                ErrorCode::InputDecodeOrParse => "input decoding or parsing failed",
                ErrorCode::BudgetOrTimeout => "execution allowance exhausted; successful completion not confirmed",
                ErrorCode::Cancelled => "execution cancelled; successful completion not confirmed",
                ErrorCode::ArtifactIntegrityOrFormatOrVersion => "candidate model or execution identity refused",
                ErrorCode::SchemaOrRecipeCompile => "schema or task recipe compilation refused",
                ErrorCode::AdmissionOrResourceLimit => "execution admission or resource limit refused",
                ErrorCode::StructuredTaskNoResult => "structured task could not produce a valid result",
                ErrorCode::Generic | ErrorCode::Ok => "native task or runtime invariant failed",
            },
        }
    }
    fn code(self) -> ErrorCode {
        match self {
            Self::Arguments | Self::Planning => ErrorCode::Usage,
            Self::Input => ErrorCode::InputDecodeOrParse,
            Self::Memory => ErrorCode::AdmissionOrResourceLimit,
            Self::Model | Self::Identity => ErrorCode::ArtifactIntegrityOrFormatOrVersion,
            Self::Timeout => ErrorCode::BudgetOrTimeout,
            Self::Classified { code: ErrorCode::Ok, .. } => ErrorCode::Generic,
            Self::Classified { code, .. } => code,
            _ => ErrorCode::Generic,
        }
    }
    fn exit_code(self) -> ExitCode { self.code().as_process_exit() }
    fn classified(code: ErrorCode) -> Self {
        Self::Classified { code: if code == ErrorCode::Ok { ErrorCode::Generic } else { code }, cancellation: None }
    }
    fn cancelled(cause: DecodeCancellationKind) -> Self {
        let code = crate::error::Cancellation::new(Self::boundary_kind(cause)).exit_code();
        Self::Classified { code, cancellation: Some(cause) }
    }
    fn cancellation(self) -> Option<DecodeCancellationKind> {
        match self { Self::Classified { cancellation, .. } => cancellation,
            Self::Timeout => Some(DecodeCancellationKind::Deadline), _ => None }
    }
    fn boundary_kind(cause: DecodeCancellationKind) -> crate::error::CancellationKind {
        use crate::error::CancellationKind as Boundary;
        match cause {
            DecodeCancellationKind::User => Boundary::User,
            DecodeCancellationKind::Timeout => Boundary::Timeout,
            DecodeCancellationKind::Deadline => Boundary::Deadline,
            DecodeCancellationKind::PollQuota => Boundary::PollQuota,
            DecodeCancellationKind::CostBudget => Boundary::CostBudget,
            DecodeCancellationKind::FailFast => Boundary::FailFast,
            DecodeCancellationKind::RaceLost => Boundary::RaceLost,
            DecodeCancellationKind::ParentCancelled => Boundary::ParentCancelled,
            DecodeCancellationKind::ResourceUnavailable => Boundary::ResourceUnavailable,
            DecodeCancellationKind::Shutdown => Boundary::Shutdown,
            DecodeCancellationKind::LinkedExit => Boundary::LinkedExit,
        }
    }
    fn write_diagnostic(self, output: &mut impl Write) -> io::Result<()> {
        write!(output, "fnlp candidate: {}; exit_code={}", self.message(), self.code().as_u8())?;
        if let Some(cause) = self.cancellation() {
            write!(output, " cancellation={}", Self::boundary_kind(cause).as_str())?;
            if cause == DecodeCancellationKind::RaceLost {
                write!(output, " invariant_failure=race_lost_root crashpack_required=true")?;
            }
        }
        writeln!(output)
    }
}
