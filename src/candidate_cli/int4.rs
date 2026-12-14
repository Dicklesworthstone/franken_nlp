//! Explicit source-candidate INT4 tasks. Never an INT8 artifact alias.
use super::*;
use crate::native_engine::{int4::PackedInt4Kernel, simd::Int8KernelKind,
    strict_int4::{Int4MemoryRequirement, Int4ModelLoadRequirement, prefill::Int4PrefillLimits,
        weights::snapshot::{Int4SnapshotBudget, Int4SnapshotPin, Int4SnapshotRequirements}}};

mod classify;
mod classify_map;
mod classify_document_job;
mod sentiment;
mod sampled_sentiment;
mod sentiment_map;
mod judge;
mod faithfulness_map;
mod scored_batch;
mod scored_job;
mod resolve;
mod redact;
mod extract;
mod semantic;
mod extract_batch;
pub(in crate::candidate_cli) mod extract_job;
mod extract_map;
mod extract_document_job;
mod source;
mod source_semantic;
mod source_batch;
mod source_job;
mod source_map;
mod document_job;
mod prefill;
mod cohort;
mod compute;
mod batch;
mod text_job;
mod stream;
#[cfg(feature = "asupersync-runtime")]
mod runtime;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod snapshot_tests;

const ALLOCATOR_BYTES: u64 = 64 * MIB;
const CLEANUP_BYTES: u64 = 65_536;

#[derive(Args, Clone)]
struct Int4Args {
    /// UTF-8 prompt or JSON message array; '-' reads stdin.
    #[arg(default_value = "-")]
    input: PathBuf,
    /// Explicit pinned local HF source directory, not a .fnlpq artifact.
    #[arg(long, value_name = "DIR", required_unless_present = "snapshot", conflicts_with = "snapshot")]
    source_dir: Option<PathBuf>,
    /// Pinned ten-file conversion-source manifest, independently checked by the loader.
    #[arg(long, value_name = "FILE", required_unless_present = "snapshot", conflicts_with = "snapshot")]
    source_manifest: Option<PathBuf>,
    /// Reload a local candidate snapshot instead of reading or converting sources.
    #[arg(long, value_name = "FILE", requires = "expected_model_sha256",
        conflicts_with_all = ["source_dir", "source_manifest", "save_snapshot"])]
    snapshot: Option<PathBuf>,
    /// Independent model-content pin from a trusted conversion; never read from the snapshot itself.
    #[arg(long, value_name = "HEX", requires = "snapshot")]
    expected_model_sha256: Option<String>,
    /// Save the converted model to a NEW local snapshot. Never overwrites an existing path.
    /// A saved file remains if the later task fails; partial files are also preserved on error.
    #[arg(long, value_name = "NEW_FILE", conflicts_with = "snapshot")]
    save_snapshot: Option<PathBuf>,
    /// Process memory-ledger ceiling in MiB; not an operating-system RSS cap.
    #[arg(long, value_name = "MIB")]
    memory_mib: u64,
    /// Contiguous group width; the exact partition enters model identity and work.
    #[arg(long, default_value_t = 128)]
    group_width: usize,
    /// Exact integer kernel ID, hardware checked before IO. Unsupported requests never fall back.
    /// Examples: s_scalar_i32, x3b_avx2_widened_i16, x2_avx_vnni, a2_dotprod.
    #[arg(long, value_name = "ID", default_value_t = Int8KernelKind::Scalar)]
    kernel: Int8KernelKind,
    #[arg(long, default_value_t = 2048)]
    context_tokens: usize,
    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = 65_536)]
    max_input_bytes: usize,
    /// Generated text bytes; complete JSON/result staging is additionally admitted.
    #[arg(long, default_value_t = 65_536)]
    max_output_bytes: usize,
    /// Maximum complete weight-plus-load/save-scratch payload, not per tensor.
    #[arg(long, default_value_t = 6144)]
    max_load_mib: u64,
    /// Source-conversion metadata/hash allowance, at least 128 MiB; not reserved for snapshot reload.
    #[arg(long, default_value_t = 128)]
    source_preparation_mib: u64,
    /// Input, pinned tokenizer, task planning and publication staging allowance.
    #[arg(long, default_value_t = 256)]
    preparation_mib: u64,
    /// Cooperative total deadline, including reads, source verification and conversion.
    /// Blocking IO is not preempted; the remaining budget is checked between stages.
    #[arg(long, default_value_t = 3600)]
    timeout_seconds: u64,
    /// Source verification/conversion checkpoints, separate from persistence and execution.
    #[arg(long, default_value_t = 1_000_000_000)]
    load_checkpoints: u64,
    /// Checkpoints for the single snapshot save OR reload stage; never replenishes execution.
    #[arg(long, default_value_t = 1_000_000_000)]
    snapshot_checkpoints: u64,
    #[arg(long, default_value_t = 1_000_000_000)]
    max_checkpoints: u64,
    /// Replay seed as a decimal u64 or 64 lowercase hexadecimal digits; absent means greedy.
    #[arg(long, value_name = "U64_OR_HEX")]
    seed: Option<String>,
    #[arg(long, requires = "seed")]
    temperature_milli: Option<u32>,
    #[arg(long, requires = "seed")]
    top_k: Option<usize>,
    #[arg(long, requires = "seed")]
    top_p_ppm: Option<u32>,
    #[arg(long)]
    logprobs: bool,
    #[command(flatten)]
    policy: generation_policy::GenerationPolicyArgs,
    /// Populated only by explicit request parsers supporting this policy.
    #[arg(skip)]
    input_encoding: input_encoding::InputEncodingArgs,
    /// Supplied by the classify/classify-map CLI when the input is plain document text.
    #[arg(skip)]
    inline_labels: Option<scored::inline_labels::InlineLabels>,
    /// Compiled once under the one-shot preparation reservation.
    #[arg(skip)]
    recipe: Option<PathBuf>,
    /// Parsed only by routes owning a complete request or resident batch team.
    #[arg(skip)]
    compute: compute::Args,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Int4Task {
    Text(Task), Classify(classify::ScoringArgs), Extract(extract::ExtractionArgs),
    ClassifyMap(classify_map::MapArgs),
    ClassifyCorpus(classify_map::corpus::CorpusArgs),
    Stream(Task, stream::StreamArgs),
    Semantic(semantic::SemanticArgs),
    SemanticObjectMap(semantic::document::SemanticObjectArgs),
    SemanticObjectCorpus(semantic::document::corpus::CorpusArgs),
    SemanticObjectDocumentJob,
    SemanticBatch(semantic::corpus::BatchArgs),
    SemanticJob,
    Sentiment(sentiment::SentimentArgs),
    SampledSentiment(sampled_sentiment::SampledArgs),
    SampledSentimentMap(sampled_sentiment::map::MapArgs),
    SampledSentimentCorpus(sampled_sentiment::map::corpus::CorpusArgs),
    SampledSentimentBatch(sampled_sentiment::corpus::BatchArgs),
    SampledSentimentJob,
    SampledSentimentDocumentJob,
    SentimentMap(sentiment_map::MapArgs),
    SentimentCorpus(sentiment_map::corpus::CorpusArgs),
    Judge(judge::JudgeArgs),
    FaithfulnessMap(faithfulness_map::MapArgs),
    FaithfulnessCorpus(faithfulness_map::corpus::CorpusArgs),
    ScoredBatch(scored_batch::BatchArgs),
    Resolve(resolve::ResolveArgs),
    ResolveCorpus(resolve::corpus::CorpusArgs),
    Redact(redact::RedactArgs),
    RedactDocument(redact::long::DocumentArgs),
    RedactCorpus(redact::long::corpus::CorpusArgs),
    Source(crate::candidate_cli::source::Kind, source::SourceArgs),
    SourceSemantic(crate::candidate_cli::source::Kind, source_semantic::SemanticSourceArgs),
    SourceSemanticDocument(source_semantic::document::DocumentArgs),
    SourceSemanticDocumentCorpus(source_semantic::document::corpus::CorpusArgs),
    SourceSemanticDocumentJob,
    SourceSemanticBatch(source_semantic::corpus::BatchArgs),
    SourceSemanticJob,
    SourceBatch(source_batch::BatchArgs),
    SourceMap(source_map::MapArgs),
    SourceCorpus(source_map::documents::CorpusArgs),
    AnswerCorpus(source_map::corpus::CorpusArgs),
    ExtractBatch(extract_batch::BatchArgs),
    ExtractMap(extract_map::MapArgs),
    ObjectMap(extract_map::object::ObjectMapArgs),
    ExtractCorpus(extract_map::corpus::CorpusArgs),
    TextJob,
    ExtractJob,
    ExtractDocumentJob,
    ScoredJob,
    ClassificationDocumentJob,
    SentimentDocumentJob,
    FaithfulnessDocumentJob,
    QuestionDocumentJob,
    SourceJob,
    DocumentJob,
    RedactJob,
}
#[derive(Clone, Copy)]
enum Int4BatchCommand { Fixed(batch::BatchArgs), Corpus(batch::corpus::CorpusArgs) }
impl Int4BatchCommand {
    fn task(self) -> Task {
        match self { Self::Fixed(args) => args.task(), Self::Corpus(args) => args.task() }
    }
    fn execute(self, args: Int4Args, input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
        match self { Self::Fixed(batch) => batch.execute(args, input, output),
            Self::Corpus(corpus) => corpus.execute(args, input, output) }
    }
}
enum Int4JobCommand {
    Generation(text_job::JobCommand),
    Extraction(extract_job::JobCommand),
    Semantic(semantic::jobs::JobCommand),
    SemanticObjectDocument(semantic::document::jobs::JobCommand),
    SourceSemantic(source_semantic::jobs::JobCommand),
    SourceSemanticDocument(source_semantic::document::jobs::JobCommand),
    ExtractionDocument(extract_document_job::JobCommand),
    Scored(scored_job::JobCommand),
    ClassificationDocument(classify_document_job::JobCommand),
    SentimentDocument(sentiment_map::job::JobCommand),
    SampledSentiment(sampled_sentiment::job::JobCommand),
    SampledSentimentDocument(sampled_sentiment::map::job::JobCommand),
    FaithfulnessDocument(faithfulness_map::job::JobCommand),
    QuestionDocument(source_map::corpus::job::JobCommand),
    Source(source_job::JobCommand),
    Document(document_job::JobCommand),
    Redaction(redact::long::jobs::JobCommand),
}
pub(super) struct Int4Command {
    task: Int4Task, args: Int4Args, batch: Option<Int4BatchCommand>,
    job: Option<Int4JobCommand>,
}

pub(super) fn definition() -> clap::Command {
    let task = |name: &'static str, about: &'static str| generation_policy::sampling(
        Int4Args::augment_args(clap::Command::new(name).about(about)))
        .mut_arg("prefill_rows", |arg| arg.help("Explicit grouped-INT4 layer-major prompt execution, 1..=64 rows; extra workspace is process-admitted"));
    clap::Command::new("source-int4")
        .about("Run candidate INT4 tasks from pinned sources or a digest-pinned local snapshot")
        .long_about("Non-certified grouped INT4 candidate inference on the existing resource host. Select --source-dir plus --source-manifest, optionally with --save-snapshot NEW_FILE, or select --snapshot FILE plus an independent --expected-model-sha256. Always requires --memory-mib. Sequential native execution defaults to scalar; --kernel explicitly selects an existing hardware-checked integer leaf. Text tasks and one-off classify, sentiment, judge, extract, ner, keyphrases, summarize, answer and redact can opt in to bounded layer-major prompt execution with --prefill-rows. Independent extraction/source streams and retained jobs, retained text-job generate/chat, finite score-batch and score-job populations, and sampled sentiment also support explicit prompt schedules. Complete ner-map/keyphrases-map, exact cited summarize-map and independent answer-map can combine bounded prompt rows with persistent workers. redact-document, redact-corpus and redact-job support the same composition across detection and edited-source verification. Dependent source synthesis, hierarchy, chunk cohorts, general source corpora and complete-document jobs keep their separate prompt schedules. stream generate/chat emits bounded provisional token NDJSON and requires a final run_complete after native drain. text-batch runs one finite NDJSON cohort and emits one completed aggregate JSON object. text-corpus processes bounded windows with one resident model and cumulative budgets, emitting completed-window NDJSON with a required corpus_complete footer. extract-batch streams documents under one shared schema through one resident model and engine. ner, keyphrases, summarize and answer preserve their source-task semantics; their -batch commands run ordered typed source-task NDJSON. Every ordered batch requires run_complete plus exit 0 for whole-run success. ner-map and keyphrases-map process every chunk of a complete document with original-coordinate evidence; summarize-map produces a deterministic exact cited bullet union. sentiment-map scores every original source chunk with complete independent dimension distributions and explicit scalar-weighted aggregation, optionally using real chunk cohorts. sentiment-sampled-map generates every chunk's independent score/explanation bundle and reports explicit ordinal-paired scalar-weighted document replicates. classify-map retains every chunk's exact classification scores and reports a separate scalar-weighted exclusive or independent multi-label mixture. All map commands preflight the complete document and publish one completed result. extract-job start/resume retains ordered extraction results in an explicit protected spool. ner-job, keyphrases-job, summarize-job and answer-job provide the same opt-in durable start/resume contract for source tasks. sentiment-sampled-job start/resume retains every independent score/explanation bundle under the original private seed and exact sampler recipe, with lifetime native/mask work and optional retained-input replay. redact-job start/resume retains complete-document edits under one authenticated detector, action and key scope, with metadata-only stdout. Resume authenticates the complete original population, exact task configuration, model/group identity and immutable lifetime limits. No automatic selection, fallback, download, active catalog, thinking mode or tools. Snapshots are local candidate storage, not canonical FNLPQ or release activation. Other routes publish completed task or corpus results.")
        .after_long_help("Complete-document classification defaults to serial execution. classify-map --cohort-chunks N processes complete independent chunks together; requested chunks times actual heads must be at most 64 (one head for exclusive mode, one per label for multi_label). Physical cohort statistics remain separate from the semantic output. classify-corpus applies the complete-document map to ordered NDJSON with one resident model. Its explicit --cohort-chunks schedule shares native layers within each document; --max-labels bounds every default and replacement and can reduce admitted cohort memory. sentiment-corpus provides complete-document affect distributions and their scalar-weighted aggregate on the same ordered resident stream pattern; --max-axes bounds defaults and replacements, and --cohort-chunks shares layers within each document. Both corpus routes keep all five work ceilings across the entire run without renewal at chunk cohorts or flushes. source-corpus ner/keyphrases/summarize/answer applies the existing complete-document source pipelines to a live resident stream with fixed options and, for answer, one fixed question file. It includes exact reducers, explicit neural synthesis and hierarchies, and independent discovery/hierarchy cohort schedules. ner-corpus, keyphrases-corpus and summarize-corpus are short forms. Require run_complete plus exit 0.")
        .subcommand_required(true)
        .subcommand(compute::definition(input_encoding::definition(task("generate", "Generate from a bounded UTF-8 prompt using the pinned template"))))
        .subcommand(compute::definition(input_encoding::definition(task("chat", "Complete a bounded JSON system/user/assistant transcript"))))
        .subcommand(stream::definition())
        .subcommand(scored::inline_labels::definition(compute::definition(input_encoding::definition(classify::prefill_definition(classify::definition()))))
            .arg(recipes::argument().conflicts_with("labels")))
        .subcommand(scored::inline_labels::definition(classify_map::threaded_definition()))
        .subcommand(classify_map::corpus::definition())
        .subcommand(compute::definition(input_encoding::definition(sentiment::definition())))
        .subcommand(compute::definition(input_encoding::definition(sampled_sentiment::definition())))
        .subcommand(sampled_sentiment::map::definition())
        .subcommand(sampled_sentiment::map::corpus::definition())
        .subcommand(sampled_sentiment::map::job::definition())
        .subcommand(compute::definition(input_encoding::definition(sampled_sentiment::corpus::definition())))
        .subcommand(sampled_sentiment::job::definition())
        .subcommand(sentiment_map::threaded_definition())
        .subcommand(sentiment_map::corpus::definition())
        .subcommand(sentiment_map::job::definition())
        .subcommand(compute::definition(judge::definition()))
        .subcommand(faithfulness_map::one_off_definition())
        .subcommand(faithfulness_map::corpus::definition())
        .subcommand(faithfulness_map::job::definition())
        .subcommand(compute::definition(scored_batch::definition()))
        .subcommand(scored_job::definition())
        .subcommand(classify_document_job::definition())
        .subcommand(document_job::definition())
        .subcommand(resolve::definition())
        .subcommand(resolve::corpus::definition())
        .subcommand(input_encoding::definition(redact::one_off_definition()))
        .subcommand(compute::definition(redact::long::definition()))
        .subcommand(redact::long::corpus::definition())
        .subcommand(redact::long::jobs::definition())
        .subcommand(compute::definition(input_encoding::definition(prefill::definition(extract::one_off_definition()))))
        .subcommand(prefill::definition(semantic::one_off_definition()))
        .subcommand(semantic::document::definition())
        .subcommand(semantic::document::corpus::definition())
        .subcommand(semantic::document::jobs::definition())
        .subcommand(semantic::corpus::definition())
        .subcommand(semantic::jobs::definition())
        .subcommands(source_semantic::definitions().into_iter().map(prefill::definition))
        .subcommands(source_semantic::document::definitions())
        .subcommands(source_semantic::document::corpus::definitions())
        .subcommands(source_semantic::document::jobs::definitions())
        .subcommands(source_semantic::corpus::definitions().into_iter().map(prefill::definition))
        .subcommands(source_semantic::jobs::definitions())
        .subcommand(compute::definition(extract_batch::definition()))
        .subcommand(extract_job::definition())
        .subcommand(extract_map::threaded_definition())
        .subcommand(extract_map::object::definition())
        .subcommand(extract_map::corpus::definition())
        .subcommand(extract_document_job::definition())
        .subcommands(source::one_off_definitions().into_iter().map(prefill::definition).map(compute::definition))
        .subcommands(source_batch::definitions().into_iter().map(compute::definition))
        .subcommands(source_job::definitions())
        .subcommands(source_map::definitions())
        .subcommand(source_map::documents::definition())
        .subcommands(source_map::documents::definitions())
        .subcommand(source_map::corpus::definition())
        .subcommand(source_map::corpus::job::definition())
        .subcommand(batch::definition())
        .subcommand(batch::corpus::definition())
        .subcommand(text_job::definition())
}
impl Int4Command {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Self, clap::Error> {
        let (name, matches) = matches.subcommand().ok_or_else(||
            clap::Error::raw(clap::error::ErrorKind::MissingSubcommand, "source-int4 task required"))?;
        if name == "stream" {
            let (task, options, args) = stream::from_matches(matches)?;
            return Ok(Self { task: Int4Task::Stream(task, options), args, batch: None, job: None });
        }
        if name == "source-corpus" {
            let (name, matches) = matches.subcommand().ok_or_else(||
                clap::Error::raw(clap::error::ErrorKind::MissingSubcommand, "source corpus task required"))?;
            let kind = crate::candidate_cli::source::Kind::named(name).ok_or_else(||
                clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source corpus task refused"))?;
            let mut args = Int4Args::from_arg_matches(matches)?;
            args.input_encoding = input_encoding::InputEncodingArgs::from_matches(matches)?;
            args.compute = compute::Args::from_matches(matches)?;
            return Ok(Self { task: Int4Task::SourceCorpus(source_map::documents::CorpusArgs::from_matches(kind, matches)?),
                args, batch: None, job: None });
        }
        if name == "text-job" {
            let (job, args) = text_job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::TextJob, args, batch: None, job: Some(Int4JobCommand::Generation(job)) });
        }
        if name == "redact-job" {
            let (job, args) = redact::long::jobs::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::RedactJob, args, batch: None, job: Some(Int4JobCommand::Redaction(job)) });
        }
        if name == "extract-job" {
            let (job, args) = extract_job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::ExtractJob, args, batch: None, job: Some(Int4JobCommand::Extraction(job)) });
        }
        if name == "extract-semantic-job" {
            let (job, args) = semantic::jobs::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::SemanticJob, args, batch: None,
                job: Some(Int4JobCommand::Semantic(job)) });
        }
        if name == "extract-semantic-document-job" {
            let (job, args) = semantic::document::jobs::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::SemanticObjectDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::SemanticObjectDocument(job)) });
        }
        if matches!(name, "summarize-semantic-map-job" | "answer-semantic-map-job") {
            let kind = crate::candidate_cli::source::Kind::named(name.trim_end_matches("-semantic-map-job"))
                .ok_or_else(|| clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand,
                    "semantic source document job task refused"))?;
            let (job, args) = source_semantic::document::jobs::JobCommand::from_matches(kind, matches)?;
            return Ok(Self { task: Int4Task::SourceSemanticDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::SourceSemanticDocument(job)) });
        }
        if matches!(name, "summarize-semantic-job" | "answer-semantic-job") {
            let kind = crate::candidate_cli::source::Kind::named(name.trim_end_matches("-semantic-job"))
                .ok_or_else(|| clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand,
                    "semantic source job task refused"))?;
            let (job, args) = source_semantic::jobs::JobCommand::from_matches(kind, matches)?;
            return Ok(Self { task: Int4Task::SourceSemanticJob, args, batch: None,
                job: Some(Int4JobCommand::SourceSemantic(job)) });
        }
        if name == "extract-document-job" {
            let (job, args) = extract_document_job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::ExtractDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::ExtractionDocument(job)) });
        }
        if name == "score-job" {
            let (job, args) = scored_job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::ScoredJob, args, batch: None, job: Some(Int4JobCommand::Scored(job)) });
        }
        if name == "classify-document-job" {
            let (job, args) = classify_document_job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::ClassificationDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::ClassificationDocument(job)) });
        }
        if name == "sentiment-document-job" {
            let (job, args) = sentiment_map::job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::SentimentDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::SentimentDocument(job)) });
        }
        if name == "sentiment-sampled-job" {
            let (job, args) = sampled_sentiment::job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::SampledSentimentJob, args, batch: None,
                job: Some(Int4JobCommand::SampledSentiment(job)) });
        }
        if name == "sentiment-sampled-document-job" {
            let (job, args) = sampled_sentiment::map::job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::SampledSentimentDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::SampledSentimentDocument(job)) });
        }
        if name == "faithfulness-document-job" {
            let (job, args) = faithfulness_map::job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::FaithfulnessDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::FaithfulnessDocument(job)) });
        }
        if name == "answer-document-job" {
            let (job, args) = source_map::corpus::job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::QuestionDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::QuestionDocument(job)) });
        }
        if name == "document-job" {
            let (job, args) = document_job::JobCommand::from_matches(matches)?;
            return Ok(Self { task: Int4Task::DocumentJob, args, batch: None, job: Some(Int4JobCommand::Document(job)) });
        }
        if matches!(name, "ner-job" | "keyphrases-job" | "summarize-job" | "answer-job") {
            let kind = crate::candidate_cli::source::Kind::named(name.trim_end_matches("-job"))
                .ok_or_else(|| clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source job task refused"))?;
            let (job, args) = source_job::JobCommand::from_matches(kind, matches)?;
            return Ok(Self { task: Int4Task::SourceJob, args, batch: None, job: Some(Int4JobCommand::Source(job)) });
        }
        let batch = match name {
            "text-batch" => Some(Int4BatchCommand::Fixed(batch::BatchArgs::from_arg_matches(matches)?)),
            "text-corpus" => Some(Int4BatchCommand::Corpus(batch::corpus::CorpusArgs::from_arg_matches(matches)?)),
            _ => None,
        };
        if let Some(batch) = batch {
            let mut args = Int4Args::from_arg_matches(matches)?;
            args.input_encoding = input_encoding::InputEncodingArgs::from_matches(matches)?;
            args.compute = compute::Args::from_matches(matches)?;
            return Ok(Self { task: Int4Task::Text(batch.task()), args, batch: Some(batch), job: None });
        }
        let task = match name {
            "generate" => Int4Task::Text(Task::Generate),
            "chat" => Int4Task::Text(Task::Chat),
            "classify" => Int4Task::Classify(classify::ScoringArgs::from_matches_with_prefill(matches)?),
            "classify-map" => Int4Task::ClassifyMap(classify_map::MapArgs::from_matches(matches)?),
            "classify-corpus" => Int4Task::ClassifyCorpus(classify_map::corpus::CorpusArgs::from_matches(matches)?),
            "sentiment" => Int4Task::Sentiment(sentiment::SentimentArgs::from_matches(matches)?),
            "sentiment-sampled" => Int4Task::SampledSentiment(sampled_sentiment::SampledArgs::from_matches(matches)?),
            "sentiment-sampled-map" => Int4Task::SampledSentimentMap(sampled_sentiment::map::MapArgs::from_matches(matches)?),
            "sentiment-sampled-corpus" => Int4Task::SampledSentimentCorpus(sampled_sentiment::map::corpus::CorpusArgs::from_matches(matches)?),
            "sentiment-sampled-batch" => Int4Task::SampledSentimentBatch(sampled_sentiment::corpus::BatchArgs::from_matches(matches)?),
            "sentiment-map" => Int4Task::SentimentMap(sentiment_map::MapArgs::from_matches(matches)?),
            "sentiment-corpus" => Int4Task::SentimentCorpus(sentiment_map::corpus::CorpusArgs::from_matches(matches)?),
            "judge" => Int4Task::Judge(judge::JudgeArgs::from_matches(matches)?),
            "faithfulness-map" => Int4Task::FaithfulnessMap(faithfulness_map::MapArgs::from_matches(matches)?),
            "faithfulness-corpus" => Int4Task::FaithfulnessCorpus(faithfulness_map::corpus::CorpusArgs::from_matches(matches)?),
            "score-batch" => Int4Task::ScoredBatch(scored_batch::BatchArgs::from_matches(matches)?),
            "resolve" => Int4Task::Resolve(resolve::ResolveArgs::from_matches(matches)?),
            "resolve-corpus" => Int4Task::ResolveCorpus(resolve::corpus::CorpusArgs::from_matches(matches)?),
            "redact" => Int4Task::Redact(redact::RedactArgs::from_matches_with_prefill(matches)?),
            "redact-document" => Int4Task::RedactDocument(redact::long::DocumentArgs::from_matches(matches)?),
            "redact-corpus" => Int4Task::RedactCorpus(redact::long::corpus::CorpusArgs::from_matches(matches)?),
            "extract" => Int4Task::Extract(extract::ExtractionArgs::from_matches_with_prefill(matches)?),
            "extract-semantic" => Int4Task::Semantic(semantic::SemanticArgs::from_matches_with_prefill(matches)?),
            "extract-semantic-map" => Int4Task::SemanticObjectMap(semantic::document::SemanticObjectArgs::from_matches(matches)?),
            "extract-semantic-document-corpus" => Int4Task::SemanticObjectCorpus(semantic::document::corpus::CorpusArgs::from_matches(matches)?),
            "extract-semantic-batch" => Int4Task::SemanticBatch(semantic::corpus::BatchArgs::from_matches(matches)?),
            "summarize-semantic" | "answer-semantic" => Int4Task::SourceSemantic(
                crate::candidate_cli::source::Kind::named(name.trim_end_matches("-semantic")).ok_or_else(||
                    clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source semantic task refused"))?,
                source_semantic::SemanticSourceArgs::from_matches_with_prefill(matches)?),
            "summarize-semantic-map" | "answer-semantic-map" => Int4Task::SourceSemanticDocument(
                source_semantic::document::DocumentArgs::from_matches(
                    crate::candidate_cli::source::Kind::named(name.trim_end_matches("-semantic-map")).ok_or_else(||
                        clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source semantic document task refused"))?,
                    matches)?),
            "summarize-semantic-map-corpus" | "answer-semantic-map-corpus" => Int4Task::SourceSemanticDocumentCorpus(
                source_semantic::document::corpus::CorpusArgs::from_matches(
                    crate::candidate_cli::source::Kind::named(name.trim_end_matches("-semantic-map-corpus")).ok_or_else(||
                        clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source semantic document corpus refused"))?,
                    matches)?),
            "summarize-semantic-batch" | "answer-semantic-batch" => Int4Task::SourceSemanticBatch(
                source_semantic::corpus::BatchArgs::from_matches(
                    crate::candidate_cli::source::Kind::named(name.trim_end_matches("-semantic-batch")).ok_or_else(||
                        clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source semantic batch task refused"))?,
                    matches)?),
            "extract-batch" => Int4Task::ExtractBatch(extract_batch::BatchArgs::from_matches(matches)?),
            "extract-map" => Int4Task::ExtractMap(extract_map::MapArgs::from_matches(matches)?),
            "extract-object-map" => Int4Task::ObjectMap(extract_map::object::ObjectMapArgs::from_matches(matches)?),
            "extract-corpus" => Int4Task::ExtractCorpus(extract_map::corpus::CorpusArgs::from_matches(matches)?),
            "answer-corpus" => Int4Task::AnswerCorpus(source_map::corpus::CorpusArgs::from_matches(matches)?),
            "ner" | "keyphrases" | "summarize" | "answer" => Int4Task::Source(
                crate::candidate_cli::source::Kind::named(name).ok_or_else(||
                    clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source task refused"))?,
                source::SourceArgs::from_matches_with_prefill(matches)?),
            "ner-map" | "keyphrases-map" | "summarize-map" | "answer-map" => {
                let kind = crate::candidate_cli::source::Kind::named(name.trim_end_matches("-map"))
                    .ok_or_else(|| clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source map task refused"))?;
                Int4Task::SourceMap(source_map::MapArgs::from_matches(kind, matches)?)
            }
            "ner-corpus" | "keyphrases-corpus" | "summarize-corpus" => {
                let kind = crate::candidate_cli::source::Kind::named(name.trim_end_matches("-corpus"))
                    .ok_or_else(|| clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source corpus task refused"))?;
                Int4Task::SourceCorpus(source_map::documents::CorpusArgs::from_matches(kind, matches)?)
            }
            "ner-batch" | "keyphrases-batch" | "summarize-batch" | "answer-batch" => {
                let kind = crate::candidate_cli::source::Kind::named(name.trim_end_matches("-batch"))
                    .ok_or_else(|| clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source batch task refused"))?;
                Int4Task::SourceBatch(source_batch::BatchArgs::from_matches(kind, matches)?)
            }
            _ => return Err(clap::Error::raw(clap::error::ErrorKind::InvalidSubcommand, "source-int4 task refused")),
        };
        let mut args = Int4Args::from_arg_matches(matches)?;
        if matches!(name, "classify" | "ner" | "keyphrases" | "summarize" | "answer") {
            args.recipe = matches.get_one::<PathBuf>("recipe").cloned();
        }
        if matches!(name, "classify" | "classify-map") {
            args.inline_labels = scored::inline_labels::parse(matches)?;
        }
        if matches!(name, "generate" | "chat" | "classify" | "classify-map" | "classify-corpus" | "sentiment" | "sentiment-sampled" | "sentiment-sampled-map" | "sentiment-sampled-corpus" | "sentiment-sampled-batch" | "sentiment-map" | "sentiment-corpus" | "judge" | "faithfulness-map" | "faithfulness-corpus" | "extract" | "ner" | "keyphrases" | "summarize" | "answer" | "score-batch"
            | "redact" | "redact-document" | "redact-corpus" | "resolve" | "resolve-corpus"
            | "extract-batch" | "ner-batch" | "keyphrases-batch" | "summarize-batch" | "answer-batch"
            | "summarize-semantic-map" | "answer-semantic-map"
            | "summarize-semantic-map-corpus" | "answer-semantic-map-corpus"
            | "ner-map" | "keyphrases-map" | "summarize-map" | "answer-map"
            | "ner-corpus" | "keyphrases-corpus" | "summarize-corpus" | "answer-corpus") {
            args.input_encoding = input_encoding::InputEncodingArgs::from_matches(matches)?;
        }
        if matches!(name, "generate" | "chat" | "classify" | "sentiment" | "sentiment-sampled" | "sentiment-sampled-map" | "sentiment-sampled-corpus" | "sentiment-sampled-batch" | "judge" | "extract"
            | "ner" | "keyphrases" | "summarize" | "answer" | "score-batch" | "extract-batch"
            | "ner-batch" | "keyphrases-batch" | "summarize-batch" | "answer-batch"
            | "classify-map" | "classify-corpus" | "sentiment-map" | "sentiment-corpus" | "extract-map" | "extract-corpus"
            | "faithfulness-corpus" | "redact" | "redact-document" | "redact-corpus" | "resolve" | "resolve-corpus"
            | "extract-semantic" | "extract-semantic-map" | "extract-semantic-document-corpus" | "extract-semantic-batch" | "summarize-semantic" | "answer-semantic"
            | "summarize-semantic-batch" | "answer-semantic-batch"
            | "summarize-semantic-map" | "answer-semantic-map"
            | "summarize-semantic-map-corpus" | "answer-semantic-map-corpus"
            | "ner-map" | "keyphrases-map" | "summarize-map" | "answer-map"
            | "ner-corpus" | "keyphrases-corpus" | "summarize-corpus" | "answer-corpus") {
            args.compute = compute::Args::from_matches(matches)?;
        }
        Ok(Self { task, args, batch: None, job: None })
    }
    /// Corpus/job execution owns input until the hosted invocation drains.
    pub(super) fn run_owned<R: Read + Send + 'static, W: Write + Send + 'static>(
        self, mut input: R, mut output: W, diagnostics: &mut impl Write,
    ) -> ExitCode {
        let result = match self {
            Self { task: Int4Task::SemanticObjectMap(options), args, batch: None, job: None } =>
                return options.run(args, &mut input, &mut output, diagnostics),
            Self { task: Int4Task::SourceSemanticDocument(options), args, batch: None, job: None } =>
                return options.run(args, &mut input, &mut output, diagnostics),
            Self { task: Int4Task::SourceSemanticDocumentCorpus(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::SemanticObjectCorpus(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::SampledSentiment(options), args, batch: None, job: None } =>
                return options.run(args, &mut input, &mut output, diagnostics),
            Self { task: Int4Task::SampledSentimentMap(options), args, batch: None, job: None } =>
                return options.run(args, &mut input, &mut output, diagnostics),
            Self { task: Int4Task::SampledSentimentCorpus(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::SampledSentimentBatch(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::SampledSentimentJob, args, batch: None,
                job: Some(Int4JobCommand::SampledSentiment(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::SampledSentimentDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::SampledSentimentDocument(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::Stream(task, options), args, batch: None, job: None } =>
                return options.run_owned(task, args, input, output, diagnostics),
            Self { task: Int4Task::ResolveCorpus(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::TextJob, args, batch: None, job: Some(Int4JobCommand::Generation(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::ExtractJob, args, batch: None, job: Some(Int4JobCommand::Extraction(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::SemanticJob, args, batch: None, job: Some(Int4JobCommand::Semantic(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::SemanticObjectDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::SemanticObjectDocument(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::SourceSemanticDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::SourceSemanticDocument(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::SourceSemanticJob, args, batch: None,
                job: Some(Int4JobCommand::SourceSemantic(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::ExtractDocumentJob, args, batch: None, job: Some(Int4JobCommand::ExtractionDocument(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::ScoredJob, args, batch: None, job: Some(Int4JobCommand::Scored(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::ClassificationDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::ClassificationDocument(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::SentimentDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::SentimentDocument(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::FaithfulnessDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::FaithfulnessDocument(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::QuestionDocumentJob, args, batch: None,
                job: Some(Int4JobCommand::QuestionDocument(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::SourceJob, args, batch: None, job: Some(Int4JobCommand::Source(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::DocumentJob, args, batch: None, job: Some(Int4JobCommand::Document(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::RedactJob, args, batch: None, job: Some(Int4JobCommand::Redaction(job)) } =>
                return job.run_owned(args, input, &mut output, diagnostics),
            Self { task: Int4Task::ExtractBatch(options), args, batch: None, job: None } =>
                options.execute_owned(args, input, output),
            Self { task: Int4Task::SemanticBatch(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::SourceSemanticBatch(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::ExtractCorpus(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::AnswerCorpus(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::SourceBatch(options), args, batch: None, job: None } =>
                options.execute_owned(args, input, output),
            Self { task: Int4Task::SourceCorpus(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::ScoredBatch(options), args, batch: None, job: None } =>
                options.execute_owned(args, input, output),
            Self { task: Int4Task::ClassifyCorpus(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::SentimentCorpus(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::FaithfulnessCorpus(options), args, batch: None, job: None } =>
                return options.run_owned(args, input, output, diagnostics),
            Self { task: Int4Task::RedactCorpus(options), args, batch: None, job: None } =>
                options.execute_owned(args, input, output),
            command => command.execute(&mut input, &mut output),
        };
        match result {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                let _ = writeln!(diagnostics, "fnlp candidate: {}", error.message());
                error.exit_code()
            }
        }
    }
    pub(super) fn execute(self, input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
        // These executable routes use the typed task failure boundary above.
        if matches!(self.task, Int4Task::SemanticObjectMap(_) | Int4Task::SemanticObjectCorpus(_)
            | Int4Task::SourceSemanticDocument(_) | Int4Task::SourceSemanticDocumentCorpus(_)
            | Int4Task::SourceSemanticDocumentJob
            | Int4Task::SemanticObjectDocumentJob) {
            return Err(CandidateError::Arguments);
        }
        if matches!(self.task, Int4Task::SampledSentiment(_) | Int4Task::SampledSentimentMap(_) | Int4Task::SampledSentimentCorpus(_) | Int4Task::SampledSentimentBatch(_) | Int4Task::SampledSentimentJob | Int4Task::SampledSentimentDocumentJob) {
            return Err(CandidateError::Arguments);
        }
        if self.job.is_some() || matches!(self.task, Int4Task::SemanticBatch(_) | Int4Task::SourceSemanticBatch(_) | Int4Task::Stream(..) | Int4Task::ResolveCorpus(_) | Int4Task::TextJob | Int4Task::ExtractJob | Int4Task::ExtractDocumentJob | Int4Task::ScoredJob | Int4Task::ClassificationDocumentJob | Int4Task::SentimentDocumentJob | Int4Task::FaithfulnessDocumentJob | Int4Task::QuestionDocumentJob | Int4Task::SourceJob | Int4Task::DocumentJob | Int4Task::RedactJob) {
            return Err(CandidateError::Arguments);
        }
        if let Some(batch) = self.batch {
            if self.task != Int4Task::Text(batch.task()) { return Err(CandidateError::Arguments); }
            return batch.execute(self.args, input, output);
        }
        if let Int4Task::ExtractMap(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::ObjectMap(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::SourceMap(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::ClassifyMap(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::Sentiment(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::SentimentMap(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::Judge(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::FaithfulnessMap(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::Semantic(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::SourceSemantic(kind, options) = self.task {
            return options.execute(kind, self.args, input, output);
        }
        if let Int4Task::Resolve(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::Redact(options) = self.task {
            return options.execute(self.args, input, output);
        }
        if let Int4Task::RedactDocument(options) = self.task {
            return options.execute(self.args, input, output);
        }
        let limits = match &self.task {
            Int4Task::SemanticJob | Int4Task::SourceSemanticJob | Int4Task::SourceSemanticDocument(_)
                | Int4Task::SourceSemanticDocumentCorpus(_) | Int4Task::SourceSemanticDocumentJob
                | Int4Task::SemanticObjectMap(_) | Int4Task::SemanticObjectCorpus(_)
                | Int4Task::SemanticObjectDocumentJob => return Err(CandidateError::Arguments),
            Int4Task::SampledSentiment(_) | Int4Task::SampledSentimentMap(_) | Int4Task::SampledSentimentCorpus(_) | Int4Task::SampledSentimentBatch(_) | Int4Task::SampledSentimentJob | Int4Task::SampledSentimentDocumentJob => return Err(CandidateError::Arguments),
            Int4Task::Text(_) => self.args.validate_text_compute()?,
            Int4Task::Classify(scoring) => scoring.validate_with_threaded_prefill(&self.args)?,
            Int4Task::Extract(extraction) => extraction.validate_population_with_threaded_prefill(&self.args)?,
            Int4Task::Source(_, source) => source.validate_population_with_threaded_prefill(&self.args)?,
            // The blocking stream must own its input and writer through cleanup.
            Int4Task::Stream(..) | Int4Task::ResolveCorpus(_) | Int4Task::RedactCorpus(_) | Int4Task::RedactDocument(_) | Int4Task::Redact(_) | Int4Task::Judge(_) | Int4Task::FaithfulnessMap(_) | Int4Task::FaithfulnessCorpus(_) | Int4Task::Semantic(_) | Int4Task::SemanticBatch(_) | Int4Task::Resolve(_) | Int4Task::Sentiment(_) | Int4Task::SentimentMap(_) | Int4Task::SentimentCorpus(_) | Int4Task::ClassifyMap(_) | Int4Task::ClassifyCorpus(_) | Int4Task::ExtractBatch(_) | Int4Task::SourceBatch(_) | Int4Task::ScoredBatch(_) | Int4Task::ExtractMap(_) | Int4Task::SourceMap(_)
                | Int4Task::SourceSemanticBatch(_) | Int4Task::ObjectMap(_) | Int4Task::SourceSemantic(..) | Int4Task::SourceCorpus(_) | Int4Task::AnswerCorpus(_) | Int4Task::ExtractCorpus(_) | Int4Task::TextJob | Int4Task::ExtractJob | Int4Task::ExtractDocumentJob | Int4Task::ScoredJob | Int4Task::ClassificationDocumentJob | Int4Task::SentimentDocumentJob | Int4Task::FaithfulnessDocumentJob | Int4Task::QuestionDocumentJob | Int4Task::SourceJob | Int4Task::DocumentJob | Int4Task::RedactJob => return Err(CandidateError::Arguments),
        };
        #[cfg(feature = "asupersync-runtime")]
        { runtime::execute_task(self.task, self.args, limits, input, output) }
        #[cfg(not(feature = "asupersync-runtime"))]
        { let _ = (self, limits, input, output); Err(CandidateError::Unavailable) }
    }
}

#[derive(Clone, Copy, Debug)]
struct Int4Limits {
    memory_bytes: u64, preparation_bytes: u64, source_preparation_bytes: u64,
    max_load_bytes: u64, result_bytes: usize, max_prompt_tokens: usize,
    load: Int4ModelLoadRequirement, native: Int4MemoryRequirement,
    snapshot_pin: Option<Int4SnapshotPin>, snapshot_need: Int4SnapshotRequirements,
    /// Real-host-checked executable handle, not a serialized capability report.
    kernel: PackedInt4Kernel,
    /// Explicit physical prompt schedule; independently priced in the execution stage.
    prefill: Option<Int4PrefillLimits>,
    /// Explicit simultaneous scoring-head ceiling and transient workspace.
    cohort: Option<cohort::Admission>,
    /// Fixed whole-request output-row team, independently priced at execution.
    compute: compute::Admission,
    /// Lower bound for these declared simultaneous reservations. Host admission
    /// independently enforces all runtime/domain obligations; this is not RSS.
    minimum_memory_bytes: u64,
}
fn sum(values: &[u64]) -> Result<u64, CandidateError> {
    values.iter().try_fold(0_u64, |total, value| total.checked_add(*value).ok_or(CandidateError::Arguments))
}
fn mib(value: u64) -> Result<u64, CandidateError> {
    value.checked_mul(MIB).filter(|&bytes| bytes != 0).ok_or(CandidateError::Arguments)
}
impl Int4Args {
    fn validate(&self) -> Result<Int4Limits, CandidateError> {
        // Composed text workflows keep their existing serial host contract.
        if self.compute.threads() != 1 { return Err(CandidateError::Arguments); }
        self.validate_text_compute()
    }
    fn validate_text_compute(&self) -> Result<Int4Limits, CandidateError> {
        if self.max_new_tokens == 0 || self.max_new_tokens > 1024 || self.max_new_tokens > self.context_tokens
            || self.max_output_bytes == 0 || self.max_output_bytes > MAX_CONTENT_BYTES {
            return Err(CandidateError::Arguments);
        }
        let result_bytes = self.max_output_bytes.checked_mul(8)
            .and_then(|n| n.checked_add(self.max_new_tokens.checked_mul(64)?))
            .and_then(|n| n.checked_add(65_536)).ok_or(CandidateError::Arguments)?;
        let limits = self.validate_storage_with_team_prefill(result_bytes, self.max_new_tokens,
            self.context_tokens - self.max_new_tokens + 1, SAMPLER_BYTES, 0, None, true)?;
        let options = self.options(166_101)?;
        if options.banned_token_ids.contains(&166_101) { return Err(CandidateError::Arguments); }
        options.validate(self.generation_limits(limits)).map_err(|_| CandidateError::Arguments)?;
        Ok(limits)
    }
    // Common model/storage arithmetic only. Scored tasks provide their actual
    // complete-result depth/bytes and repeated-prompt allowance, with no sampler.
    fn validate_storage(&self, result_bytes: usize, output_tokens: usize, max_prompt_tokens: usize,
        sampler_bytes: u64, extra_preparation_bytes: u64) -> Result<Int4Limits, CandidateError> {
        // Existing structured and corpus callers retain their serial-only
        // contract, including when constructed without the CLI parser.
        if sampler_bytes == 0 && self.prefill()?.is_some() { return Err(CandidateError::Arguments); }
        self.validate_storage_with_prefill(result_bytes, output_tokens, max_prompt_tokens,
            sampler_bytes, extra_preparation_bytes)
    }
    // Only callers with an actual grouped execution route enter this variant.
    // Prefill storage participates in the execution-stage peak, rather than
    // being added after the load/save/execute maximum has already been chosen.
    fn validate_storage_with_prefill(&self, result_bytes: usize, output_tokens: usize,
        max_prompt_tokens: usize, sampler_bytes: u64, extra_preparation_bytes: u64)
        -> Result<Int4Limits, CandidateError> {
        self.validate_storage_scheduled(result_bytes, output_tokens, max_prompt_tokens,
            sampler_bytes, extra_preparation_bytes, None)
    }
    fn validate_storage_scheduled(&self, result_bytes: usize, output_tokens: usize,
        max_prompt_tokens: usize, sampler_bytes: u64, extra_preparation_bytes: u64,
        cohort: Option<cohort::Admission>) -> Result<Int4Limits, CandidateError> {
        // Only explicitly wired one-off routes may choose a numerical team.
        // Their dedicated validators call common admission directly below.
        if sampler_bytes == 0 && self.compute.threads() != 1 { return Err(CandidateError::Arguments); }
        // Composed/scored callers retain their existing byte input semantics.
        if sampler_bytes == 0 && !self.input_encoding.is_default() { return Err(CandidateError::Arguments); }
        self.validate_storage_admission(result_bytes, output_tokens, max_prompt_tokens,
            sampler_bytes, extra_preparation_bytes, cohort)
    }
    fn validate_source_storage(&self, result_bytes: usize, output_tokens: usize,
        max_prompt_tokens: usize, extra_preparation_bytes: u64) -> Result<Int4Limits, CandidateError> {
        self.validate_storage_admission(result_bytes, output_tokens, max_prompt_tokens,
            0, extra_preparation_bytes, None)
    }
    fn validate_storage_admission(&self, result_bytes: usize, output_tokens: usize,
        max_prompt_tokens: usize, sampler_bytes: u64, extra_preparation_bytes: u64,
        cohort: Option<cohort::Admission>) -> Result<Int4Limits, CandidateError> {
        self.validate_storage_with_team_prefill(result_bytes, output_tokens, max_prompt_tokens,
            sampler_bytes, extra_preparation_bytes, cohort, false)
    }
    #[allow(clippy::too_many_arguments)]
    fn validate_storage_with_team_prefill(&self, result_bytes: usize, output_tokens: usize,
        max_prompt_tokens: usize, sampler_bytes: u64, extra_preparation_bytes: u64,
        cohort: Option<cohort::Admission>, allow_threaded_prefill: bool) -> Result<Int4Limits, CandidateError> {
        let snapshot_pin = self.checked_model_input()?;
        let prefill = self.prefill()?;
        let compute = if allow_threaded_prefill { self.compute.admit_with_prefill(self.group_width, prefill)? }
            else { self.compute.admit(self.group_width)? };
        if compute.threads != 1 && ((prefill.is_some() && !allow_threaded_prefill) || cohort.is_some()) {
            return Err(CandidateError::Arguments);
        }
        if cohort.is_some() && (prefill.is_some() || sampler_bytes != 0) { return Err(CandidateError::Arguments); }
        let extra_scratch = prefill.map(|limits| limits.max_extra_scratch_bytes).unwrap_or(0);
        let kernel = PackedInt4Kernel::detect(self.kernel).map_err(|_| CandidateError::Arguments)?;
        if self.input.as_os_str().is_empty()
            || self.max_input_bytes == 0 || self.max_input_bytes > MAX_INPUT_BYTES
            || max_prompt_tokens == 0 || max_prompt_tokens > self.context_tokens
            || self.timeout_seconds == 0 || self.timeout_seconds > 86_400
            || !(2..=1_000_000_000_000).contains(&self.load_checkpoints)
            || !(2..=1_000_000_000_000).contains(&self.snapshot_checkpoints)
            || !(2..=1_000_000_000_000).contains(&self.max_checkpoints) {
            return Err(CandidateError::Arguments);
        }
        let load = Int4ModelLoadRequirement::for_group_width(self.group_width).map_err(|_| CandidateError::Arguments)?;
        let native = match cohort {
            None => Int4MemoryRequirement::for_context(self.context_tokens, self.group_width),
            Some(admission) => admission.native(self.context_tokens, self.group_width),
        }.map_err(|_| CandidateError::Arguments)?;
        let memory_bytes = mib(self.memory_mib)?;
        let preparation_bytes = mib(self.preparation_mib)?;
        let source_preparation_bytes = mib(self.source_preparation_mib)?;
        let max_load_bytes = mib(self.max_load_mib)?;
        let snapshot_need = Int4SnapshotRequirements::for_group_width(self.group_width)
            .map_err(|_| CandidateError::Arguments)?;
        let load_scratch = if snapshot_pin.is_some() { snapshot_need.scratch_bytes } else { load.scratch_payload_bytes };
        let peak_codec_scratch = if self.save_snapshot.is_some() { load_scratch.max(snapshot_need.scratch_bytes) } else { load_scratch };
        if source_preparation_bytes < 128 * MIB
            || sum(&[load.weight_payload_bytes, peak_codec_scratch])? > max_load_bytes {
            return Err(CandidateError::Arguments);
        }
        let encoding_workspace = self.input_encoding.workspace_bytes(self.max_input_bytes, max_prompt_tokens)?;
        let recipe_workspace = if self.recipe.is_some() { recipes::WORKSPACE_BYTES } else { 0 };
        let preparation_floor = sum(&[recipe_workspace, 128 * MIB, self.max_input_bytes as u64 * 32,
            (result_bytes as u64 + 4096) * 2, extra_preparation_bytes, encoding_workspace])?;
        if preparation_bytes < preparation_floor { return Err(CandidateError::Arguments); }
        let resident = sum(&[load.weight_payload_bytes, ALLOCATOR_BYTES])?;
        let load_stage = if snapshot_pin.is_some() { snapshot_need.scratch_bytes }
            else { sum(&[source_preparation_bytes, load.scratch_payload_bytes])? };
        let save_stage = if self.save_snapshot.is_some() { snapshot_need.scratch_bytes } else { 0 };
        // Matches the hosted output charge: four complete result payloads,
        // token/score vectors, and fixed bookkeeping. The CLI additionally
        // retains its own separately charged serialization staging.
        let output_charge = sum(&[result_bytes as u64 * 4, output_tokens as u64 * 8, 4096])?;
        let cohort_input = cohort.map(|admission| sum(&[preparation_bytes, admission.workspace_bytes]))
            .transpose()?.unwrap_or(0);
        let execute_stage = sum(&[native.kv_bytes, native.rope_bytes, native.scratch_payload_bound,
            sampler_bytes, ALLOCATOR_BYTES, output_charge, extra_scratch, cohort_input,
            compute.workspace_bytes])?;
        let minimum_memory_bytes = sum(&[preparation_bytes, resident,
            load_stage.max(save_stage).max(execute_stage), CLEANUP_BYTES])?;
        if minimum_memory_bytes > memory_bytes { return Err(CandidateError::Arguments); }
        Ok(Int4Limits { memory_bytes, preparation_bytes, source_preparation_bytes, max_load_bytes,
            result_bytes, max_prompt_tokens, load, native, snapshot_pin, snapshot_need, kernel, prefill, cohort,
            compute, minimum_memory_bytes })
    }
    // Recheck the exclusive source/snapshot contract for programmatically
    // constructed arguments too, before input IO or caller-sized allocations.
    fn checked_model_input(&self) -> Result<Option<Int4SnapshotPin>, CandidateError> {
        let valid_path = |p: &PathBuf| !p.as_os_str().is_empty() && p.as_os_str() != "-";
        if self.recipe.as_ref().is_some_and(|p| !valid_path(p)) { return Err(CandidateError::Arguments); }
        if self.save_snapshot.as_ref().is_some_and(|p| !valid_path(p)) { return Err(CandidateError::Arguments); }
        match (&self.source_dir, &self.source_manifest, &self.snapshot, &self.expected_model_sha256) {
            (Some(directory), Some(manifest), None, None) if valid_path(directory) && valid_path(manifest) => Ok(None),
            (None, None, Some(path), Some(expected)) if valid_path(path) && self.save_snapshot.is_none() => {
                // Same exact lowercase 32-byte hex parser as seeds; this value
                // is a content expectation, never sampling entropy or a file-derived identity.
                Ok(Some(Int4SnapshotPin { group_width: self.group_width, model_content_sha256: parse_model_digest(expected)? }))
            }
            _ => Err(CandidateError::Arguments),
        }
    }
    fn generation_limits(&self, limits: Int4Limits) -> GenerationLimits {
        GenerationLimits { max_prompt_tokens: limits.max_prompt_tokens, max_new_tokens: self.max_new_tokens,
            max_output_bytes: self.max_output_bytes, max_sampler_bytes: SAMPLER_BYTES }
    }
    fn options(&self, eos: u32) -> Result<GenerationOptions, CandidateError> {
        self.prefill()?;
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

impl Int4Limits {
    fn snapshot_budget(self, reading: bool) -> Result<Int4SnapshotBudget, CandidateError> {
        let need = self.snapshot_need;
        Ok(Int4SnapshotBudget { max_weight_bytes: need.weight_payload_bytes, max_scratch_bytes: need.scratch_bytes,
            max_io_bytes: if reading { need.read_io_bytes().map_err(|_| CandidateError::Arguments)? } else { need.file_bytes } })
    }
}

// Intentionally no Debug: these values contain private user text.
enum TextInput { Generate(String), Chat(Vec<ChatMessage>) }
fn parse_input(task: Task, text: String, cap: usize) -> Result<TextInput, CandidateError> {
    if text.len() > cap { return Err(CandidateError::Input); }
    if task == Task::Generate { return Ok(TextInput::Generate(text)); }
    let messages = parse_messages(&text, cap)?;
    // Refuse malformed role order BEFORE the expensive source conversion, not
    // just during the later model-bound token compiler. Never repair history.
    let mut expected = ChatRole::User;
    for (index, message) in messages.iter().enumerate() {
        if index == 0 && message.role == ChatRole::System { continue; }
        if message.role != expected { return Err(CandidateError::Input); }
        expected = if expected == ChatRole::User { ChatRole::Assistant } else { ChatRole::User };
    }
    Ok(TextInput::Chat(messages))
}
