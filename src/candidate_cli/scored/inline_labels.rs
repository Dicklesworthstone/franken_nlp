//! Select labels in argv and leave the document on stdin or in its input file.
use super::{CandidateError, ClassificationLabel, ClassificationMode, ClassificationPolicy,
    ClassificationRequest, MAX_INPUT_BYTES, MAX_LABELS, TaskBudget, checked_label_bytes};

#[derive(Clone, Eq, PartialEq)]
pub(in crate::candidate_cli) struct InlineLabels {
    labels: Vec<ClassificationLabel>,
    mode: ClassificationMode,
    bytes: usize,
}

impl std::fmt::Debug for InlineLabels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InlineLabels").field("count", &self.labels.len()).field("mode", &self.mode).finish()
    }
}

pub(in crate::candidate_cli) fn definition(command: clap::Command) -> clap::Command {
    command.arg(clap::Arg::new("labels").long("labels").value_name("LABELS")
        .action(clap::ArgAction::Append).value_delimiter(',')
        .help("Classify raw UTF-8 document input using these comma-separated label IDs (repeatable)"))
        .arg(clap::Arg::new("multi").long("multi").requires("labels")
            .action(clap::ArgAction::SetTrue)
            .help("Score each supplied label independently; the default chooses among competing labels"))
}

pub(in crate::candidate_cli) fn parse(matches: &clap::ArgMatches) -> Result<Option<InlineLabels>, clap::Error> {
    let Some(values) = matches.get_many::<String>("labels") else { return Ok(None); };
    let invalid = || clap::Error::raw(clap::error::ErrorKind::InvalidValue,
        "supply up to 128 distinct nonempty label IDs, at least two for exclusive classification");
    if values.len() > MAX_LABELS { return Err(invalid()); }
    let mode = if matches.get_flag("multi") { ClassificationMode::MultiLabel } else { ClassificationMode::Exclusive };
    let labels = values.map(|id| {
        if id.len() > 256 { return Err(invalid()); }
        Ok(ClassificationLabel { id: id.clone(), description: String::new() })
    }).collect::<Result<Vec<_>, _>>()?;
    let bytes = checked_label_bytes(&labels, mode).map_err(|_| invalid())?;
    Ok(Some(InlineLabels { labels, mode, bytes }))
}

/// The corpus already defines its transport. Inline IDs supply only its shared task settings.
pub(in crate::candidate_cli) fn corpus_help(command: clap::Command) -> clap::Command {
    command.mut_arg("labels", |arg| arg.conflicts_with("defaults")
        .help("Shared classification label IDs, comma-separated or repeated. A record's task_args replaces all shared settings"))
}

impl InlineLabels {
    pub(in crate::candidate_cli) fn batch_args(&self, budget: TaskBudget) -> crate::batch::classify::ClassificationBatchArgs {
        crate::batch::classify::ClassificationBatchArgs {
            labels: self.labels.clone(), mode: self.mode, policy: ClassificationPolicy::default(), budget,
        }
    }

    pub(in crate::candidate_cli) fn request(self, document: String, budget: TaskBudget, cap: usize)
        -> Result<ClassificationRequest, CandidateError> {
        if document.is_empty() || cap == 0 || cap > MAX_INPUT_BYTES
            || document.len().checked_add(self.bytes).is_none_or(|bytes| bytes > cap) {
            return Err(CandidateError::Input);
        }
        Ok(ClassificationRequest { document, labels: self.labels, mode: self.mode,
            policy: ClassificationPolicy::default(), budget })
    }
}
