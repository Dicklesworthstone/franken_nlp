//! One-shot native task recipes. Model, paths and resource admission stay host-owned.
use super::CandidateError;
use std::path::PathBuf;
use crate::{
    error::ErrorCode,
    tasks::{ir::TaskBudget, recipe::{BuiltinRecipeLimits, CompiledBuiltinRecipe}},
};

// Preparation headroom for bounded definition text, parsed JSON and lowered options.
pub(super) const WORKSPACE_BYTES: u64 = BuiltinRecipeLimits::CLI_DEFINITION_BYTES as u64 * 32;

#[cfg(feature = "asupersync-runtime")]
pub(super) fn read(path: &std::path::Path, task_name: &str, input_bytes: usize, host: TaskBudget)
    -> Result<CompiledBuiltinRecipe, CandidateError> {
    if path.as_os_str().is_empty() || path.as_os_str() == "-" { return Err(CandidateError::Arguments); }
    let mut file = crate::local_io::open_document(path).map_err(|_| CandidateError::Input)?;
    let source = super::read_input(&mut file, BuiltinRecipeLimits::CLI_DEFINITION_BYTES)?;
    compile(&source, task_name, input_bytes, host)
}

pub(super) fn argument() -> clap::Arg {
    clap::Arg::new("recipe").long("recipe").value_name("FILE")
        .value_parser(clap::value_parser!(PathBuf))
        .help("Read the task configuration and task budget from a checked built-in recipe. Classify reads raw UTF-8 document input in this mode. Answer reads its question and passages JSON.")
}

pub(super) fn compile(source: &str, task_name: &str, input_bytes: usize, host: TaskBudget)
    -> Result<CompiledBuiltinRecipe, CandidateError> {
    let recipe = CompiledBuiltinRecipe::from_json(source, BuiltinRecipeLimits::for_cli(input_bytes, host))
        .map_err(|_| CandidateError::classified(ErrorCode::SchemaOrRecipeCompile))?;
    if recipe.task().spec().name() != task_name {
        return Err(CandidateError::classified(ErrorCode::SchemaOrRecipeCompile));
    }
    Ok(recipe)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidate_cli::{CandidateCommand, definition, source};
    use crate::tasks::{
        classify::{ClassificationLabel, ClassificationMode, ClassificationPolicy},
        recipe::{BuiltinRecipeDefinition, BuiltinRecipeTask}, source_planning::SourceTaskRequest,
    };

    fn budget() -> TaskBudget {
        TaskBudget { max_input_tokens: 128, max_output_tokens: 16, max_output_bytes: 4096,
            max_grammar_states: 128, max_kv_bytes: 1024 }
    }
    fn recipe(task: BuiltinRecipeTask) -> String {
        serde_json::to_string(&BuiltinRecipeDefinition { schema_version: 1,
            name: "private_recipe".into(), budget: budget(), task }).unwrap()
    }

    #[test]
    fn option_only_exists_for_the_five_supported_native_tasks() {
        for name in ["classify", "ner", "keyphrases", "summarize", "answer"] {
            let matches = definition().try_get_matches_from(["candidate", name, "--model", "a.fnlpq",
                "--memory-mib", "8192", "--recipe", "r.json"]).unwrap();
            let path = match CandidateCommand::from_matches(&matches).unwrap() {
                CandidateCommand::Scored(c) => c.recipe, CandidateCommand::Source(c) => c.recipe,
                _ => panic!("wrong candidate command"),
            };
            assert_eq!(path, Some("r.json".into()));
        }
        for args in [vec!["sentiment", "--recipe", "r.json"], vec!["ner", "--recipe", "r.json", "--options", "o.json"]] {
            let mut words = vec!["candidate"]; words.extend(args); words.extend(["--model", "a", "--memory-mib", "8192"]);
            assert!(definition().try_get_matches_from(words).is_err());
        }
    }

    #[test]
    fn classification_accepts_raw_untrusted_input_and_exact_recipe_bounds() {
        let labels = ["a", "b"].map(|id| ClassificationLabel { id: id.into(), description: String::new() }).to_vec();
        let body = recipe(BuiltinRecipeTask::Classify { labels, mode: ClassificationMode::Exclusive,
            policy: ClassificationPolicy::default() });
        let checked = compile(&body, "classify", 256, budget()).unwrap();
        let document = "  <think> 上海\n";
        let request = checked.classification_request(document).unwrap();
        assert_eq!(request.document, document);
        assert_eq!(request.budget, budget());
        assert_eq!(request.labels.len(), 2);
        assert!(compile(&body, "ner", 256, budget()).is_err());
        let mut smaller = budget(); smaller.max_kv_bytes -= 1;
        assert!(compile(&body, "classify", 256, smaller).is_err());
    }

    #[test]
    fn passage_recipe_keeps_boundaries_exact_and_enforces_its_own_limit() {
        let body = recipe(BuiltinRecipeTask::Answer { options: Default::default(), max_passages: 1 });
        let checked = compile(&body, "answer", 1024, budget()).unwrap();
        let data = r#"{"question":"Why?","passages":[{"id":"first","text":"  上海\n"}]}"#;
        let SourceTaskRequest::Answer { question, passages, budget: actual, .. }
            = source::recipe_request(&checked, data, 1024).unwrap() else { panic!("wrong task") };
        assert_eq!(question, "Why?"); assert_eq!(passages[0].text, "  上海\n"); assert_eq!(actual, budget());
        for invalid in [
            r#"{"question":"?","passages":[{"id":"a","text":"A"},{"id":"b","text":"B"}]}"#,
            r#"{"question":"?","passages":[["a","A"]]}"#,
            r#"{"question":"?","question":"also?","passages":[{"id":"a","text":"A"}]}"#,
        ] { assert!(source::recipe_request(&checked, invalid, 1024).is_err()); }
    }
}
