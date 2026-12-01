//! Inspect reusable task definitions without opening a model or a document.
use std::{io::{Read, Write}, path::PathBuf, process::ExitCode};

use clap::{Arg, ArgMatches, Command, value_parser};
use serde::Serialize;
use crate::{
    canonjson, error::ErrorCode, local_io, textutil::{TextError, read_utf8},
    tasks::{ir::TaskBudget, recipe::{BuiltinRecipeLimits, BuiltinRecipeTask, CompiledBuiltinRecipe}},
};

pub(super) fn definition() -> Command {
    let command = |name, about| Command::new(name).about(about).arg(
        Arg::new("definition").value_name("RECIPE").value_parser(value_parser!(PathBuf)).default_value("-")
            .help("UTF-8 built-in recipe JSON file, or '-' for stdin"));
    Command::new("recipe").about("Compile and inspect reusable built-in NLP task recipes")
        .subcommand_required(true)
        .subcommand(command("schema", "Emit the native JSON decoding schema for a built-in source task"))
        .subcommand(command("check", "Check the complete definition and identify the built-in task"))
        .subcommand(command("explain", "Describe the required input, decode strategy and declared task budget"))
}

#[derive(Serialize)]
struct Explanation {
    input: &'static str,
    decode_strategy: &'static str,
    task_budget: TaskBudget,
    #[serde(skip_serializing_if = "Option::is_none")]
    labels: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_passages: Option<usize>,
}
#[derive(Serialize)]
struct Report {
    schema_version: u32,
    valid: bool,
    task_spec: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    explanation: Option<Explanation>,
}

fn compile(source: &str) -> Result<CompiledBuiltinRecipe, ErrorCode> {
    // Offline validation allocates no token or model state. Runtime admission
    // compares all five axes with the actual host before lowering any document.
    let ceiling = TaskBudget { max_input_tokens: u32::MAX, max_output_tokens: u32::MAX,
        max_output_bytes: u64::MAX, max_grammar_states: u32::MAX, max_kv_bytes: u64::MAX };
    let limits = BuiltinRecipeLimits::for_cli(64 * 1024 * 1024, ceiling);
    CompiledBuiltinRecipe::from_json(source, limits).map_err(|_| ErrorCode::SchemaOrRecipeCompile)
}

fn report(recipe: &CompiledBuiltinRecipe, explain: bool) -> Report {
    let definition = recipe.definition();
    let explanation = explain.then(|| {
        let (input, strategy, labels, max_passages) = match &definition.task {
            BuiltinRecipeTask::Classify { labels, .. } => ("utf8_document", "finite_label_scoring", Some(labels.len()), None),
            BuiltinRecipeTask::Answer { max_passages, .. } => ("question_and_passages_json", "source_constrained_json", None, Some(*max_passages)),
            _ => ("utf8_document", "source_constrained_json", None, None),
        };
        Explanation { input, decode_strategy: strategy, task_budget: definition.budget, labels, max_passages }
    });
    Report { schema_version: 1, valid: true, task_spec: recipe.task().spec().identity(), explanation }
}

pub(super) fn run(matches: &ArgMatches, input: &mut impl Read, output: &mut impl Write,
    errors: &mut impl Write) -> ExitCode {
    let result = (|| {
        let (name, options) = matches.subcommand().ok_or(ErrorCode::Usage)?;
        let path = options.get_one::<PathBuf>("definition").ok_or(ErrorCode::Usage)?;
        let cap = BuiltinRecipeLimits::CLI_DEFINITION_BYTES;
        let source = if path.as_os_str() == "-" { read_utf8(input, cap) } else {
            let mut file = local_io::open_document(path).map_err(|_| ErrorCode::InputDecodeOrParse)?;
            read_utf8(&mut file, cap)
        }.map_err(|e| match e {
            TextError::InputBudget | TextError::AllocationRefused => ErrorCode::AdmissionOrResourceLimit,
            _ => ErrorCode::InputDecodeOrParse,
        })?;
        let recipe = compile(&source)?;
        let mut bytes = match name {
            "schema" => recipe.source_schema().map_err(|error| match error {
                crate::tasks::recipe::RecipeError::WrongTask => ErrorCode::Usage,
                _ => ErrorCode::SchemaOrRecipeCompile,
            })?.into_bytes(),
            "check" | "explain" => canonjson::canonical_bytes(&report(&recipe, name == "explain"))
                .map_err(|_| ErrorCode::Generic)?,
            _ => return Err(ErrorCode::Usage),
        };
        bytes.push(b'\n');
        output.write_all(&bytes).and_then(|()| output.flush()).map_err(|_| ErrorCode::Generic)
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => {
            let reason = match code {
                ErrorCode::Usage if matches.subcommand_name() == Some("schema") => "classification uses finite label scoring and has no decoding schema",
                ErrorCode::SchemaOrRecipeCompile => "invalid built-in recipe definition",
                ErrorCode::AdmissionOrResourceLimit => "recipe size limit exceeded",
                ErrorCode::InputDecodeOrParse => "recipe input could not be read as UTF-8",
                _ => "recipe command failed",
            };
            let _ = writeln!(errors, "fnlp recipe: {reason}");
            code.as_process_exit()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECIPE: &str = r#"{"schema_version":1,"name":"private_config","budget":{"max_input_tokens":2048,"max_output_tokens":128,"max_output_bytes":65536,"max_grammar_states":512,"max_kv_bytes":1048576},"task":{"kind":"keyphrases","options":{"max_phrases":6,"max_phrase_scalars":48}}}"#;

    fn call(op: &str, data: &[u8]) -> (ExitCode, Vec<u8>, Vec<u8>) {
        let matches = definition().try_get_matches_from(["recipe", op, "-"]).unwrap();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = run(&matches, &mut &data[..], &mut out, &mut err);
        (code, out, err)
    }

    #[test]
    fn explain_reports_the_checked_contract_and_keeps_owner_configuration_private() {
        let (code, out, err) = call("explain", RECIPE.as_bytes());
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(err.is_empty());
        let body: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(body["task_spec"], "keyphrases-v1");
        assert_eq!(body["explanation"]["input"], "utf8_document");
        assert_eq!(body["explanation"]["task_budget"]["max_output_tokens"], 128);
        assert!(!body.to_string().contains("private_config"));
        let (code, out, _) = call("check", RECIPE.as_bytes());
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(serde_json::from_slice::<serde_json::Value>(&out).unwrap().get("explanation").is_none());
    }

    #[test]
    fn schema_exports_the_exact_native_declaration_for_the_checked_recipe() {
        let recipe = compile(RECIPE).unwrap();
        let BuiltinRecipeTask::Keyphrases { options } = &recipe.definition().task else { panic!("keyphrases") };
        let (code, out, err) = call("schema", RECIPE.as_bytes());
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(err.is_empty());
        let expected = options.schema_source().unwrap();
        assert_eq!(out, format!("{expected}\n").as_bytes());
        crate::grammar::compile_json_schema(&expected, crate::grammar::CompileLimits::default()).unwrap();
    }

    #[test]
    fn malformed_or_oversized_input_never_produces_a_success_record() {
        for (data, expected) in [(RECIPE.replace("\"name\":", "\"name\":\"bad\",\"name\":").into_bytes(), ErrorCode::SchemaOrRecipeCompile),
            (vec![b' '; BuiltinRecipeLimits::CLI_DEFINITION_BYTES + 1], ErrorCode::AdmissionOrResourceLimit),
            (vec![0xff], ErrorCode::InputDecodeOrParse)] {
            let (code, out, err) = call("explain", &data);
            assert_eq!(code, expected.as_process_exit());
            assert!(out.is_empty());
            assert!(!String::from_utf8(err).unwrap().contains("private_config"));
        }
    }
}
