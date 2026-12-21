// fnlp-claim: cli-target-system-identity; wording=targeted
//! Public command dispatch. Existing maintainer commands remain byte-identical
//! in cli_existing.rs; task commands share their root help and argument parser.
use std::{ffi::OsString, io::{self, BufRead, IsTerminal, Write}, process::ExitCode};
use clap::FromArgMatches;
use crate::{error::ErrorCode, redaction_cli::RedactCommand};

mod selftest;
mod derive;
mod schema_validate;
mod recipe;
mod existing {
    include!("cli_existing.rs");

    pub(super) fn definition() -> clap::Command { Cli::command() }
    pub(super) fn dispatch(args: Vec<OsString>, input: &mut impl BufRead, terminal: bool) -> ExitCode {
        cli_main_with_reader_and_terminal(args, input, terminal)
    }
}

fn definition() -> clap::Command {
    let candidate = crate::candidate_cli::definition().arg(clap::Arg::new("int8-kernel")
        .long("int8-kernel").global(true).value_name("KERNEL")
        .value_parser(crate::native_engine::simd::Int8KernelKind::ALL.map(|kind| kind.id()))
        .help("Explicit experimental CPU kernel for native INT8 projections; scalar remains the default"));
    let command = existing::definition()
        .mut_subcommand("robot", |robot| robot.subcommand(selftest::definition()))
        .subcommand(crate::redaction_cli::definition())
        .subcommand(recipe::definition())
        .subcommands(crate::assay_cli::definitions())
        .subcommands(crate::text_cli::definitions()).subcommand(crate::text_batch::definition())
        .subcommand(candidate);
    #[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")))]
    let command = command.subcommand(crate::job_cli::definition());
    command
}

fn suppress_argument_values(args: &[OsString]) -> bool {
    // Parsing can fail on a private value or option before clap reaches
    // the task name. At that point no resolved subcommand is available.
    args.iter().skip(1).filter_map(|arg| arg.to_str()).any(|name| {
        matches!(name, "redact" | "batch" | "job" | "candidate" | "schema" | "recipe")
            || crate::text_cli::TextCommand::recognizes(name)
            || crate::assay_cli::AssayCommand::recognizes(name)
    })
}

pub fn cli_main() -> ExitCode {
    let args: Vec<_> = std::iter::once(OsString::from("fnlp")).chain(std::env::args_os().skip(1)).collect();
    let mut command = definition();
    let matches = match command.clone().try_get_matches_from(&args) {
        Ok(matches) => matches,
        Err(error) => {
            if !error.use_stderr() { return if error.print().is_ok() { ExitCode::SUCCESS } else { ErrorCode::Generic.as_process_exit() }; }
            // Never echo arbitrary argv values into redaction diagnostics. Key
            // bytes have no argv option, even on an invalid invocation.
            if suppress_argument_values(&args) {
                eprintln!("fnlp: invalid task arguments; run the task command with --help");
            } else { let _ = error.print(); }
            return ErrorCode::Usage.as_process_exit();
        }
    };
    if matches.subcommand().is_none() {
        let mut out = io::stdout().lock();
        return if command.write_help(&mut out).and_then(|()| writeln!(out)).and_then(|()| out.flush()).is_ok() {
            ExitCode::SUCCESS
        } else { ErrorCode::Generic.as_process_exit() };
    }
    // The finite synthetic diagnostic is model-free and never reads stdin or
    // enters the candidate inference/runtime route. Existing robot dispatch stays intact.
    if let Some(("robot", robot)) = matches.subcommand() {
        if let Some(("selftest", options)) = robot.subcommand() {
            return selftest::run(options, &mut io::stdout().lock(), &mut io::stderr().lock());
        }
    }
    #[cfg(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")))]
    if let Some(("job", matches)) = matches.subcommand() {
        let options = match crate::job_cli::JobCommand::from_arg_matches(matches) {
            Ok(options) => options,
            Err(_) => return ErrorCode::Usage.as_process_exit(),
        };
        return options.run(&mut io::stdout().lock(), &mut io::stderr().lock());
    }
    // Candidate corpus execution transfers owned IO into the blocking pool.
    // Holding a caller-thread stdio lock here would deadlock its worker.
    if let Some(("candidate", matches)) = matches.subcommand() {
        // CPU admission happens BEFORE reading input, loading weights, spawning
        // native work, or taking a stdio lock. This policy is immutable once
        // model binding begins; no hot loop consults environment or globals.
        if let Some(value) = matches.get_one::<String>("int8-kernel") {
            use crate::native_engine::simd::{Int8KernelKind, config::configure_process_kernel};
            let selected = value.parse::<Int8KernelKind>().ok()
                .and_then(|kind| configure_process_kernel(kind).ok());
            let Some(kind) = selected else {
                eprintln!("fnlp candidate: requested INT8 kernel is unavailable or process policy is already fixed");
                return ErrorCode::Usage.as_process_exit();
            };
            eprintln!("fnlp candidate: int8_kernel={kind} selection=explicit_unqualified");
        }
        let options = match crate::candidate_cli::CandidateCommand::from_matches(matches) {
            Ok(options) => options,
            Err(_) => return ErrorCode::Usage.as_process_exit(),
        };
        return options.run_stdio();
    }
    let stdin = io::stdin();
    let terminal = stdin.is_terminal();
    let mut input = stdin.lock();
    if let Some(("recipe", matches)) = matches.subcommand() {
        return recipe::run(matches, &mut input, &mut io::stdout().lock(), &mut io::stderr().lock());
    }
    if let Some((name, matches)) = matches.subcommand() {
        if crate::assay_cli::AssayCommand::recognizes(name) {
            let options = match crate::assay_cli::AssayCommand::from_matches(name, matches) {
                Ok(options) => options,
                Err(_) => return ErrorCode::Usage.as_process_exit(),
            };
            return options.run(&mut input, &mut io::stdout().lock(), &mut io::stderr().lock());
        }
    }
    if let Some(("batch", matches)) = matches.subcommand() {
        let options = match crate::text_batch::BatchCommand::from_arg_matches(matches) {
            Ok(options) => options,
            Err(_) => return ErrorCode::Usage.as_process_exit(),
        };
        return options.run(&mut input, &mut io::stdout().lock(), &mut io::stderr().lock());
    }
    if let Some(("redact", matches)) = matches.subcommand() {
        let options = match RedactCommand::from_arg_matches(matches) {
            Ok(options) => options,
            Err(_) => return ErrorCode::Usage.as_process_exit(),
        };
        return crate::redaction_cli::run(options, &mut input, &mut io::stdout().lock(), &mut io::stderr().lock());
    }
    if let Some((name, matches)) = matches.subcommand() {
        if crate::text_cli::TextCommand::recognizes(name) {
            let task = match crate::text_cli::TextCommand::from_matches(name, matches) {
                Ok(task) => task, Err(_) => return ErrorCode::Usage.as_process_exit(),
            };
            return task.run(&mut input, &mut io::stdout().lock(), &mut io::stderr().lock());
        }
    }
    existing::dispatch(args, &mut input, terminal)
}

#[cfg(test)]
mod task_dispatch_tests {
    use super::*;
    #[test]
    fn task_parse_failures_hide_private_values_even_before_the_task_name() {
        for name in ["eval", "calibrate", "qualify", "redact", "batch", "job", "candidate",
            "schema", "recipe", "tokens", "split", "normalize"] {
            for prefix in [vec![], vec!["--private-customer-id"], vec!["private-document.txt"]] {
                let mut args = vec![OsString::from("fnlp")];
                args.extend(prefix.into_iter().map(OsString::from));
                args.extend([name, "scored", "--unknown", "private-value-never-echo"].map(OsString::from));
                assert!(definition().try_get_matches_from(&args).is_err());
                assert!(suppress_argument_values(&args));
            }
        }
        assert!(!suppress_argument_values(&["fnlp", "models", "--unknown"].map(OsString::from)));
    }
    #[test]
    fn new_task_and_existing_commands_share_root_help() {
        let mut root = definition();
        let help = root.render_long_help().to_string();
        for name in ["redact", "tokens", "split", "normalize", "batch", "schema", "robot", "convert", "release", "models", "candidate", "eval", "calibrate"] { assert!(help.contains(name)); }
        assert!(root.try_get_matches_from(["fnlp", "redact", "--rules-only"]).is_ok());
    }
    #[test]
    fn batch_tasks_share_root_dispatch_without_replacing_existing_commands() {
        for task in ["normalize", "split"] {
            assert!(definition().try_get_matches_from(["fnlp", "batch", "--task", task]).is_ok());
        }
    }
    #[test]
    fn existing_schema_arguments_still_parse() {
        assert!(definition().try_get_matches_from(["fnlp", "schema", "check", "-"]).is_ok());
        assert!(definition().try_get_matches_from(["fnlp", "schema", "validate", "s.json", "-", "--source", "doc.txt"]).is_ok());
        assert!(definition().try_get_matches_from(["fnlp", "robot", "schema"]).is_ok());
    }
    #[test]
    fn candidate_commands_are_explicit_and_do_not_replace_certified_task_names() {
        for task in ["generate", "chat", "ner", "keyphrases", "summarize", "answer"] {
            assert!(definition().try_get_matches_from(["fnlp", "candidate", task,
                "--model", "local.fnlpq", "--memory-mib", "8192"]).is_ok());
        }
    }
    #[test]
    fn native_candidate_batch_is_separate_from_model_free_text_batch() {
        for task in ["ner", "keyphrases", "summarize", "answer"] {
            let matches = definition().try_get_matches_from(["fnlp", "candidate", "batch",
                "--task", task, "--model", "local.fnlpq", "--memory-mib", "8192"]).unwrap();
            let ("candidate", inner) = matches.subcommand().unwrap() else { panic!("wrong route") };
            assert!(crate::candidate_cli::CandidateCommand::from_matches(inner).is_ok());
        }
        assert!(definition().try_get_matches_from(["fnlp", "batch", "--task", "normalize"]).is_ok());
    }
    #[test]
    fn stored_job_commands_are_present_only_with_the_actual_host_and_storage_profile() {
        let supported = cfg!(all(feature = "metadata-store", feature = "asupersync-runtime", target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")));
        assert_eq!(definition().try_get_matches_from(["fnlp", "job", "schema"]).is_ok(), supported);
    }
    #[test]
    fn explicit_kernel_is_global_within_candidate_and_survives_task_parsing() {
        for kind in crate::native_engine::simd::Int8KernelKind::ALL {
            for task in ["generate", "chat", "ner", "keyphrases", "summarize", "answer"] {
                for before in [true, false] {
                    let mut args = vec!["fnlp", "candidate"];
                    if before { args.extend(["--int8-kernel", kind.id()]); }
                    args.extend([task, "--model", "local.fnlpq", "--memory-mib", "8192"]);
                    if !before { args.extend(["--int8-kernel", kind.id()]); }
                    let matches = definition().try_get_matches_from(args).unwrap();
                    let ("candidate", inner) = matches.subcommand().unwrap() else { panic!("wrong route") };
                    assert_eq!(inner.get_one::<String>("int8-kernel").map(String::as_str), Some(kind.id()));
                    assert!(crate::candidate_cli::CandidateCommand::from_matches(inner).is_ok());
                }
            }
        }
    }
    #[test]
    fn kernel_policy_is_not_an_ambient_option_or_automatic_fastest_choice() {
        for bad in ["auto", "fastest", "avx2", "x3b_avx2_widened_i16 "] {
            assert!(definition().try_get_matches_from(["fnlp", "candidate", "generate",
                "--model", "local.fnlpq", "--memory-mib", "8192", "--int8-kernel", bad]).is_err());
        }
        assert!(definition().try_get_matches_from(["fnlp", "--int8-kernel", "s_scalar_i32", "tokens"]).is_err());
        assert!(definition().try_get_matches_from(["fnlp", "tokens", "--int8-kernel", "s_scalar_i32"]).is_err());
        let matches = definition().try_get_matches_from(["fnlp", "candidate", "generate",
            "--model", "local.fnlpq", "--memory-mib", "8192"]).unwrap();
        assert!(matches.subcommand().unwrap().1.get_one::<String>("int8-kernel").is_none());
    }
    #[test]
    fn robot_selftest_is_model_free_and_preserves_existing_robot_commands() {
        for command in ["schema", "health", "backends", "selftest"] {
            assert!(definition().try_get_matches_from(["fnlp", "robot", command]).is_ok());
        }
        assert!(definition().try_get_matches_from(["fnlp", "robot", "selftest", "--schema"]).is_ok());
        for tier in crate::native_engine::dispatch::KernelTier::ALL {
            assert!(definition().try_get_matches_from(["fnlp", "robot", "selftest", "--tier", tier.id(), "--details"]).is_ok());
        }
    }
    #[test]
    fn selftest_options_do_not_become_ambient_model_or_robot_policy() {
        for args in [vec!["fnlp", "robot", "selftest", "--model", "local.fnlpq"],
            vec!["fnlp", "robot", "selftest", "--tier", "auto"],
            vec!["fnlp", "robot", "selftest", "--schema", "--details"],
            vec!["fnlp", "robot", "selftest", "--schema", "--tier", "s_scalar_i32"],
            vec!["fnlp", "robot", "backends", "--details"],
            vec!["fnlp", "tokens", "--tier", "s_scalar_i32"]] {
            assert!(definition().try_get_matches_from(args).is_err());
        }
    }
    #[test]
    fn assay_requires_the_explicit_scored_backend_and_keeps_robot_schema_separate() {
        for name in ["eval", "calibrate", "qualify"] {
            let matches = definition().try_get_matches_from(["fnlp", name, "scored", "--schema"]).unwrap();
            let (actual, options) = matches.subcommand().unwrap();
            assert_eq!(actual, name);
            assert!(crate::assay_cli::AssayCommand::from_matches(actual, options).is_ok());
            assert!(definition().try_get_matches_from(["fnlp", name, "--model", "local.fnlpq"]).is_err());
        }
        assert!(definition().try_get_matches_from(["fnlp", "robot", "schema"]).is_ok());
        assert!(definition().try_get_matches_from(["fnlp", "robot", "eval"]).is_err());
    }
}
