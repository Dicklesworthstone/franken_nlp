//! Explicit same-prompt samples with one invocation-owned retained INT8 prefix.
use super::*;
use crate::native_engine::{lmhead::NANBEIGE_VOCAB_SIZE,
    strict_int8::{Int8Prefix, Int8Work}, kv::KV_BYTES_PER_TOKEN};

pub(super) const MAX_SAMPLES: usize = 32;
pub(super) const PAGE_TOKENS: usize = 32;
pub(super) const ALLOCATOR_BYTES: u64 = 64 * MIB;
const OWNER_PAYLOAD_BOUND: u64 = 8 * MIB;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Args {
    pub samples: usize,
    max_total_forward_positions: Option<u64>,
    max_total_projected_logits: Option<u64>,
    max_total_attention_pairs: Option<u64>,
    max_total_dot_products: Option<u64>,
    max_total_multiply_accumulates: Option<u64>,
}

pub(super) fn definition(command: clap::Command) -> clap::Command {
    command
        .arg(clap::Arg::new("private_prefix").long("private-prefix")
            .action(clap::ArgAction::SetTrue).requires("samples")
            .help("Explicitly retain this complete private prompt for this invocation's samples; no disk or shared cache"))
        .arg(clap::Arg::new("samples").long("samples").value_name("N")
            .value_parser(clap::value_parser!(usize)).requires_all(["private_prefix", "seed"])
            .help("Produce 1..=32 independently addressed samples of this exact complete prompt; requires --private-prefix and --seed. Buffered serial INT8 only"))
        .arg(total_arg("max_total_forward_positions", "max-total-forward-positions", "Whole-invocation forward-position ceiling, including the single prefix preparation"))
        .arg(total_arg("max_total_projected_logits", "max-total-projected-logits", "Whole-invocation output-head logit ceiling"))
        .arg(total_arg("max_total_attention_pairs", "max-total-attention-pairs", "Whole-invocation QK/value attention-pair ceiling"))
        .arg(total_arg("max_total_dot_products", "max-total-dot-products", "Whole-invocation decoder/head dot-product ceiling"))
        .arg(total_arg("max_total_multiply_accumulates", "max-total-multiply-accumulates", "Whole-invocation decoder/head multiply-accumulate ceiling"))
}

fn total_arg(id: &'static str, long: &'static str, help: &'static str) -> clap::Arg {
    clap::Arg::new(id).long(long).value_name("N").value_parser(clap::value_parser!(u64))
        .requires("private_prefix").help(help)
}

impl Args {
    pub(super) fn from_matches(matches: &clap::ArgMatches) -> Result<Option<Self>, clap::Error> {
        let Some(&samples) = matches.get_one::<usize>("samples") else { return Ok(None); };
        if !matches.get_flag("private_prefix") {
            return Err(clap::Error::raw(clap::error::ErrorKind::MissingRequiredArgument,
                "--samples requires explicit --private-prefix"));
        }
        Ok(Some(Self { samples,
            max_total_forward_positions: matches.get_one::<u64>("max_total_forward_positions").copied(),
            max_total_projected_logits: matches.get_one::<u64>("max_total_projected_logits").copied(),
            max_total_attention_pairs: matches.get_one::<u64>("max_total_attention_pairs").copied(),
            max_total_dot_products: matches.get_one::<u64>("max_total_dot_products").copied(),
            max_total_multiply_accumulates: matches.get_one::<u64>("max_total_multiply_accumulates").copied() }))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Bounds {
    pub result_bytes: usize,
    pub work: Int8Work,
    /// One local preparation/finalization share and one share per native call.
    /// Unused shares are never returned or reassigned to a later sample.
    pub checkpoint_share: u64,
    pub reserved_checkpoints: u64,
}

pub(super) fn admit(args: &CandidateArgs, samples: Args) -> Result<(Limits, Bounds), CandidateError> {
    let limits = args.validate()?;
    if !(1..=MAX_SAMPLES).contains(&samples.samples) || args.seed.is_none()
        || limits.compute.threads != 1 || args.policy.prefill()?.is_some() {
        return Err(CandidateError::Arguments);
    }
    let shares = (samples.samples as u64).checked_add(2).ok_or(CandidateError::Arguments)?;
    let checkpoint_share = args.max_checkpoints / shares;
    if checkpoint_share < 2 { return Err(CandidateError::Arguments); }
    let reserved_checkpoints = checkpoint_share.checked_mul(shares).ok_or(CandidateError::Arguments)?;
    let result_bytes = limits.result_bytes.checked_mul(samples.samples)
        .and_then(|n| n.checked_add(8192)).ok_or(CandidateError::Arguments)?;
    let encoding = args.input_encoding.workspace_bytes(args.max_input_bytes, limits.max_prompt_tokens)?;
    let preparation_floor = sum(&[128 * MIB, args.max_input_bytes as u64 * 32,
        (result_bytes as u64).checked_mul(2).ok_or(CandidateError::Arguments)?, encoding])?;
    if limits.preparation_bytes < preparation_floor { return Err(CandidateError::Arguments); }
    let preparation = Int8Work::for_sequence(0, limits.max_prompt_tokens, 0)
        .map_err(|_| CandidateError::Arguments)?;
    let rows = args.max_new_tokens.checked_mul(NANBEIGE_VOCAB_SIZE).ok_or(CandidateError::Arguments)?;
    let continuation = Int8Work::for_sequence(limits.max_prompt_tokens, args.max_new_tokens - 1, rows)
        .map_err(|_| CandidateError::Arguments)?;
    let mut work = preparation.checked_add(repeat_work(continuation, samples.samples)?)
        .map_err(|_| CandidateError::Arguments)?;
    for (target, requested) in [
        (&mut work.forward_positions, samples.max_total_forward_positions),
        (&mut work.projected_logits, samples.max_total_projected_logits),
        (&mut work.attention_pairs, samples.max_total_attention_pairs),
        (&mut work.projections.dot_products, samples.max_total_dot_products),
        (&mut work.projections.multiply_accumulates, samples.max_total_multiply_accumulates),
    ] {
        if let Some(value) = requested {
            if value == 0 { return Err(CandidateError::Arguments); }
            *target = (*target).min(value);
        }
    }
    // Conservative complete storage before private input/model IO. The exact
    // hosted quotes are checked again after the bounded prompt is compiled.
    // The caller's preparation owns all staging. Prefix and plan owners each
    // have a separate bounded metadata margin, additional to host allocator
    // headroom; decoder and output payloads are never hidden in those margins.
    let prefix = Int8Prefix::requirements(limits.max_prompt_tokens, PAGE_TOKENS)
        .map_err(|_| CandidateError::Arguments)?;
    let native = Int8MemoryRequirement::for_context(args.context_tokens)
        .map_err(|_| CandidateError::Arguments)?;
    let suffix_kv = (args.max_new_tokens as u64 - 1).checked_mul(KV_BYTES_PER_TOKEN as u64)
        .ok_or(CandidateError::Arguments)?;
    let outputs = output_reservation(args)?.checked_mul(samples.samples as u64)
        .ok_or(CandidateError::Arguments)?;
    let peak = sum(&[model_bytes(limits)?, limits.preparation_bytes,
        prefix.peak_bytes(), ALLOCATOR_BYTES * 2, OWNER_PAYLOAD_BOUND,
        suffix_kv, native.rope_bytes, native.scratch_payload_bound, SAMPLER_BYTES,
        ALLOCATOR_BYTES, OWNER_PAYLOAD_BOUND, outputs, 65_536])?;
    if peak > limits.memory_bytes { return Err(CandidateError::Arguments); }
    Ok((limits, Bounds { result_bytes, work, checkpoint_share, reserved_checkpoints }))
}

pub(super) fn model_bytes(limits: Limits) -> Result<u64, CandidateError> {
    sum(&[limits.weight_bytes, 128 * MIB, ALLOCATOR_BYTES, 65_536, 64 * 1024])
}
pub(super) fn output_reservation(args: &CandidateArgs) -> Result<u64, CandidateError> {
    sum(&[(args.max_output_bytes as u64).checked_mul(4).ok_or(CandidateError::Arguments)?,
        (args.max_new_tokens as u64).checked_mul(8).ok_or(CandidateError::Arguments)?, 4096])
}
pub(super) fn sum(values: &[u64]) -> Result<u64, CandidateError> {
    values.iter().try_fold(0_u64, |total, &value| total.checked_add(value)).ok_or(CandidateError::Arguments)
}
pub(super) fn repeat_work(work: Int8Work, count: usize) -> Result<Int8Work, CandidateError> {
    let count = u64::try_from(count).map_err(|_| CandidateError::Arguments)?;
    let multiply = |value: u64| value.checked_mul(count).ok_or(CandidateError::Arguments);
    Ok(Int8Work { forward_positions: multiply(work.forward_positions)?,
        projected_logits: multiply(work.projected_logits)?, attention_pairs: multiply(work.attention_pairs)?,
        projections: crate::native_engine::portable_int8::ProjectionWork {
            dot_products: multiply(work.projections.dot_products)?,
            multiply_accumulates: multiply(work.projections.multiply_accumulates)? } })
}
pub(super) fn fits(work: Int8Work, ceiling: Int8Work) -> bool {
    work.forward_positions <= ceiling.forward_positions && work.projected_logits <= ceiling.projected_logits
        && work.attention_pairs <= ceiling.attention_pairs && work.projections.fits(ceiling.projections)
}

pub(super) fn execute(task: Task, args: CandidateArgs, samples: Args,
    input: &mut impl Read, output: &mut impl Write) -> Result<(), CandidateError> {
    let (limits, bounds) = admit(&args, samples)?;
    #[cfg(feature = "asupersync-runtime")]
    { runtime::text_samples::execute(task, args, samples, limits, bounds, input, output) }
    #[cfg(not(feature = "asupersync-runtime"))]
    { let _ = (task, limits, bounds, input, output); Err(CandidateError::Unavailable) }
}

#[cfg(test)] mod tests;
