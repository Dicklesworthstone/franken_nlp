//! Task finalization for explicitly retained, exact prompt samples.
//!
//! The native output must still pass the ordinary tokenizer, UTF-8, stop,
//! processor, raw-score and addressed-sample checks. Only physical forward
//! accounting differs: preparation belongs to the retained prefix owner.

use super::*;

impl PreparedInt8Chat {
    /// Internal composition receives only the actual hosted native output.
    /// A wire value cannot obtain public task authority through this method.
    pub(crate) fn finish_prefix_sample(&self, raw: Int8GenerationRun,
        sample_index: u64, retained: usize, control: &mut impl DecodeStepControl)
        -> Result<Int8ChatResult, Int8ChatError> {
        let next = raw.sequence.token_ids.len();
        completion_checkpoint(control, next)?;
        if raw.schema_version != 1 || retained == 0 || retained > self.native.prompt_tokens() {
            return Err(Int8ChatError::WorkMismatch);
        }
        let positions = usize::try_from(raw.sequence.native_work.forward_positions)
            .map_err(|_| Int8ChatError::WorkMismatch)?;
        let rows = usize::try_from(raw.sequence.native_work.projected_logits)
            .map_err(|_| Int8ChatError::WorkMismatch)?;
        let expected = Int8Work::for_sequence(retained, positions, rows)
            .map_err(|_| Int8ChatError::WorkMismatch)?;
        if raw.model_work != expected { return Err(Int8ChatError::WorkMismatch); }
        let model_work = raw.model_work;
        let result = ChatCompletion { task: &self.task, tokenizer: &self.tokenizer,
            options: self.native.options(), sample_index,
            prompt_tokens: self.native.prompt_tokens(),
            max_forward_positions: self.native.planned_work().forward_positions,
            backend: ChatBackend::Int8 }.finish_retained(raw.sequence, retained, control)?;
        let output = Int8ChatResult { schema_version: 1, result, model_work };
        bounds::result(&output, self.task.ir().budget().max_output_bytes, control, next)?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_engine::generation::quantized::INT8_PREFIX_GENERATION_VERSION;
    use crate::native_engine::strict_int8::STRICT_INT8_PROFILE;

    fn completion(plan: &PreparedInt8Chat, eos: u32, sample: u64) -> Int8GenerationRun {
        Int8GenerationRun { schema_version: 1,
            sequence: GeneratedSequence { schema_version: 1,
                execution: INT8_PREFIX_GENERATION_VERSION.to_owned(),
                numerics_profile: STRICT_INT8_PROFILE.to_owned(), request_seq: sample + 1,
                sample_index: sample, token_ids: vec![eos], content_bytes: Vec::new(),
                finish_reason: GenerationFinish::Eos, effective_seed: None,
                token_logprobs: None, logprob_score_space: None,
                native_work: GenerationWork { forward_positions: 0,
                    projected_logits: NANBEIGE_VOCAB_SIZE as u64, sampled_steps: 0 } },
            model_work: Int8Work::for_sequence(plan.native.prompt_tokens(), 0, NANBEIGE_VOCAB_SIZE).unwrap() }
    }

    #[test]
    fn a_complete_retained_prompt_finishes_without_inventing_a_forward() {
        let (planner, eos) = super::super::tests::fixture();
        let plan = planner.plan_generate(&super::super::tests::request(eos)).unwrap();
        let retained = plan.native.prompt_tokens();
        let raw = completion(&plan, eos, 7);
        assert!(plan.finish(raw.clone(), &mut PlanningContinue).is_err());
        let result = plan.finish_prefix_sample(raw, 7, retained, &mut PlanningContinue).unwrap();
        assert_eq!(result.result.sample_index, 7);
        assert_eq!(result.result.request_seq, 8);
        assert_eq!(result.result.native_work.forward_positions, 0);
        assert_eq!(result.model_work.forward_positions, 0);
        assert_eq!(result.model_work.attention_pairs, 0);
        assert_eq!(result.result.execution, INT8_PREFIX_GENERATION_VERSION);
    }

    #[test]
    fn retained_finalization_refuses_relabelled_work_sample_or_content() {
        let (planner, eos) = super::super::tests::fixture();
        let plan = planner.plan_generate(&super::super::tests::request(eos)).unwrap();
        let retained = plan.native.prompt_tokens();
        for axis in 0..7 {
            let mut raw = completion(&plan, eos, 3);
            match axis {
                0 => raw.sequence.execution = crate::native_engine::generation::quantized::INT8_GENERATION_VERSION.to_owned(),
                1 => raw.sequence.sample_index = 4,
                2 => raw.sequence.content_bytes.push(b'X'),
                3 => raw.sequence.native_work.forward_positions = retained as u64,
                4 => raw.model_work.attention_pairs = 1,
                5 => raw.sequence.effective_seed = Some("00".repeat(32)),
                _ => raw.sequence.token_logprobs = Some(vec![-0.5]),
            }
            assert!(plan.finish_prefix_sample(raw, 3, retained, &mut PlanningContinue).is_err());
        }
        for wrong in [0, retained + 1] {
            assert!(plan.finish_prefix_sample(completion(&plan, eos, 3), 3, wrong, &mut PlanningContinue).is_err());
        }
    }

    #[test]
    fn every_selected_terminal_cause_wins_before_prefix_finalization() {
        struct Stop(DecodeCancellationKind);
        impl DecodeStepControl for Stop {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { Some(self.0) }
        }
        use DecodeCancellationKind::*;
        let (planner, eos) = super::super::tests::fixture();
        let plan = planner.plan_generate(&super::super::tests::request(eos)).unwrap();
        for cause in [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
            ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit] {
            let error = plan.finish_prefix_sample(completion(&plan, eos, 0), 0,
                plan.native.prompt_tokens(), &mut Stop(cause)).err().unwrap();
            assert_eq!(error.cancellation(), Some(cause));
        }
    }
}
