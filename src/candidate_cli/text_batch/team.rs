//! Admit the simultaneously live cohort and fixed CPU team before private IO.
use super::*;
use crate::native_engine::{portable_int8::batch::MAX_BATCH_ROWS,
    strict_int8::prefill::Int8PrefillLimits};

impl TextBatchCommand {
    pub(super) fn admit_cohort_team(&self, mut limits: Limits) -> Result<Limits, CandidateError> {
        if limits.compute.threads == 1 { return Ok(limits); }
        // The serial-record route has no team. Requiring an explicit cohort
        // prevents accepting a physical execution option that would be ignored.
        let queued = self.cohort_rows.ok_or(CandidateError::Arguments)?;
        let (resident, prefill) = self.team_geometry(queued)?;
        limits.compute = self.common.compute.admit_prefill(self.runtime_projection_capacity()?)?;
        if cohort_peak_bytes(self, limits, queued, resident, prefill)? > limits.memory_bytes {
            return Err(CandidateError::Arguments);
        }
        Ok(limits)
    }

    /// Capacity used only to verify the runtime's physical worker quote. It
    /// does not select a prompt schedule or change generation policy. Cohort
    /// decode may need more activation rows than an explicit prompt morsel.
    pub(in crate::candidate_cli) fn runtime_projection_capacity(&self)
        -> Result<Option<Int8PrefillLimits>, CandidateError> {
        if self.common.compute.threads() == 1 { return self.common.policy.prefill(); }
        let queued = self.cohort_rows.ok_or(CandidateError::Arguments)?;
        let (resident, prefill) = self.team_geometry(queued)?;
        let rows = resident.max(prefill.map_or(1, |limits| limits.max_batch_rows));
        Ok(Some(Int8PrefillLimits { max_batch_rows: rows,
            max_extra_scratch_bytes: Int8PrefillLimits::required_extra_scratch_bytes(rows)
                .map_err(|_| CandidateError::Arguments)? }))
    }

    fn team_geometry(&self, queued: usize) -> Result<(usize, Option<Int8PrefillLimits>), CandidateError> {
        if queued == 0 || queued > MAX_BATCH_ROWS { return Err(CandidateError::Arguments); }
        match self.refill_strategy(queued)? {
            Some((active, prefill)) => Ok((active, Some(prefill))),
            None => Ok((queued, self.common.policy.prefill()?)),
        }
    }
}

fn cohort_peak_bytes(command: &TextBatchCommand, limits: Limits, queued: usize,
    resident: usize, prefill: Option<Int8PrefillLimits>) -> Result<u64, CandidateError> {
    if queued == 0 || queued > MAX_BATCH_ROWS || resident == 0 || resident > queued {
        return Err(CandidateError::Arguments);
    }
    // A refilling slot may hold any queued context. The entire queued output
    // and BOTH caller/transferred preparation reservations remain live even
    // when the native KV/sampler set is smaller than the input window.
    let contexts = [command.common.context_tokens; MAX_BATCH_ROWS];
    let native = Int8MemoryRequirement::for_cohort(&contexts[..resident])
        .map_err(|_| CandidateError::Arguments)?;
    let result_bytes = (limits.result_bytes as u64).checked_mul(queued as u64)
        .and_then(|bytes| bytes.checked_add(4096)).ok_or(CandidateError::Arguments)?;
    let output_tokens = (command.common.max_new_tokens as u64).checked_mul(queued as u64)
        .ok_or(CandidateError::Arguments)?;
    let sampler_bytes = SAMPLER_BYTES.checked_mul(resident as u64).ok_or(CandidateError::Arguments)?;
    let packed = prefill.map(Int8PrefillLimits::validate).transpose()
        .map_err(|_| CandidateError::Arguments)?.unwrap_or(0);
    compute::request_peak_bytes(limits, native, result_bytes, output_tokens, sampler_bytes,
        limits.preparation_bytes)?.checked_add(packed).ok_or(CandidateError::Arguments)
}

#[cfg(test)] mod tests {
    use super::*;
    use crate::native_engine::strict_int8::projection::int8_team_workspace_bytes_with_prefill;
    fn command(extra: &[&str]) -> TextBatchCommand {
        let mut args = vec!["text-batch", "--model", "local.fnlpq", "--memory-mib", "32768",
            "--context-tokens", "128", "--max-new-tokens", "16", "--preparation-mib", "512"];
        args.extend_from_slice(extra);
        TextBatchCommand::from_matches(&definition().try_get_matches_from(args).unwrap()).unwrap()
    }

    #[test]
    fn physical_team_admission_covers_live_documents_and_total_packed_rows() {
        for (queued, active, packed, expected) in [
            (4, None, None, 4), (8, None, Some(3), 8), (3, None, Some(8), 8),
            (8, Some(2), None, 2), (8, Some(2), Some(5), 5), (8, Some(4), Some(1), 4),
        ] {
            for width in [2, 7, 64] {
                let width_text = width.to_string(); let queued_text = queued.to_string();
                let mut selected = command(&["--compute-threads", &width_text, "--cohort-rows", &queued_text]);
                selected.active_rows = active;
                if let Some(rows) = packed {
                    // Parse the real policy rather than fabricating its private fields.
                    let rows_text = rows.to_string();
                    let policy = command(&["--prefill-rows", &rows_text]);
                    selected.common.policy = policy.common.policy;
                }
                let limits = selected.validate().unwrap();
                assert_eq!(limits.compute.threads, width);
                assert_eq!(limits.compute.workspace_bytes,
                    int8_team_workspace_bytes_with_prefill(width, expected).unwrap());
                assert_eq!(limits.compute, selected.common.compute.admit_prefill(
                    selected.runtime_projection_capacity().unwrap()).unwrap());
            }
        }
    }

    #[test]
    fn complete_peak_keeps_queued_results_and_both_preparation_owners() {
        let selected = command(&["--compute-threads", "4", "--cohort-rows", "8", "--active-rows", "2"]);
        let mut limits = selected.validate().unwrap();
        let (resident, prefill) = selected.team_geometry(8).unwrap();
        let required = cohort_peak_bytes(&selected, limits, 8, resident, prefill).unwrap();
        limits.memory_bytes = required;
        selected.admit_cohort_team(limits).unwrap();
        limits.memory_bytes -= 1;
        assert_eq!(selected.admit_cohort_team(limits), Err(CandidateError::Arguments));
        let smaller_output = cohort_peak_bytes(&selected, limits, 2, resident, prefill).unwrap();
        assert_eq!(required - smaller_output,
            6 * (4 * limits.result_bytes as u64 + 8 * selected.common.max_new_tokens as u64));
        let mut larger = limits; larger.preparation_bytes += 1;
        assert_eq!(cohort_peak_bytes(&selected, larger, 8, resident, prefill).unwrap(), required + 2);
        larger.preparation_bytes = u64::MAX;
        assert!(cohort_peak_bytes(&selected, larger, 8, resident, prefill).is_err());
        let mut generous = prefill.unwrap(); generous.max_extra_scratch_bytes = u64::MAX;
        assert_eq!(cohort_peak_bytes(&selected, limits, 8, resident, Some(generous)).unwrap(), required);
    }

    #[test]
    fn invalid_or_unfunded_combined_team_refuses_before_input_and_output() {
        struct NoIo;
        impl Read for NoIo { fn read(&mut self, _: &mut [u8]) -> io::Result<usize> { panic!("unadmitted input") } }
        impl Write for NoIo {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> { panic!("unadmitted output") }
            fn flush(&mut self) -> io::Result<()> { panic!("unadmitted flush") }
        }
        for extra in [vec!["--compute-threads", "2"],
            vec!["--cohort-rows", "4", "--compute-threads", "0"],
            vec!["--cohort-rows", "4", "--compute-threads", "65"],
            vec!["--cohort-rows", "4", "--compute-threads", "2", "--prefill-rows", "65"],
            vec!["--cohort-rows", "4", "--compute-threads", "2", "--active-rows", "5"]] {
            assert_eq!(command(&extra).execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
        }
        let mut unfunded = command(&["--cohort-rows", "64", "--compute-threads", "4"]);
        let admitted = unfunded.validate().unwrap();
        let required = cohort_peak_bytes(&unfunded, admitted, 64, 64, None).unwrap();
        unfunded.common.memory_mib = required.div_ceil(MIB) - 1;
        assert!(unfunded.common.validate().is_ok(), "only the complete cohort exceeds this ceiling");
        assert_eq!(unfunded.execute(&mut NoIo, &mut NoIo), Err(CandidateError::Arguments));
    }

    #[test]
    fn omitted_and_explicit_serial_teams_keep_existing_limits_and_generation() {
        let baseline = command(&["--cohort-rows", "3"]);
        let serial = command(&["--cohort-rows", "3", "--compute-threads", "1"]);
        assert_eq!(baseline.validate().unwrap(), serial.validate().unwrap());
        assert_eq!(serial.validate().unwrap().compute.workspace_bytes, 0);
        let threaded = command(&["--cohort-rows", "3", "--compute-threads", "4"]);
        assert!(baseline.common.options(166_101).unwrap() == threaded.common.options(166_101).unwrap());
    }
}
