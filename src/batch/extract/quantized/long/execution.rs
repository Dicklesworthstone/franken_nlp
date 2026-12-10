//! One native engine/control, ordered immutable values and independently lifted fields.
use super::*;
use std::cell::RefCell;
use crate::native_engine::strict_int8::prefill::Int8PrefillLimits;

impl PreparedInt8ExtractionMap<'_> {
    fn preflight_driver<D: Driver>(&self, admitted: &[ExecutionIdentity], driver: &D) -> Result<(), Int8SourceMapError> {
        if self.plans.is_empty() || self.plans.len() != admitted.len() || self.plans.len() != self.expected.chunks
            || self.chunks.chunks().len() != self.plans.len() { return Err(Int8SourceMapError::Admission); }
        for ((plan, identity), chunk) in self.plans.iter().zip(admitted).zip(self.chunks.chunks()) {
            plan.verify_identity(identity).map_err(Int8SourceError::from)?;
            if plan.source().text() != chunk.text() { return Err(Int8SourceMapError::Admission); }
            // Check even the FINAL chunk's full resident KV reservation before
            // the first forward. Caller identities cannot waive native capacity.
            preflight(plan, driver).map_err(batch_error)?;
        }
        Ok(())
    }
    pub fn execute_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary, control: &mut C)
        -> Result<Int8ExtractionMapRun, Int8SourceMapError> {
        self.execute_with_driver(admitted, NativeDriver { engine, vocabulary, prefill: None }, control)
    }
    /// Bounded prompt morsels for every exact-schema chunk. The caller owns
    /// one additional prefill reservation across the entire document; neither
    /// model work, source verification nor mask allowances renew per chunk.
    /// The same sealed plans, finalizers and original-coordinate checks apply.
    pub fn execute_layer_major_with_control<C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        engine: &mut StrictInt8Engine<'_>, vocabulary: &ExtractionVocabulary,
        prefill: Int8PrefillLimits, control: &mut C) -> Result<Int8ExtractionMapRun, Int8SourceMapError> {
        step(control)?;
        prefill.validate().map_err(|_| Int8SourceMapError::InvalidLimits)?;
        self.execute_with_driver(admitted, NativeDriver { engine, vocabulary, prefill: Some(prefill) }, control)
    }
    // Private fault-injection seam only; public execution always owns the real
    // native extraction driver and cannot accept a fabricated map result.
    pub(super) fn execute_with_driver<D: Driver, C: DecodeStepControl>(self, admitted: &[ExecutionIdentity],
        driver: D, control: &mut C) -> Result<Int8ExtractionMapRun, Int8SourceMapError> {
        step(control)?;
        self.preflight_driver(admitted, &driver)?;
        let control = RefCell::new(control);
        let mut task = Executor { plans: &self.plans, admitted, driver, control: &control,
            next: 0, work: Int8Work::default(), masks: 0, remaining: self.limits.verification,
            mask_budget: ExtractionMaskBudget { per_mask: self.limits.mapping.mask_limits,
                max_visits_per_item: self.limits.mapping.mask_visits_per_chunk,
                max_visits_per_run: self.limits.mapping.max_mask_visits } };
        let mut cancelled = None;
        let mapped = mapreduce::execute(&self.chunks, &mut task, self.limits.mapping.reduction, || {
            match step(&mut **control.borrow_mut()) {
                Ok(()) => Ok(()), Err(error) => { cancelled = Some(error); Err(MapReduceError::Cancelled) }
            }
        });
        if let Some(error) = cancelled { return Err(error.into()); }
        let mapped = mapped.map_err(Int8SourceMapError::Reduction)?;
        step(&mut **control.borrow_mut())?;
        if task.next != self.expected.chunks || !task.driver.clean() { return Err(Int8SourceError::InvalidResult.into()); }
        complete(self.expected, self.limits.verification, task.remaining, task.work, task.masks,
            mapped, self.max_result_bytes(), &mut **control.borrow_mut())
    }
}

struct Executor<'a, 'c, D, C> {
    plans: &'a [PreparedInt8BatchExtraction], admitted: &'a [ExecutionIdentity], driver: D,
    control: &'a RefCell<&'c mut C>, next: usize, work: Int8Work, masks: u64,
    remaining: GroundingBudget, mask_budget: ExtractionMaskBudget,
}
impl<D: Driver, C: DecodeStepControl> MapReduceTask for Executor<'_, '_, D, C> {
    type Value = ExtractionMapValue;
    type Error = Int8SourceError;
    fn policy(&self) -> ReductionPolicy { policy() }
    fn map_batch(&mut self, chunks: &[SourceChunk<'_>]) -> Result<Vec<MapOutput<Self::Value>>, Int8SourceError> {
        let mut output = Vec::new();
        output.try_reserve_exact(chunks.len()).map_err(|_| ExtractError::AllocationRefused)?;
        for chunk in chunks {
            let mut control = self.control.borrow_mut();
            step(&mut **control)?;
            if chunk.id() != self.next { return Err(Int8SourceError::InvalidResult); }
            let plan = self.plans.get(chunk.id()).ok_or(Int8SourceError::InvalidResult)?;
            let identity = self.admitted.get(chunk.id()).ok_or(Int8SourceError::InvalidResult)?;
            let native = self.driver.execute(plan, identity, plan.budget(self.mask_budget), &mut **control)?;
            if !self.driver.clean() { return Err(Int8SourceError::InvalidResult); }
            self.work = add_work(self.work, native.model_work).ok_or(Int8SourceError::InvalidResult)?;
            self.masks = self.masks.checked_add(native.result.output.mask_node_visit_charge).ok_or(Int8SourceError::InvalidResult)?;
            output.push(map_output(chunk, plan, native, self.mask_budget.max_visits_per_item,
                &mut self.remaining, &mut **control)?);
            self.next += 1;
            step(&mut **control)?;
        }
        Ok(output)
    }
    fn reduce(&mut self, input: ReduceInput<'_, Self::Value>) -> Result<Self::Value, Int8SourceError> {
        reduce(input, &mut **self.control.borrow_mut())
    }
}

pub(super) fn policy() -> ReductionPolicy {
    ReductionPolicy { id: "lossless-independent-schema-values-source-order-v1", may_discard_information: false }
}

/// Both schedules retain the same sealed task finalizer and original-source
/// occurrence checks. Selected heads change admitted work, never semantics.
pub(super) fn map_output<C: DecodeStepControl>(chunk: &SourceChunk<'_>,
    plan: &PreparedInt8BatchExtraction, native: Int8ExtractRun, mask_cap: u64,
    remaining: &mut GroundingBudget, control: &mut C)
    -> Result<MapOutput<ExtractionMapValue>, Int8SourceError> {
    step(control)?;
    if plan.source().text() != chunk.text() || plan.source().total_token_count() != chunk.tokens()
        || !fits(native.model_work, plan.planned_work())
        || native.result.output.mask_node_visit_charge > mask_cap {
        return Err(Int8SourceError::InvalidResult);
    }
    // Recompute exact schema/JSON/field/EOS invariants from the genuine plan.
    plan.plan.verify_completed(&native)?;
    let fields = original_fields(chunk, &native.result.source_fields, remaining, control)?;
    step(control)?;
    Ok(MapOutput { chunk_id: chunk.id(), value: ExtractionMapValue { chunks: vec![Arc::new(MappedExtractionChunk {
        chunk_id: chunk.id(), source_span: chunk.span(), native, original_fields: fields })] } })
}

pub(super) fn reduce<C: DecodeStepControl>(input: ReduceInput<'_, ExtractionMapValue>, control: &mut C)
    -> Result<ExtractionMapValue, Int8SourceError> {
    step(control)?;
    let count = input.children.iter().try_fold(0_usize, |n, child| n.checked_add(child.value().chunks.len()))
        .ok_or(Int8SourceError::InvalidResult)?;
    let mut chunks = Vec::new(); chunks.try_reserve_exact(count).map_err(|_| ExtractError::AllocationRefused)?;
    let mut next = input.children.first().ok_or(Int8SourceError::InvalidResult)?.chunk_range().start;
    for child in input.children {
        if child.chunk_range().start != next { return Err(Int8SourceError::InvalidResult); }
        for chunk in &child.value().chunks {
            step(control)?;
            if chunk.chunk_id != next { return Err(Int8SourceError::InvalidResult); }
            chunks.push(Arc::clone(chunk)); next += 1;
        }
        if child.chunk_range().end != next { return Err(Int8SourceError::InvalidResult); }
    }
    step(control)?;
    Ok(ExtractionMapValue { chunks })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn complete<C: DecodeStepControl>(expected: Int8ExtractionMapPreflight,
    total: GroundingBudget, remaining: GroundingBudget, work: Int8Work, masks: u64,
    mapped: MapReduceResult<ExtractionMapValue>, cap: u64, control: &mut C)
    -> Result<Int8ExtractionMapRun, Int8SourceMapError> {
    step(control)?;
    let execution = if expected.selected_rows.is_some() { INT8_EXTRACTION_MAP_SELECTED_EXECUTION }
        else { INT8_EXTRACTION_MAP_EXECUTION };
    let mut run = Int8ExtractionMapRun { schema_version: 1, execution,
        numerics_profile: STRICT_INT8_PROFILE, semantics: SEMANTICS, grounding: expected.grounding,
        planned_model_work: expected.work, model_work: work, reserved_mask_node_visits: expected.masks,
        mask_node_visit_charge: masks, verification_used: ExtractionMapVerification {
            fields: total.max_fields.checked_sub(remaining.max_fields).ok_or(Int8SourceMapError::WorkLimit)?,
            matches: total.max_matches.checked_sub(remaining.max_matches).ok_or(Int8SourceMapError::WorkLimit)?,
            scan_steps: total.max_scan_steps.checked_sub(remaining.max_scan_steps).ok_or(Int8SourceMapError::WorkLimit)? },
        untrusted_fields: ["mapped.root.value"], mapped,
        request_binding: expected.request_binding, result_binding: [0; 32] };
    run.result_binding = result_binding(&run, cap, control)?;
    expected.verify_completed_with_control(&run, control)?;
    check_size(&run, cap).map_err(Int8SourceError::from)?;
    step(control)?;
    Ok(run)
}

fn original_fields<C: DecodeStepControl>(chunk: &SourceChunk<'_>, fields: &[SourceFieldEvidence],
    remaining: &mut GroundingBudget, control: &mut C) -> Result<Vec<SourceFieldEvidence>, Int8SourceError> {
    let mut output = Vec::new(); output.try_reserve_exact(fields.len()).map_err(|_| ExtractError::AllocationRefused)?;
    for field in fields {
        step(control)?;
        remaining.max_fields = remaining.max_fields.checked_sub(1).ok_or(ExtractError::OutputBudgetExceeded)?;
        let first = field.spans.first().ok_or(Int8SourceError::InvalidResult)?;
        let text = chunk.text().get(first.byte_start..first.byte_end).ok_or(Int8SourceError::InvalidResult)?;
        let mut spans = scan_occurrences_with_checkpoints(chunk.text(), text, remaining, || step(control))
            .map_err(|error| match error {
            GroundingScanError::Checkpoint(error) => error,
            GroundingScanError::Verification(error) => match error {
                FieldGroundingError::AllocationRefused => Int8SourceError::from(ExtractError::AllocationRefused),
                FieldGroundingError::FieldBudget | FieldGroundingError::MatchBudget | FieldGroundingError::WorkBudget =>
                    Int8SourceError::from(ExtractError::OutputBudgetExceeded),
                _ => Int8SourceError::InvalidResult,
            },
        })?;
        if spans != field.spans || field.occurrence != (if spans.len() == 1 {
            SourceOccurrence::Anchored } else { SourceOccurrence::Ambiguous }) { return Err(Int8SourceError::InvalidResult); }
        let origin = chunk.span();
        for span in &mut spans {
            step(control)?;
            // Empty verbatim strings legitimately name scalar boundaries. Keep
            // those zero-length spans rather than dropping evidence or guessing.
            span.byte_start = span.byte_start.checked_add(origin.byte_start).ok_or(Int8SourceError::InvalidResult)?;
            span.byte_end = span.byte_end.checked_add(origin.byte_start).ok_or(Int8SourceError::InvalidResult)?;
            span.scalar_start = span.scalar_start.checked_add(origin.scalar_start).ok_or(Int8SourceError::InvalidResult)?;
            span.scalar_end = span.scalar_end.checked_add(origin.scalar_start).ok_or(Int8SourceError::InvalidResult)?;
            if span.byte_end > origin.byte_end || span.scalar_end > origin.scalar_end { return Err(Int8SourceError::InvalidResult); }
        }
        let mut pointer = String::new(); pointer.try_reserve_exact(field.json_pointer.len()).map_err(|_| ExtractError::AllocationRefused)?;
        pointer.push_str(&field.json_pointer);
        output.push(SourceFieldEvidence { json_pointer: pointer, occurrence: field.occurrence, spans });
    }
    step(control)?;
    Ok(output)
}
pub(super) fn statistics<C: DecodeStepControl>(value: &ExtractionMapValue, control: &mut C)
    -> Result<(Int8Work, u64, usize, usize), Int8SourceError> {
    let (mut work, mut masks, mut fields, mut spans) = (Int8Work::default(), 0_u64, 0_usize, 0_usize);
    for chunk in value.chunks() {
        step(control)?;
        work = add_work(work, chunk.native.model_work).ok_or(Int8SourceError::InvalidResult)?;
        masks = masks.checked_add(chunk.native.result.output.mask_node_visit_charge).ok_or(Int8SourceError::InvalidResult)?;
        fields = fields.checked_add(chunk.original_fields.len()).ok_or(Int8SourceError::InvalidResult)?;
        for field in &chunk.original_fields {
            step(control)?;
            spans = spans.checked_add(field.spans.len()).ok_or(Int8SourceError::InvalidResult)?;
        }
    }
    Ok((work, masks, fields, spans))
}
