//! Top-k conditioned draws in original token coordinates. Narrow ranks fit
//! on the stack; wider heaps reuse admitted rank storage across decode steps.

use std::collections::BinaryHeap;

use super::*;

#[derive(Clone, Copy)]
struct Entry(RankedToken);
impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering { rank_order(self.0, other.0) }
}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool { self.cmp(other).is_eq() }
}
impl Eq for Entry {}

// Initially the processed logit, then its softmax numerator. The original
// ID stays attached as both top-k paths consume these rows in rank order.
#[derive(Clone, Copy, Default)]
struct DrawRow { token_id: usize, value: f64 }

impl From<RankedToken> for DrawRow {
    fn from(token: RankedToken) -> Self {
        Self { token_id: token.token_id, value: f64::from(token.logit) }
    }
}

impl TopK {
    pub(crate) fn select_top_p_with_control<C: DecodeStepControl + ?Sized>(&self, top_p: f64,
        uniform: f64, control: &mut C, step: usize) -> Result<usize, SamplerError> {
        let mut polls = SamplingCheckpoints::new(control, step);
        polls.checkpoint()?;
        let mut stack = [DrawRow::default(); MAX_TOP_K];
        let rows = &mut stack[..self.as_slice().len()];
        for (row, token) in rows.iter_mut().zip(self.as_slice().iter().rev()) {
            *row = DrawRow::from(*token);
        }
        draw_from_top(rows, top_p, uniform, &mut polls)
    }
}

pub(crate) struct WideTopK {
    width: usize,
    // The worst retained token is at the root.
    heap: BinaryHeap<Entry>,
    // Popping the heap fills this buffer from worst to best.
    ranked: Vec<DrawRow>,
}

impl WideTopK {
    pub(crate) fn workspace_bytes(width: usize) -> Option<u64> {
        u64::try_from(width).ok()?.checked_mul((size_of::<Entry>() + size_of::<DrawRow>()) as u64)
    }

    pub(crate) fn new(width: usize) -> Result<Self, SamplerError> {
        let mut heap = BinaryHeap::new();
        heap.try_reserve_exact(width).map_err(|_| SamplerError::Allocation)?;
        let mut ranked = Vec::new();
        ranked.try_reserve_exact(width).map_err(|_| SamplerError::Allocation)?;
        Ok(Self { width, heap, ranked })
    }

    pub(crate) fn clear(&mut self) {
        self.heap.clear();
        self.ranked.clear();
    }

    pub(crate) fn offer(&mut self, token_id: u32, logit: f32) {
        let candidate = Entry(RankedToken { token_id: token_id as usize, logit });
        if self.heap.len() < self.width {
            self.heap.push(candidate);
        } else if let Some(mut worst) = self.heap.peek_mut() && candidate < *worst {
            *worst = candidate;
        }
    }

    pub(crate) fn select<C: DecodeStepControl + ?Sized>(&mut self, top_p: f64, uniform: f64,
        control: &mut C, step: usize) -> Result<usize, SamplerError> {
        let mut polls = SamplingCheckpoints::new(control, step);
        polls.checkpoint()?;
        while let Some(entry) = self.heap.pop() {
            polls.visit()?;
            self.ranked.push(DrawRow::from(entry.0));
        }
        draw_from_top(&mut self.ranked, top_p, uniform, &mut polls)
    }
}

// The physical rows run worst to best. Keep every floating-point sum in best
// to worst order. p=1 samples the normalized weights directly, while a
// truncated nucleus renormalizes by its exact crossing mass.
fn draw_from_top<C: DecodeStepControl + ?Sized>(rows: &mut [DrawRow], top_p: f64,
    uniform: f64, polls: &mut SamplingCheckpoints<'_, C>) -> Result<usize, SamplerError> {
    let maximum = rows.last().ok_or(SamplerError::EmptyLogits)?.value;
    if !(top_p > 0.0 && top_p <= 1.0) { return Err(SamplerError::InvalidTopP); }
    validate_uniform(uniform)?;
    let mut normalizer = 0.0;
    for row in rows.iter_mut().rev() {
        polls.visit()?;
        row.value = (row.value - maximum).exp();
        normalizer += row.value;
    }
    let mut retained = rows.len();
    let mut mass = 1.0;
    if top_p < 1.0 {
        mass = 0.0;
        retained = 0;
        for row in rows.iter().rev() {
            polls.visit()?;
            mass += row.value / normalizer;
            retained += 1;
            if mass >= top_p { break; }
        }
    }
    let mut cumulative = 0.0;
    let mut selected = rows[rows.len() - retained].token_id;
    for row in rows.iter().rev().take(retained) {
        polls.visit()?;
        cumulative += (row.value / normalizer) / mass;
        if uniform < cumulative {
            selected = row.token_id;
            break;
        }
    }
    polls.checkpoint()?;
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranked_draw_matches_reference_at_conditional_cdf_boundaries() {
        struct Continue;
        impl DecodeStepControl for Continue {
            fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
        }
        let logits = [-1000.0, -0.0, 0.0, 3.0, -5.0, 3.0, 2.0, -1000.0, -1.0];
        let top = TopK::select(&logits, logits.len()).unwrap();
        let ranked: Vec<_> = top.as_slice().iter().map(|entry| entry.logit()).collect();
        for p in [0.000001, 0.5, 0.95, 1.0] {
            let reference = Nucleus::exact_top_p(&ranked, p).unwrap();
            let mut probes = vec![0.0, f64::from_bits(1.0_f64.to_bits() - 1)];
            let mut cdf = 0.0;
            for entry in reference.as_slice() {
                cdf += if p == 1.0 { entry.probability() } else { entry.probability() / reference.cutoff_mass() };
                if cdf > 0.0 && cdf < 1.0 {
                    probes.push(f64::from_bits(cdf.to_bits() - 1));
                    probes.push(cdf);
                }
            }
            for u in probes {
                let expected = if p == 1.0 { top.select_uniform(u).unwrap() } else {
                    top.as_slice()[reference.select_uniform(u).unwrap()].token_id()
                };
                assert_eq!(top.select_top_p_with_control(p, u, &mut Continue, 0), Ok(expected));
                let mut wide = WideTopK::new(logits.len()).unwrap();
                for (id, &logit) in logits.iter().enumerate() { wide.offer(id as u32, logit); }
                assert_eq!(wide.select(p, u, &mut Continue, 0), Ok(expected));
            }
        }
    }

    #[test]
    fn cancellation_during_ranking_does_not_contaminate_the_next_step() {
        struct StopAfter(usize);
        impl DecodeStepControl for StopAfter {
            fn checkpoint(&mut self, step: usize) -> Option<DecodeCancellationKind> {
                assert_eq!(step, 2);
                self.0 = self.0.saturating_sub(1);
                (self.0 == 0).then_some(DecodeCancellationKind::Deadline)
            }
        }
        let mut wide = WideTopK::new(1024).unwrap();
        for id in 0..2048 { wide.offer(id, id as f32); }
        assert_eq!(wide.select(1.0, 0.5, &mut StopAfter(2), 2),
            Err(SamplerError::Cancelled(DecodeCancellationKind::Deadline)));
        assert!(!wide.ranked.is_empty() && !wide.heap.is_empty());
        wide.clear();
        wide.offer(17, 0.0);
        assert_eq!(wide.select(0.95, 0.5, &mut StopAfter(usize::MAX), 2), Ok(17));
    }
}
