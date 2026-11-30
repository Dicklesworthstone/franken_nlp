//! Heap-backed top-k for widths beyond the stack sampler. Every legal row
//! competes in original token coordinates. Both buffers are admitted up front
//! and reused across steps, including after a cancelled selection.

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

pub(crate) struct WideTopK {
    width: usize,
    // The worst retained token is at the root.
    heap: BinaryHeap<Entry>,
    // Popping the heap fills this buffer from worst to best.
    ranked: Vec<RankedToken>,
}

impl WideTopK {
    pub(crate) fn workspace_bytes(width: usize) -> Option<u64> {
        u64::try_from(width).ok()?.checked_mul((size_of::<Entry>() + size_of::<RankedToken>()) as u64)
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
            self.ranked.push(entry.0);
        }
        let best = self.ranked.last().ok_or(SamplerError::EmptyLogits)?;
        let weight = |token: &RankedToken| (f64::from(token.logit) - f64::from(best.logit)).exp();
        // Top-k conditions first. Both sums traverse rank order, as they do
        // for the stack heap, including original-ID tie breaks and p=1.
        let mut normalizer = 0.0;
        for token in self.ranked.iter().rev() {
            polls.visit()?;
            normalizer += weight(token);
        }
        let mut retained = self.ranked.len();
        let mut mass = 1.0;
        if top_p < 1.0 {
            mass = 0.0;
            retained = 0;
            for token in self.ranked.iter().rev() {
                polls.visit()?;
                mass += weight(token) / normalizer;
                retained += 1;
                if mass >= top_p { break; }
            }
        }
        let mut cumulative = 0.0;
        let mut selected = self.ranked[self.ranked.len() - retained].token_id;
        for token in self.ranked.iter().rev().take(retained) {
            polls.visit()?;
            cumulative += (weight(token) / normalizer) / mass;
            if uniform < cumulative {
                selected = token.token_id;
                break;
            }
        }
        polls.checkpoint()?;
        Ok(selected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
