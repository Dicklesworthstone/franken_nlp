//! Immutable, directly addressable K/V pages and private continuation storage.
//!
//! Capturing copies a completed 44-slot sequence once. Forking retains one Arc
//! and allocates only the private continuation; even an incomplete final page
//! stays immutable. The eager attention reduction continues to read positions
//! in its original order through KvCache::key_at/value_at.

use std::{array, fmt, sync::Arc};

use super::{
    AlignedKvVector, KV_BYTES_PER_TOKEN, KV_ELEMENTS_PER_POSITION, KV_SLOT_COUNT,
    KvCache, KvCacheError, KvVector,
};
use super::super::decode::{DecodeCancellationKind, DecodeStepControl};

/// Layout contract for immutable, separately allocated K/V pages.
pub const KV_PREFIX_VERSION: &str = "immutable-bf16-kv-pages-v1";

/// Physical payload and owned metadata needed to retain one prefix.
///
/// Metadata includes the Arc counters, the shared owner, and the page table
/// (including all K/V Vec descriptors). Allocator bookkeeping is not portable
/// and is excluded. Each continuation separately accounts for its own handle.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvPrefixRequirements {
    /// Actual reserved K/V vector storage, including alignment.
    pub payload_bytes: u64,
    /// Shared owner and page-table storage.
    pub metadata_bytes: u64,
    total_bytes: u64,
}

impl KvPrefixRequirements {
    fn checked(payload_bytes: u64, metadata_bytes: u64) -> Result<Self, KvPrefixError> {
        let total_bytes = payload_bytes
            .checked_add(metadata_bytes)
            .ok_or(KvPrefixError::ArithmeticOverflow)?;
        Ok(Self { payload_bytes, metadata_bytes, total_bytes })
    }

    /// Sum of payload and metadata, checked before this value was constructed.
    #[must_use]
    pub const fn total_bytes(self) -> u64 {
        self.total_bytes
    }
}

/// Independent admission limits for immutable payload and its page table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvPrefixBudget {
    pub max_payload_bytes: u64,
    pub max_metadata_bytes: u64,
}

impl KvPrefixBudget {
    fn admit(self, requirements: KvPrefixRequirements) -> Result<(), KvPrefixError> {
        if requirements.payload_bytes > self.max_payload_bytes {
            return Err(KvPrefixError::PayloadBudgetExceeded {
                required: requirements.payload_bytes,
                maximum: self.max_payload_bytes,
            });
        }
        if requirements.metadata_bytes > self.max_metadata_bytes {
            return Err(KvPrefixError::MetadataBudgetExceeded {
                required: requirements.metadata_bytes,
                maximum: self.max_metadata_bytes,
            });
        }
        Ok(())
    }
}

/// Typed capture refusal; no partially captured prefix is ever returned.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KvPrefixError {
    InvalidPageTokens,
    ArithmeticOverflow,
    IncompletePosition { slot: usize },
    PayloadBudgetExceeded { required: u64, maximum: u64 },
    MetadataBudgetExceeded { required: u64, maximum: u64 },
    AllocationRefused,
    Kv(KvCacheError),
    Cancelled(DecodeCancellationKind),
}

impl fmt::Display for KvPrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidPageTokens => "immutable KV page width must be nonzero",
            Self::ArithmeticOverflow => "immutable KV allocation arithmetic overflow",
            Self::IncompletePosition { .. } => "immutable KV capture requires a completed 44-slot sequence",
            Self::PayloadBudgetExceeded { .. } => "immutable KV payload exceeds its admission budget",
            Self::MetadataBudgetExceeded { .. } => "immutable KV metadata exceeds its admission budget",
            Self::AllocationRefused => "immutable KV allocation refused",
            Self::Kv(_) => "immutable KV source refused a vector read",
            Self::Cancelled(_) => "immutable KV capture cancelled",
        })
    }
}
impl std::error::Error for KvPrefixError {}

impl From<KvCacheError> for KvPrefixError {
    fn from(value: KvCacheError) -> Self {
        Self::Kv(value)
    }
}

/// Physical bytes retained by one cache and its immutable shared prefix.
///
/// Shared fields describe the same allocation for all forks and must be charged
/// once by its owner, not once per continuation. Private fields belong to this
/// cache alone. Metadata includes the cache value and all its Vec descriptors;
/// allocator-internal bookkeeping is excluded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvCacheAllocation {
    pub shared_payload_bytes: u64,
    pub shared_metadata_bytes: u64,
    pub private_payload_bytes: u64,
    pub private_metadata_bytes: u64,
}

#[derive(Eq, PartialEq)]
struct PrefixSlot {
    keys: Vec<AlignedKvVector>,
    values: Vec<AlignedKvVector>,
}

#[derive(Eq, PartialEq)]
struct PrefixPage {
    slots: [PrefixSlot; KV_SLOT_COUNT],
}

#[derive(Eq, PartialEq)]
struct PrefixData {
    positions: usize,
    page_tokens: usize,
    pages: Vec<PrefixPage>,
    requirements: KvPrefixRequirements,
}

/// Immutable pages shared across native decoder continuations.
///
/// This handle is Send + Sync and clones in O(1). There is no interior
/// mutability, page-tail copy-on-write, or mutable view of a shared vector.
/// The model/token/route authority belongs to the engine's prefix handle;
/// this low-level storage type does not by itself authenticate a prompt.
#[derive(Clone, Eq, PartialEq)]
pub struct KvPrefix {
    data: Arc<PrefixData>,
}

impl fmt::Debug for KvPrefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvPrefix")
            .field("positions", &self.positions())
            .field("page_tokens", &self.page_tokens())
            .field("page_count", &self.page_count())
            .field("memory", &self.memory_requirements())
            .finish_non_exhaustive()
    }
}

fn bytes(count: usize, width: usize) -> Result<u64, KvPrefixError> {
    count.checked_mul(width)
        .and_then(|n| u64::try_from(n).ok())
        .ok_or(KvPrefixError::ArithmeticOverflow)
}

fn metadata_bytes(page_capacity: usize) -> Result<u64, KvPrefixError> {
    // PrefixData has no over-aligned fields; the two atomic usize counters
    // precede its value in std's Arc allocation.
    let owner = size_of::<PrefixData>()
        .checked_add(2 * size_of::<usize>())
        .ok_or(KvPrefixError::ArithmeticOverflow)?;
    bytes(page_capacity, size_of::<PrefixPage>())?
        .checked_add(u64::try_from(owner).map_err(|_| KvPrefixError::ArithmeticOverflow)?)
        .ok_or(KvPrefixError::ArithmeticOverflow)
}

fn checkpoint<C: DecodeStepControl + ?Sized>(
    control: &mut C,
    position: usize,
) -> Result<(), KvPrefixError> {
    match control.prefill_checkpoint(position) {
        Some(cause) => Err(KvPrefixError::Cancelled(cause)),
        None => Ok(()),
    }
}

impl KvPrefix {
    /// Minimum allocation quote before capture. A short final page reserves
    /// only its populated positions, rather than rounding payload to a page.
    pub fn requirements(
        positions: usize,
        page_tokens: usize,
    ) -> Result<KvPrefixRequirements, KvPrefixError> {
        if page_tokens == 0 {
            return Err(KvPrefixError::InvalidPageTokens);
        }
        let page_count = positions / page_tokens + usize::from(positions % page_tokens != 0);
        KvPrefixRequirements::checked(
            bytes(positions, KV_BYTES_PER_TOKEN)?,
            metadata_bytes(page_count)?,
        )
    }

    /// Copy a completed sequence into immutable, separately aligned K/V pages.
    ///
    /// All variable-sized allocations are fallible. Admission happens before
    /// allocation and is rechecked against actual Vec capacities. The small
    /// fixed-size Arc owner is allocated only after its metadata is admitted.
    /// Checkpoints bound each copy to one 2-KiB vector and preserve the exact
    /// cancellation cause. On refusal all partial storage retires locally;
    /// the source remains untouched and no shared handle is published.
    pub fn capture<C: DecodeStepControl + ?Sized>(
        cache: &KvCache,
        page_tokens: usize,
        budget: KvPrefixBudget,
        control: &mut C,
    ) -> Result<Self, KvPrefixError> {
        checkpoint(control, 0)?;
        let positions = cache.len_for_slot(0)?;
        for (slot, values) in cache.slots.iter().enumerate() {
            if cache.len_for_slot(slot)? != positions
                || values.keys.len() != values.values.len()
                || values.keys.len() % KV_ELEMENTS_PER_POSITION != 0
            {
                return Err(KvPrefixError::IncompletePosition { slot });
            }
        }
        let required = Self::requirements(positions, page_tokens)?;
        budget.admit(required)?;
        checkpoint(control, 0)?;
        let page_count = positions / page_tokens + usize::from(positions % page_tokens != 0);
        let mut pages = Vec::new();
        pages.try_reserve_exact(page_count)
            .map_err(|_| KvPrefixError::AllocationRefused)?;
        let metadata = metadata_bytes(pages.capacity())?;
        budget.admit(KvPrefixRequirements::checked(0, metadata)?)?;
        let mut payload = 0_u64;
        for page_index in 0..page_count {
            let start = page_index * page_tokens;
            let count = page_tokens.min(positions - start);
            let mut page = PrefixPage {
                slots: array::from_fn(|_| PrefixSlot {
                    keys: Vec::new(),
                    values: Vec::new(),
                }),
            };
            for (slot, destination) in page.slots.iter_mut().enumerate() {
                for (kind, vectors) in [
                    (KvVector::Key, &mut destination.keys),
                    (KvVector::Value, &mut destination.values),
                ] {
                    checkpoint(control, start)?;
                    vectors.try_reserve_exact(count)
                        .map_err(|_| KvPrefixError::AllocationRefused)?;
                    payload = payload.checked_add(bytes(vectors.capacity(), size_of::<AlignedKvVector>())?)
                        .ok_or(KvPrefixError::ArithmeticOverflow)?;
                    budget.admit(KvPrefixRequirements::checked(payload, metadata)?)?;
                    for position in start..start + count {
                        checkpoint(control, position)?;
                        let source = match kind {
                            KvVector::Key => cache.key_at(slot, position)?,
                            KvVector::Value => cache.value_at(slot, position)?,
                        };
                        let mut vector = AlignedKvVector {
                            values: [0; KV_ELEMENTS_PER_POSITION],
                        };
                        vector.values.copy_from_slice(source);
                        vectors.push(vector);
                    }
                }
            }
            pages.push(page);
        }
        checkpoint(control, positions)?;
        let requirements = KvPrefixRequirements::checked(payload, metadata)?;
        let prefix = Self {
            data: Arc::new(PrefixData { positions, page_tokens, pages, requirements }),
        };
        checkpoint(control, positions)?;
        Ok(prefix)
    }

    /// Completed positions visible in every logical slot.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.data.positions
    }

    /// Addressing width; it never changes the arithmetic reduction order.
    #[must_use]
    pub fn page_tokens(&self) -> usize {
        self.data.page_tokens
    }

    /// Number of immutable pages, including a possible short final page.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.data.pages.len()
    }

    /// Actual reserved shared payload and metadata.
    #[must_use]
    pub fn memory_requirements(&self) -> KvPrefixRequirements {
        self.data.requirements
    }

    /// Whether two handles retain the exact same immutable allocation.
    #[must_use]
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
    }

    /// Borrow a checked prefix row without reconstructing a contiguous cache.
    pub(super) fn vector_at(&self, slot: usize, position: usize, kind: KvVector) -> &[u16] {
        let page = &self.data.pages[position / self.data.page_tokens];
        let offset = position % self.data.page_tokens;
        match kind {
            KvVector::Key => &page.slots[slot].keys[offset].values,
            KvVector::Value => &page.slots[slot].values[offset].values,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Continue;
    impl DecodeStepControl for Continue {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
    }

    fn baseline() -> KvPrefix {
        let mut source = KvCache::try_with_capacity(1).unwrap();
        for slot in 0..KV_SLOT_COUNT {
            source.append(
                slot, 0,
                &[0x3f80; KV_ELEMENTS_PER_POSITION],
                &[0x4000; KV_ELEMENTS_PER_POSITION],
            ).unwrap();
        }
        let memory = KvPrefix::requirements(1, 16).unwrap();
        KvPrefix::capture(
            &source, 16,
            KvPrefixBudget {
                max_payload_bytes: memory.payload_bytes,
                max_metadata_bytes: memory.metadata_bytes,
            },
            &mut Continue,
        ).unwrap()
    }

    #[test]
    fn physical_pages_retire_only_after_the_last_continuation_releases_its_baseline() {
        let prefix = baseline();
        let weak = Arc::downgrade(&prefix.data);
        let first = KvCache::try_with_prefix(&prefix, 1).unwrap();
        let mut last = KvCache::try_with_prefix(&prefix, 1).unwrap();
        assert_eq!(weak.strong_count(), 3);
        drop(prefix);
        assert_eq!(weak.strong_count(), 2);
        drop(first);
        assert_eq!(weak.strong_count(), 1);
        last.reset_to_prefix();
        assert!(weak.upgrade().is_some());
        assert_eq!(last.value_at(43, 0).unwrap(), &[0x4000; KV_ELEMENTS_PER_POSITION]);
        last.clear();
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn failed_forward_discards_only_private_rows_after_the_imported_offset() {
        let prefix = baseline();
        let mut cache = KvCache::try_with_prefix(&prefix, 3).unwrap();
        let key = [0x4040; KV_ELEMENTS_PER_POSITION];
        let value = [0x4080; KV_ELEMENTS_PER_POSITION];
        for slot in 0..KV_SLOT_COUNT {
            cache.append(slot, 1, &key, &value).unwrap();
        }
        let private_pointer = cache.key_at(0, 1).unwrap().as_ptr();
        let before = cache.allocation().unwrap();
        for slot in 0..23 {
            cache.append(slot, 2, &value, &key).unwrap();
        }
        cache.discard_incomplete_forward(2);
        assert!(cache.all_slots_have_len(2));
        assert_eq!(cache.allocation().unwrap(), before);
        assert_eq!(cache.key_at(0, 1).unwrap().as_ptr(), private_pointer);
        for slot in 0..KV_SLOT_COUNT {
            assert_eq!(cache.key_at(slot, 0).unwrap(), &[0x3f80; KV_ELEMENTS_PER_POSITION]);
            assert_eq!(cache.key_at(slot, 1).unwrap(), &key);
            assert!(cache.key_at(slot, 2).is_err());
        }
        cache.reset_to_prefix();
        for slot in 0..KV_SLOT_COUNT {
            cache.append(slot, 1, &value, &key).unwrap();
        }
        assert_eq!(cache.key_at(0, 1).unwrap().as_ptr(), private_pointer);
    }
}
