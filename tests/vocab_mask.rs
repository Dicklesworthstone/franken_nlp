//! Model-free coverage for the exact-byte vocabulary trie and schema-only cache.

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    sync::{Arc, Mutex},
    thread,
};

use franken_nlp::{
    grammar::mask::{
        ByteState, DetokenizationTransducer, MaskCacheDisposition, MaskCacheError,
        MaskCacheMaterializationError, MaskOracleError, MaskWorkLimits,
        NANBEIGE_MASK_BYTES_PER_STATE, SchemaMaskCache, SchemaMaskKey, VocabMaskOracle, VocabTrie,
    },
    grammar::{CompileLimits, runtime::JsonProgram},
    tokenizer::{
        bpe::{AddedToken, SpBpeTokenizer},
        sp_model::{
            MAX_PIECE_STRING_BYTES, ModelType, NormalizerFacts, PieceType, SpecialPieceIds, SpmModel, SpmPiece,
            parse_spm_model,
        },
    },
};

const PINNED_TOKENIZER_MODEL: &[u8] = include_bytes!("fixtures/reference/tokenizer.model");
const PINNED_ADDED_TOKENS: &[u8] = include_bytes!("fixtures/reference/added_tokens.json");
const NANBEIGE_VOCAB_SIZE: usize = 166_144;

fn piece(surface: &str, piece_type: PieceType) -> SpmPiece {
    SpmPiece {
        piece: surface.to_owned(),
        score: 0.0,
        piece_type,
    }
}

fn tokenizer() -> SpBpeTokenizer {
    SpBpeTokenizer::from_model(SpmModel {
        pieces: vec![
            piece("<unk>", PieceType::Unknown),
            piece("<s>", PieceType::Control),
            piece("<0x00>", PieceType::Byte),
            piece("a", PieceType::Normal),
            piece("▁a", PieceType::Normal),
            piece("ab", PieceType::Normal),
            piece("<0xFF>", PieceType::Byte),
            piece("λ", PieceType::Normal),
        ],
        model_type: ModelType::Bpe,
        normalizer: NormalizerFacts {
            name: "identity".to_owned(),
            is_identity: true,
            precompiled_charsmap_is_empty: true,
        },
        special_ids: SpecialPieceIds {
            unk_id: 0,
            bos_id: 1,
            eos_id: -1,
            pad_id: -1,
        },
    })
    .expect("toy tokenizer is internally valid")
}

fn real_tokenizer() -> SpBpeTokenizer {
    let model = parse_spm_model(PINNED_TOKENIZER_MODEL).expect("pinned tokenizer fixture parses");
    let added: BTreeMap<String, u32> =
        serde_json::from_slice(PINNED_ADDED_TOKENS).expect("pinned added-token fixture parses");
    SpBpeTokenizer::with_added_tokens(
        model,
        added
            .into_iter()
            .map(|(surface, id)| AddedToken::new(surface, id)),
    )
    .expect("pinned tokenizer plus added-token table is internally valid")
}

#[derive(Clone)]
struct PrefixState {
    expected: Vec<u8>,
    cursor: usize,
}

impl PrefixState {
    fn new(expected: &[u8]) -> Self {
        Self {
            expected: expected.to_vec(),
            cursor: 0,
        }
    }
}

impl ByteState for PrefixState {
    fn consume(&mut self, byte: u8) -> bool {
        let matches = self.expected.get(self.cursor).copied() == Some(byte);
        if matches {
            self.cursor += 1;
        }
        matches
    }
}

fn candidate_is_legal(initial: &PrefixState, bytes: &[u8]) -> bool {
    let mut state = initial.clone();
    bytes.iter().copied().all(|byte| state.consume(byte))
}

#[test]
fn trie_uses_detokenized_bytes_and_keeps_model_padding_illegal() {
    let trie = VocabTrie::from_tokenizer(&tokenizer(), 10).expect("trie builds from exact decoder");
    assert_eq!(trie.vocab_size(), 10);
    assert_eq!(trie.token_bytes(4), Some(&b" a"[..]));
    assert_eq!(
        trie.token_bytes(1),
        None,
        "control pieces cannot advance grammar"
    );
    assert_eq!(
        trie.token_bytes(8),
        None,
        "padded model rows have no tokenizer token"
    );
    assert_eq!(trie.token_bytes(7), Some("λ".as_bytes()));
    assert!(trie.indexed_token_count() < trie.vocab_size());
    assert!(trie.node_count() > 1);
}

#[test]
fn detokenization_transducer_is_a_separate_exact_byte_boundary() {
    let transducer = DetokenizationTransducer::from_tokenizer(&tokenizer(), 10)
        .expect("toy exact-byte transducer builds");
    assert_eq!(transducer.emitted_bytes(4), Some(&b" a"[..]));
    assert_eq!(
        transducer.emitted_bytes(1),
        None,
        "control piece is zero-byte"
    );
    assert_eq!(
        transducer.emitted_bytes(9),
        None,
        "padded row is not a token"
    );
    let trie = VocabTrie::from_transducer(transducer.clone());
    assert_eq!(trie.transducer().emitted_bytes(4), Some(&b" a"[..]));
    assert_eq!(
        trie.indexed_token_count(),
        transducer.emitting_token_count()
    );
}

#[test]
fn pinned_real_vocab_trie_covers_decodable_rows_and_excludes_embedding_padding() {
    let tokenizer = real_tokenizer();
    let trie = VocabTrie::from_tokenizer(&tokenizer, NANBEIGE_VOCAB_SIZE)
        .expect("pinned real vocabulary trie builds without model weights");
    assert_eq!(trie.vocab_size(), NANBEIGE_VOCAB_SIZE);
    let probe = tokenizer.encode_byte_fallback_only(&[0]).unwrap()[0];
    for id in 0..NANBEIGE_VOCAB_SIZE as u32 {
        let decoded = tokenizer.decode_bytes(&[probe, id]).ok();
        let expected = decoded.as_deref().and_then(|bytes| bytes.strip_prefix(&[0]))
            .filter(|bytes| !bytes.is_empty());
        assert_eq!(trie.token_bytes(id), expected, "row {id}");
    }
    assert_eq!(
        trie.token_bytes(166_143),
        None,
        "alignment padding is not a token"
    );
    assert_eq!(trie.token_bytes(166_103), Some(&b"<think>"[..]));
    assert!(trie.indexed_token_count() > 166_000);
    assert_eq!(
        (trie.vocab_size() + 7) / 8,
        NANBEIGE_MASK_BYTES_PER_STATE,
        "the model width retains the documented dense-mask footprint"
    );
}

#[test]
fn shared_trie_walk_equals_bruteforce_per_token_transition() {
    let trie = VocabTrie::from_tokenizer(&tokenizer(), 10).expect("trie builds");
    let oracle = VocabMaskOracle::new(trie.clone());
    let initial = PrefixState::new(b" ab");
    let mask = oracle
        .materialize(&initial, MaskWorkLimits::default(), |_| true)
        .expect("bounded trie walk succeeds");

    for token_id in 0..u32::try_from(trie.vocab_size()).expect("toy width fits u32") {
        let brute_force = trie
            .token_bytes(token_id)
            .is_some_and(|bytes| candidate_is_legal(&initial, bytes));
        assert_eq!(
            mask.contains(token_id),
            brute_force,
            "trie and brute force differ for token id={token_id}"
        );
    }
    assert_eq!(mask.legal_ids().collect::<Vec<_>>(), vec![4]);
}

#[test]
fn randomized_prefixes_match_bruteforce_including_byte_fallback_and_utf8_boundaries() {
    let trie = VocabTrie::from_tokenizer(&tokenizer(), 10).expect("trie builds");
    let oracle = VocabMaskOracle::new(trie.clone());
    let alphabet = [0, b' ', b'a', b'b', 0xff, b'<', 0xce, 0xbb];
    let mut seed = 0x4d41_534b_0000_0001_u64;
    for case in 0..128 {
        let length = usize::try_from(seed & 7).expect("small random length fits usize");
        let mut expected = Vec::with_capacity(length);
        for _ in 0..length {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let index = usize::try_from((seed >> 32) % alphabet.len() as u64)
                .expect("alphabet index fits usize");
            expected.push(alphabet[index]);
        }
        let initial = PrefixState::new(&expected);
        let mask = oracle
            .materialize(&initial, MaskWorkLimits::default(), |_| true)
            .expect("finite toy trie always materializes under default work limits");
        for token_id in 0..u32::try_from(trie.vocab_size()).expect("toy width fits u32") {
            let brute_force = trie
                .token_bytes(token_id)
                .is_some_and(|bytes| candidate_is_legal(&initial, bytes));
            assert_eq!(
                mask.contains(token_id),
                brute_force,
                "random case={case} differs for token id={token_id} expected_bytes={expected:?}"
            );
        }
    }
}

#[test]
fn mask_work_limits_and_checkpoints_refuse_partial_success() {
    let oracle = VocabMaskOracle::new(VocabTrie::from_tokenizer(&tokenizer(), 10).unwrap());
    let state = PrefixState::new(b" a");
    let budget = oracle
        .materialize(
            &state,
            MaskWorkLimits {
                max_trie_node_visits: 1,
                checkpoint_interval_nodes: 1,
            },
            |_| true,
        )
        .expect_err("a one-node budget cannot expand the trie");
    assert!(matches!(budget, MaskOracleError::WorkBudgetExceeded { .. }));

    let cancelled = oracle
        .materialize(
            &state,
            MaskWorkLimits {
                max_trie_node_visits: 100,
                checkpoint_interval_nodes: 1,
            },
            |_| false,
        )
        .expect_err("checkpoint cancellation must not yield a partial mask");
    assert!(matches!(
        cancelled,
        MaskOracleError::CancelledAtCheckpoint { .. }
    ));
}

#[test]
fn longest_admitted_piece_materializes_on_a_small_native_stack() {
    // This is the protobuf parser's actual accepted piece-length ceiling, not
    // an artificially unbounded vocabulary. A recursive visit per emitted byte
    // exhausts a native stack long before the normal mask work budget.
    let long_piece = "a".repeat(MAX_PIECE_STRING_BYTES);
    let tokenizer = SpBpeTokenizer::from_model(SpmModel {
        pieces: vec![
            piece("<unk>", PieceType::Unknown),
            piece("<s>", PieceType::Control),
            piece("<0x00>", PieceType::Byte),
            piece(&long_piece, PieceType::Normal),
        ],
        model_type: ModelType::Bpe,
        normalizer: NormalizerFacts {
            name: "identity".to_owned(),
            is_identity: true,
            precompiled_charsmap_is_empty: true,
        },
        special_ids: SpecialPieceIds { unk_id: 0, bos_id: 1, eos_id: -1, pad_id: -1 },
    }).unwrap();
    let oracle = VocabMaskOracle::new(VocabTrie::from_tokenizer(&tokenizer, 4).unwrap());
    thread::Builder::new().stack_size(128 * 1024).spawn(move || {
        let program = JsonProgram::compile(r#"{"type":"string"}"#, CompileLimits {
            max_string_bytes: MAX_PIECE_STRING_BYTES,
            max_output_bytes: MAX_PIECE_STRING_BYTES + 2,
            ..CompileLimits::default()
        }).unwrap();
        let mut initial = program.initial_state();
        assert!(initial.consume(b'"'));
        let limits = MaskWorkLimits {
            max_trie_node_visits: oracle.trie().node_count(),
            checkpoint_interval_nodes: 1024,
        };
        let mask = oracle.materialize(&initial, limits, |_| true).unwrap();
        assert!(mask.contains(3));
        for id in 0..4 {
            let legal = oracle.trie().token_bytes(id).is_some_and(|bytes| {
                let mut trial = initial.clone();
                bytes.iter().copied().all(|byte| trial.consume(byte))
            });
            assert_eq!(mask.contains(id), legal);
        }
        let error = oracle.materialize(&initial, MaskWorkLimits {
            max_trie_node_visits: MAX_PIECE_STRING_BYTES,
            ..limits
        }, |_| true).unwrap_err();
        assert_eq!(error, MaskOracleError::WorkBudgetExceeded {
            max_trie_node_visits: MAX_PIECE_STRING_BYTES,
        });
    }).unwrap().join().unwrap();
}

#[test]
fn trie_walk_retains_depth_first_order_and_exact_node_work() {
    #[derive(Clone)]
    struct TraceState { prefix: Vec<u8>, visited: Rc<RefCell<Vec<Vec<u8>>>> }
    impl ByteState for TraceState {
        fn consume(&mut self, byte: u8) -> bool {
            self.prefix.push(byte);
            self.visited.borrow_mut().push(self.prefix.clone());
            true
        }
    }
    let oracle = VocabMaskOracle::new(VocabTrie::from_tokenizer(&tokenizer(), 10).unwrap());
    // Sorted, distinct byte prefixes are the lexical depth-first order. This
    // reference is derived directly from per-token decoder output, independent
    // of trie nodes and the materializer's traversal state.
    let mut prefixes = BTreeSet::new();
    for id in 0..10 {
        if let Some(bytes) = oracle.trie().token_bytes(id) {
            for length in 1..=bytes.len() { prefixes.insert(bytes[..length].to_vec()); }
        }
    }
    let expected: Vec<_> = prefixes.into_iter().collect();
    let visits = expected.len() + 1; // The root is also charged.
    let visited = Rc::new(RefCell::new(Vec::new()));
    let initial = TraceState { prefix: Vec::new(), visited: Rc::clone(&visited) };
    let mut checkpoints = Vec::new();
    let mask = oracle.materialize(&initial, MaskWorkLimits {
        max_trie_node_visits: visits, checkpoint_interval_nodes: 2,
    }, |progress| { checkpoints.push(progress.trie_node_visits); true }).unwrap();
    assert_eq!(*visited.borrow(), expected);
    let mut expected_checkpoints = vec![0];
    expected_checkpoints.extend((2..=visits).step_by(2));
    expected_checkpoints.push(visits);
    assert_eq!(checkpoints, expected_checkpoints);
    for id in 0..10 {
        assert_eq!(mask.contains(id), oracle.trie().token_bytes(id).is_some());
    }
}

#[test]
fn cancellation_is_checked_before_cloning_and_before_small_mask_publication() {
    struct Unclonable;
    impl Clone for Unclonable {
        fn clone(&self) -> Self { panic!("cancelled materialization must not clone the state") }
    }
    impl ByteState for Unclonable {
        fn consume(&mut self, _: u8) -> bool { panic!("cancelled materialization must not consume bytes") }
    }
    let oracle = VocabMaskOracle::new(VocabTrie::from_tokenizer(&tokenizer(), 10).unwrap());
    assert_eq!(oracle.materialize(&Unclonable, MaskWorkLimits::default(), |_| false),
        Err(MaskOracleError::CancelledAtCheckpoint { trie_node_visits: 0 }));

    let key = SchemaMaskKey {
        tokenizer_digest: [5; 32], schema_digest: [6; 32], grammar_version: 1,
    };
    let mut cache = SchemaMaskCache::new(1024);
    let mut checkpoints = Vec::new();
    let result = cache.get_or_materialize(key, 7, &oracle, &PrefixState::new(b" a"),
        MaskWorkLimits { max_trie_node_visits: 100, checkpoint_interval_nodes: 100 },
        |progress| { checkpoints.push(progress.trie_node_visits); progress.trie_node_visits == 0 });
    assert_eq!(checkpoints, vec![0, 3]);
    assert!(matches!(result, Err(MaskCacheMaterializationError::Oracle(
        MaskOracleError::CancelledAtCheckpoint { trie_node_visits: 3 }))));
    assert!(cache.get(key, 7).is_none());
    assert_eq!(cache.stats().used_bytes, 0);
}

#[test]
fn schema_cache_is_byte_bounded_and_has_no_document_key_surface() {
    let oracle = VocabMaskOracle::new(VocabTrie::from_tokenizer(&tokenizer(), 10).unwrap());
    let mask = oracle
        .materialize(&PrefixState::new(b" a"), MaskWorkLimits::default(), |_| {
            true
        })
        .unwrap();
    let key = SchemaMaskKey {
        tokenizer_digest: [1; 32],
        schema_digest: [2; 32],
        grammar_version: 1,
    };
    let mut cache = SchemaMaskCache::new(mask.byte_len());
    cache
        .insert(key, 7, mask.clone())
        .expect("one mask fits exactly");
    assert_eq!(cache.get(key, 7), Some(mask.clone()));
    assert_eq!(cache.stats().schema_entries, 1);
    assert_eq!(cache.stats().state_masks, 1);
    assert_eq!(cache.stats().used_bytes, mask.byte_len());

    let error = cache
        .insert(key, 8, mask)
        .expect_err("second state exceeds the strict byte budget");
    assert!(matches!(error, MaskCacheError::ByteBudgetExceeded { .. }));
}

#[test]
fn lazy_schema_cache_materializes_once_then_hits_without_trie_work() {
    let oracle = VocabMaskOracle::new(VocabTrie::from_tokenizer(&tokenizer(), 10).unwrap());
    let key = SchemaMaskKey {
        tokenizer_digest: [9; 32],
        schema_digest: [8; 32],
        grammar_version: 1,
    };
    let mut cache = SchemaMaskCache::new(2);
    let mut first_checkpoints = 0;
    let (first, event) = cache
        .get_or_materialize(
            key,
            3,
            &oracle,
            &PrefixState::new(b" a"),
            MaskWorkLimits {
                max_trie_node_visits: 100,
                checkpoint_interval_nodes: 1,
            },
            |_| {
                first_checkpoints += 1;
                true
            },
        )
        .expect("first schema-state mask materializes and fits");
    assert_eq!(event.disposition, MaskCacheDisposition::Materialized);
    assert_eq!(event.key, key);
    assert_eq!(event.schema_state_id, 3);
    assert_eq!(event.mask_bytes, first.byte_len());
    assert_eq!(event.cache_bytes_remaining, 0);
    assert!(first_checkpoints > 0);

    let (second, event) = cache
        .get_or_materialize(
            key,
            3,
            &oracle,
            &PrefixState::new(b"not consulted on a cache hit"),
            MaskWorkLimits {
                max_trie_node_visits: 1,
                checkpoint_interval_nodes: 1,
            },
            |_| false,
        )
        .expect("cache hit bypasses both work limits and checkpoint");
    assert_eq!(event.disposition, MaskCacheDisposition::Hit);
    assert_eq!(event.cache_bytes_remaining, 0);
    assert_eq!(second, first);
}

#[test]
fn lazy_schema_cache_budget_refusal_leaves_no_entry_or_accounting() {
    let oracle = VocabMaskOracle::new(VocabTrie::from_tokenizer(&tokenizer(), 10).unwrap());
    let key = SchemaMaskKey {
        tokenizer_digest: [7; 32],
        schema_digest: [6; 32],
        grammar_version: 1,
    };
    let mut cache = SchemaMaskCache::new(1);
    let error = cache
        .get_or_materialize(
            key,
            11,
            &oracle,
            &PrefixState::new(b" a"),
            MaskWorkLimits::default(),
            |_| true,
        )
        .expect_err("a two-byte toy mask cannot enter a one-byte schema cache");
    assert!(matches!(
        error,
        MaskCacheMaterializationError::Cache(MaskCacheError::ByteBudgetExceeded {
            capacity_bytes: 1,
            used_bytes: 0,
            requested_bytes: 2,
            replacing_bytes: 0,
        })
    ));
    assert_eq!(cache.get(key, 11), None);
    assert_eq!(
        cache.stats(),
        franken_nlp::grammar::mask::MaskCacheStats {
            schema_entries: 0,
            state_masks: 0,
            used_bytes: 0,
            capacity_bytes: 1,
        },
        "failed lazy admission must not publish a partial global mask or consume budget"
    );
}

#[test]
fn concurrent_schema_keys_share_only_aggregate_cache_state() {
    let oracle = VocabMaskOracle::new(VocabTrie::from_tokenizer(&tokenizer(), 10).unwrap());
    let mask = oracle
        .materialize(&PrefixState::new(b" a"), MaskWorkLimits::default(), |_| {
            true
        })
        .unwrap();
    let cache = Arc::new(Mutex::new(SchemaMaskCache::new(mask.byte_len() * 2)));
    let mut joins = Vec::new();
    for schema_digest in [[3; 32], [4; 32]] {
        let cache = Arc::clone(&cache);
        let mask = mask.clone();
        joins.push(thread::spawn(move || {
            cache
                .lock()
                .expect("cache mutex is not poisoned")
                .insert(
                    SchemaMaskKey {
                        tokenizer_digest: [1; 32],
                        schema_digest,
                        grammar_version: 1,
                    },
                    7,
                    mask,
                )
                .expect("independent schema mask fits the aggregate budget");
        }));
    }
    for join in joins {
        join.join().expect("cache admission thread completes");
    }
    let stats = cache.lock().expect("cache mutex is not poisoned").stats();
    assert_eq!(stats.schema_entries, 2);
    assert_eq!(stats.state_masks, 2);
    assert_eq!(stats.used_bytes, stats.capacity_bytes);
}
