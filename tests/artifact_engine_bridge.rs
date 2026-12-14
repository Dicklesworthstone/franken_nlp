use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::Path;

use franken_nlp::artifact::converter::StorageStage;
use franken_nlp::native_engine::{
    artifact_bridge::{
        ArtifactBridgeError, ArtifactIdentity, ArtifactLoadBudget, ArtifactTensorContract,
        ArtifactTensorDescriptor, CheckedArtifactSource, FORENSIC_METADATA_READ_CAP, TensorMapping,
        TensorMappingLengths, CurrentCandidateArtifactSource, current_candidate_load_checkpoints, load_nanbeige42,
        load_synthetic_with_contract, load_synthetic_with_contract_with_checkpoint, pinned_candidate_load_checkpoints,
        scan_current_80_byte_forensic_census,
    },
    decode::{DecodeCancellationKind, DecodeStepControl},
    lmhead::NANBEIGE_VOCAB_SIZE,
    portable_int8::{ActivationBuffer, LinearError, LinearRows, ProjectionLedger,
        ProjectionWork, QuantizedLinear},
    quant_algebra::MAX_MODEL_K,
    tensor::Bf16,
};

#[path = "support/pinned_artifact.rs"]
mod pinned_artifact;
use pinned_artifact::PinnedArtifact;

#[derive(Clone, Debug)]
struct StreamingFixture {
    identity: ArtifactIdentity,
    tensors: Vec<ArtifactTensorDescriptor>,
    mappings: BTreeMap<String, [Vec<u8>; 3]>,
    chunk_bytes: usize,
    resident_envelope_bytes: u64,
}

const REAL_ARTIFACT: &str = "/tmp/fnlp-conversion/nanbeige4.2-3b.fnlpq-v1.int8.generic.fnlpq";

#[test]
fn candidate_loading_quote_covers_multigigabyte_streams_and_rejects_invalid_lengths() {
    let gib = 1_u64 << 30;
    let mut previous = 0;
    for bytes in [1, 64 * 1024, 64 * 1024 + 1, gib, 6 * gib, 64 * gib] {
        let checkpoints = current_candidate_load_checkpoints(bytes).unwrap();
        assert!(checkpoints >= previous);
        assert!(checkpoints > 64);
        // Includes multiple complete passes, mapping callbacks and row-sum
        // CPU work, rather than one poll for each tensor or a native-step cap.
        assert!(checkpoints > bytes.div_ceil(64 * 1024) * 6);
        assert!(checkpoints < 20_000_000);
        assert_eq!(pinned_candidate_load_checkpoints(bytes).unwrap(),
            checkpoints + bytes.div_ceil(64 * 1024) * 6 + 16);
        previous = checkpoints;
    }
    for invalid in [0, 64 * gib + 1, u64::MAX] {
        assert!(current_candidate_load_checkpoints(invalid).is_err());
        assert!(pinned_candidate_load_checkpoints(invalid).is_err());
    }
}

#[test]
fn read_only_pinned_descriptor_materializes_exact_bytes_without_claiming_path_authentication() {
    let fixture = PinnedArtifact::new();
    let unpinned = CurrentCandidateArtifactSource::open(&fixture.path).unwrap();
    assert_eq!(unpinned.expected_file_sha256(), None);
    let source = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
        fixture.read_only(), fixture.sha256, || None,
    ).unwrap();
    assert_eq!(source.expected_file_sha256(), Some(fixture.sha256));
    assert_eq!(source.file_bytes(), fixture.file_bytes);
    assert_eq!(source.resident_envelope_bytes(), 0);
    let loaded = load_synthetic_with_contract(&source,
        ArtifactLoadBudget::streaming_only(28, 64 * 1024), &contracts(), |_| {}).unwrap();
    let mut expected = StreamingFixture::expected();
    expected.identity = source.identity().clone();
    expected.chunk_bytes = 64 * 1024;
    assert_eq!(loaded, load_synthetic_with_contract(&expected,
        ArtifactLoadBudget::streaming_only(28, 64 * 1024), &contracts(), |_| {}).unwrap());
}

#[test]
fn wrong_raw_or_framed_file_pin_refuses_before_model_materialization() {
    use franken_nlp::native_engine::strict_int8::{CurrentCandidateInt8Error, CurrentCandidateInt8Model};
    let fixture = PinnedArtifact::new();
    assert_ne!(fixture.sha256, fixture.framed_sha256);
    let mut changed = fixture.sha256;
    changed[0] ^= 1;
    for expected in [changed, fixture.framed_sha256] {
        let error = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
            fixture.read_only(), expected, || None,
        ).err().unwrap();
        assert_eq!(error, ArtifactBridgeError::FileDigest { expected, observed: fixture.sha256 });
        let error = CurrentCandidateInt8Model::from_pinned_file_with_checkpoint(
            fixture.read_only(), expected, ArtifactLoadBudget::streaming_only(28, 64 * 1024),
            |_| panic!("wrong pin must precede tokenizer/census/materialization"), || None,
        ).err().unwrap();
        assert!(matches!(error, CurrentCandidateInt8Error::Artifact(
            ArtifactBridgeError::FileDigest { expected: pin, observed })
            if pin == expected && observed == fixture.sha256));
    }
}

#[test]
fn same_size_mutation_after_admission_is_rejected_before_weight_allocation() {
    let fixture = PinnedArtifact::new();
    let source = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
        fixture.read_only(), fixture.sha256, || None,
    ).unwrap();
    fixture.change_payload_without_resizing();
    let error = load_synthetic_with_contract(&source,
        ArtifactLoadBudget::streaming_only(28, 64 * 1024), &contracts(),
        |_| panic!("changed file must fail before the materialization census"),
    ).unwrap_err();
    assert!(matches!(error, ArtifactBridgeError::FileDigest { expected, observed }
        if expected == fixture.sha256 && observed != expected));
}

#[test]
fn same_size_mutation_during_materialization_never_reports_load_completion() {
    let fixture = PinnedArtifact::new();
    let source = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
        fixture.read_only(), fixture.sha256, || None,
    ).unwrap();
    let mut lines = Vec::new();
    let error = load_synthetic_with_contract(&source,
        ArtifactLoadBudget::streaming_only(28, 64 * 1024), &contracts(), |line| {
            lines.push(line.to_owned());
            if line.contains("STAGE=tensor") && line.contains("route=layer.0.attn.q") {
                fixture.change_payload_without_resizing();
            }
        },
    ).unwrap_err();
    assert!(matches!(error, ArtifactBridgeError::FileDigest { expected, observed }
        if expected == fixture.sha256 && observed != expected));
    assert_eq!(lines.iter().filter(|line| line.contains("STAGE=tensor")).count(), 2);
    assert!(!lines.iter().any(|line| line.contains("STAGE=complete")));
}

fn cancellation_causes() -> [DecodeCancellationKind; 11] {
    use DecodeCancellationKind::*;
    [User, Timeout, Deadline, PollQuota, CostBudget, FailFast, RaceLost,
        ParentCancelled, ResourceUnavailable, Shutdown, LinkedExit]
}

#[test]
fn file_pin_verification_keeps_the_first_cause_and_never_replenishes_control() {
    let fixture = PinnedArtifact::new();
    let source = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
        fixture.read_only(), fixture.sha256, || None,
    ).unwrap();
    for cause in cancellation_causes() {
        let mut polls = 0;
        let error = source.verify_materialization_boundary(&mut || {
            polls += 1;
            match polls { 1 => None, 2 => Some(cause), _ => Some(DecodeCancellationKind::Shutdown) }
        }).unwrap_err();
        assert_eq!(error, ArtifactBridgeError::Cancelled(cause));
        assert_eq!(polls, 2, "an observed cancellation must not be repolled or replaced");
    }
}

#[test]
fn cancellation_arriving_during_failed_file_io_wins_over_the_io_error() {
    for cause in cancellation_causes() {
        let fixture = PinnedArtifact::new();
        let source = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
            fixture.read_only(), fixture.sha256, || None,
        ).unwrap();
        std::fs::OpenOptions::new().write(true).open(&fixture.path).unwrap().set_len(0).unwrap();
        let mut polls = 0;
        let error = source.verify_materialization_boundary(&mut || {
            polls += 1;
            (polls == 3).then_some(cause)
        }).unwrap_err();
        assert_eq!(error, ArtifactBridgeError::Cancelled(cause));
        assert_eq!(polls, 3, "the failure boundary spends the original next checkpoint");
        let mut polls = 0;
        let error = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
            fixture.read_only(), fixture.sha256, || {
                polls += 1;
                (polls == 2).then_some(cause)
            },
        ).err().unwrap();
        assert_eq!(error, ArtifactBridgeError::Cancelled(cause));
        assert_eq!(polls, 2);
    }
}

#[cfg(unix)]
#[test]
fn pathname_replacement_cannot_redirect_the_retained_read_only_descriptor() {
    let original = PinnedArtifact::new();
    let held = original.read_only();
    let replacement = PinnedArtifact::new();
    replacement.change_payload_without_resizing();
    std::fs::rename(&replacement.path, &original.path).unwrap();
    let source = CurrentCandidateArtifactSource::from_pinned_file_with_checkpoint(
        held, original.sha256, || None,
    ).unwrap();
    let loaded = load_synthetic_with_contract(&source,
        ArtifactLoadBudget::streaming_only(28, 64 * 1024), &contracts(), |_| {}).unwrap();
    assert_eq!(loaded.receipt.declared_mapping_bytes, 28);
    assert_eq!(source.expected_file_sha256(), Some(original.sha256));
    assert!(CurrentCandidateArtifactSource::open(&original.path).is_err(),
        "the pathname now names different invalid bytes, but the held file still loads");
}

impl StreamingFixture {
    fn expected() -> Self {
        let mut mappings = BTreeMap::new();
        mappings.insert(
            "model.embed_tokens.weight".to_owned(),
            [
                vec![0x80, 0x3f, 0x00, 0xc0, 0x00, 0x00, 0x80, 0x3f],
                Vec::new(),
                Vec::new(),
            ],
        );
        mappings.insert(
            "model.layers.0.self_attn.q_proj.weight".to_owned(),
            [
                vec![0xff, 0x02, 0x03, 0xfc],
                [0.25_f32.to_le_bytes(), 0.5_f32.to_le_bytes()].concat(),
                [1_i32.to_le_bytes(), (-1_i32).to_le_bytes()].concat(),
            ],
        );
        Self {
            identity: ArtifactIdentity {
                model_id: "SyntheticNanbeigeBridge".to_owned(),
                revision: "fixture-revision".to_owned(),
                recipe_id: "fixture-recipe".to_owned(),
                source_root_sha256: "1".repeat(64),
                logical_model_sha256: "2".repeat(64),
            },
            tensors: vec![
                ArtifactTensorDescriptor {
                    name: "model.embed_tokens.weight".to_owned(),
                    canonical_dtype: "bf16".to_owned(),
                    shape: vec![2, 2],
                    quantization: "bf16-verbatim-v1".to_owned(),
                    mapping_lengths: TensorMappingLengths {
                        data: 8,
                        scale: 0,
                        row_sum: 0,
                    },
                },
                ArtifactTensorDescriptor {
                    name: "model.layers.0.self_attn.q_proj.weight".to_owned(),
                    // Logical source dtype remains BF16; portable int8 is the
                    // Generic representation selected by quantization.
                    canonical_dtype: "bf16".to_owned(),
                    shape: vec![2, 2],
                    quantization: "portable-quant-v1".to_owned(),
                    mapping_lengths: TensorMappingLengths {
                        data: 4,
                        scale: 8,
                        row_sum: 8,
                    },
                },
            ],
            mappings,
            chunk_bytes: 3,
            resident_envelope_bytes: 0,
        }
    }
}

impl CheckedArtifactSource for StreamingFixture {
    fn identity(&self) -> &ArtifactIdentity {
        &self.identity
    }

    fn tensors(&self) -> &[ArtifactTensorDescriptor] {
        &self.tensors
    }

    fn resident_envelope_bytes(&self) -> u64 {
        self.resident_envelope_bytes
    }

    fn stream_mapping(
        &self,
        tensor: &ArtifactTensorDescriptor,
        mapping: TensorMapping,
        visitor: &mut dyn FnMut(&[u8]) -> Result<(), ArtifactBridgeError>,
    ) -> Result<(), ArtifactBridgeError> {
        let mapping_index = match mapping {
            TensorMapping::Data => 0,
            TensorMapping::Scale => 1,
            TensorMapping::RowSum => 2,
        };
        let bytes = self
            .mappings
            .get(&tensor.name)
            .expect("fixture has all declared mappings");
        for chunk in bytes[mapping_index].chunks(self.chunk_bytes) {
            visitor(chunk)?;
        }
        Ok(())
    }
}

fn contracts() -> [ArtifactTensorContract; 2] {
    [
        ArtifactTensorContract {
            source_name: "model.embed_tokens.weight".to_owned(),
            internal_name: "embed".to_owned(),
            shape: vec![2, 2],
            stage: StorageStage::Bf16Verbatim,
        },
        ArtifactTensorContract {
            source_name: "model.layers.0.self_attn.q_proj.weight".to_owned(),
            internal_name: "layer.0.attn.q".to_owned(),
            shape: vec![2, 2],
            stage: StorageStage::Int8Stage2B,
        },
    ]
}

#[test]
fn streaming_bridge_materializes_bf16_and_portable_int8_without_envelope_residency() {
    let fixture = StreamingFixture::expected();
    let mut lines = Vec::new();
    let loaded = load_synthetic_with_contract(
        &fixture,
        ArtifactLoadBudget::streaming_only(28, 3),
        &contracts(),
        |line| lines.push(line.to_owned()),
    )
    .expect("bounded checked mappings materialize into typed native sets");

    let embed = loaded
        .weights
        .bf16()
        .get("embed")
        .expect("bf16 source route enters the bf16 set");
    let franken_nlp::native_engine::artifact_bridge::ArtifactBf16Tensor::Matrix(embed) = embed
    else {
        panic!("rank-two bf16 tensor must materialize as Bf16Matrix");
    };
    assert_eq!(
        embed.row(0).expect("first row"),
        &[Bf16::from_bits(0x3f80), Bf16::from_bits(0xc000)]
    );
    assert_eq!(
        embed.row(1).expect("second row"),
        &[Bf16::from_bits(0x0000), Bf16::from_bits(0x3f80)]
    );

    let quantized = loaded
        .weights
        .quantized()
        .get("layer.0.attn.q")
        .expect("int8 source route enters the quantized set");
    assert_eq!(quantized.values(), &[-1, 2, 3, -4]);
    assert_eq!(quantized.row_scales(), &[0.25, 0.5]);
    assert_eq!(quantized.row_sums(), &[1, -1]);
    assert_eq!(loaded.receipt.declared_mapping_bytes, 28);
    assert_eq!(loaded.receipt.largest_stream_chunk_bytes, 3);
    assert_eq!(loaded.receipt.declared_source_resident_bytes, 0);
    assert_eq!(
        loaded.receipt.modeled_declared_bytes_without_overhead(),
        Some(31)
    );
    assert!(lines.iter().any(|line| line
        == "LOAD STAGE=preflight scope=synthetic evidence=non_authoritative status=BEGIN"));
    assert!(lines.iter().any(|line| line.contains(
        "LOAD STAGE=census scope=synthetic evidence=non_authoritative status=PASS tensors=2"
    )));
    assert!(lines.iter().any(|line| line.contains("LOAD STAGE=tensor scope=synthetic evidence=non_authoritative status=PASS tensor=model.embed_tokens.weight route=embed storage=bf16-verbatim")));
    assert!(lines.iter().any(|line| line.contains("LOAD STAGE=tensor scope=synthetic evidence=non_authoritative status=PASS tensor=model.layers.0.self_attn.q_proj.weight route=layer.0.attn.q storage=int8-stage-2b")));
    assert!(lines.iter().any(|line| {
        line.contains("LOAD STAGE=complete scope=synthetic evidence=non_authoritative status=PASS bf16_tensors=1 quantized_tensors=1")
    }));
}

#[test]
fn streaming_bridge_refuses_tampered_row_sum_after_checked_sidecar_decode() {
    let mut fixture = StreamingFixture::expected();
    fixture
        .mappings
        .get_mut("model.layers.0.self_attn.q_proj.weight")
        .expect("quantized mapping")[2] = [0_i32.to_le_bytes(), (-1_i32).to_le_bytes()].concat();
    let error = load_synthetic_with_contract(
        &fixture,
        ArtifactLoadBudget::streaming_only(28, 3),
        &contracts(),
        |_| {},
    )
    .expect_err("row sums bind every canonical int8 row");
    assert!(matches!(
        error,
        ArtifactBridgeError::Tensor {
            ref tensor,
            stage: "row-sums",
            ..
        } if tensor == "model.layers.0.self_attn.q_proj.weight"
    ));
}

#[test]
fn streaming_bridge_refuses_invalid_quantization_scales_before_constructing_an_owner() {
    for invalid in [0.0_f32, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for row in 0..2 {
            let mut fixture = StreamingFixture::expected();
            let mut scales = [0.25_f32, 0.5];
            scales[row] = invalid;
            fixture.mappings.get_mut("model.layers.0.self_attn.q_proj.weight")
                .expect("quantized mapping")[1] = scales.into_iter().flat_map(f32::to_le_bytes).collect();
            let error = load_synthetic_with_contract(
                &fixture,
                ArtifactLoadBudget::streaming_only(28, 3),
                &contracts(),
                |_| {},
            ).expect_err("every materialized scale must be finite and positive");
            assert!(matches!(
                error,
                ArtifactBridgeError::Tensor {
                    ref tensor,
                    stage: "scales",
                    ..
                } if tensor == "model.layers.0.self_attn.q_proj.weight"
            ));
        }
    }
}

#[test]
fn checked_owner_views_preserve_full_selected_and_bf16_projection_semantics() {
    let mut fixture = StreamingFixture::expected();
    let mappings = fixture.mappings.get_mut("model.layers.0.self_attn.q_proj.weight").unwrap();
    mappings[0] = vec![128, 127, 127, 128];
    mappings[2] = [(-1_i32).to_le_bytes(), (-1_i32).to_le_bytes()].concat();
    let source = ObservedSource::new(fixture);
    let checkpoints = Cell::new(0);
    let loaded = load_synthetic_with_contract_with_checkpoint(
        &source, ArtifactLoadBudget::streaming_only(28, 3), &contracts(), |_| {},
        || { checkpoints.set(checkpoints.get() + 1); None },
    ).unwrap();
    let matrix = loaded.weights.quantized().get("layer.0.attn.q").unwrap();
    let clone = matrix.clone();
    let mut input = ActivationBuffer::try_new(2).unwrap();
    input.encode_f32(&[-63.5, 127.0]).unwrap();
    let source_reads = source.chunks.get();
    let load_checkpoints = checkpoints.get();

    struct Continue;
    impl DecodeStepControl for Continue {
        fn checkpoint(&mut self, _: usize) -> Option<DecodeCancellationKind> { None }
    }
    for owner in [matrix, &clone] {
        let checked = QuantizedLinear::checked(owner.rows(), owner.columns(), owner.values(),
            owner.row_scales(), owner.row_sums()).unwrap();
        for selection in [LinearRows::All, LinearRows::Selected(&[1])] {
            let count = selection.checked_count(owner.rows()).unwrap();
            let work = ProjectionWork::for_shape(count, owner.columns()).unwrap();
            let mut expected = vec![0.0_f32; count];
            checked.project_f32_into(&input, selection, &mut expected,
                &mut ProjectionLedger::new(work), &mut Continue).unwrap();
            for _ in 0..4 {
                let borrowed = QuantizedLinear::from_portable(owner).unwrap();
                assert_eq!(borrowed.kernel_kind(), checked.kernel_kind());
                let mut actual = vec![0.0_f32; count];
                let mut ledger = ProjectionLedger::new(work);
                borrowed.project_f32_into(&input, selection, &mut actual, &mut ledger, &mut Continue).unwrap();
                assert_eq!(actual.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
                assert_eq!(ledger.reserved(), work);
                let mut cast = vec![Bf16::from_bits(0); count];
                borrowed.project_bf16_into(&input, selection, &mut cast,
                    &mut ProjectionLedger::new(work), &mut Continue).unwrap();
                assert_eq!(cast, expected.iter().copied().map(Bf16::from_f32).collect::<Vec<_>>());
            }
        }
    }
    assert_eq!(source.chunks.get(), source_reads, "borrowing does not reopen or rematerialize weights");
    assert_eq!(checkpoints.get(), load_checkpoints, "borrowing leaves the completed load controller untouched");
}

#[test]
fn zero_quantized_axes_refuse_before_reading_any_mapping() {
    for shape in [vec![0, 2], vec![2, 0]] {
        let mut fixture = StreamingFixture::expected();
        let mut contract = contracts()[1].clone();
        contract.shape = shape.clone();
        let descriptor = &mut fixture.tensors[1];
        descriptor.shape = shape.clone();
        descriptor.mapping_lengths = TensorMappingLengths {
            data: 0, scale: u64::from(shape[0]) * 4, row_sum: u64::from(shape[0]) * 4,
        };
        fixture.tensors.remove(0);
        let source = ObservedSource::new(fixture);
        let error = load_synthetic_with_contract(&source,
            ArtifactLoadBudget::streaming_only(16, 3), &[contract], |_| {})
            .expect_err("an empty matrix axis cannot become a validated owner");
        assert!(matches!(error, ArtifactBridgeError::Census { .. }
            | ArtifactBridgeError::Tensor { stage: "quantized-shape", .. }));
        assert_eq!(source.chunks.get(), 0);
        assert_eq!(source.completed_mappings.get(), 0);
    }
}

#[test]
fn checked_owner_views_still_refuse_geometry_outside_the_native_kernel_contract() {
    for (rows, columns) in [(1, MAX_MODEL_K + 1), (NANBEIGE_VOCAB_SIZE + 1, 1)] {
        let mut fixture = StreamingFixture::expected();
        let mut contract = contracts()[1].clone();
        contract.shape = vec![rows as u32, columns as u32];
        let descriptor = &mut fixture.tensors[1];
        descriptor.shape = contract.shape.clone();
        descriptor.mapping_lengths = TensorMappingLengths {
            data: (rows * columns) as u64, scale: (rows * 4) as u64, row_sum: (rows * 4) as u64,
        };
        fixture.tensors.remove(0);
        fixture.mappings.insert(contract.source_name.clone(), [
            vec![1; rows * columns],
            (0..rows).flat_map(|_| 1.0_f32.to_le_bytes()).collect(),
            (0..rows).flat_map(|_| (columns as i32).to_le_bytes()).collect(),
        ]);
        fixture.chunk_bytes = 64 * 1024;
        let loaded = load_synthetic_with_contract(&fixture,
            ArtifactLoadBudget::streaming_only((rows * (columns + 8)) as u64, 64 * 1024),
            &[contract], |_| {}).unwrap();
        let owner = loaded.weights.quantized().get("layer.0.attn.q").unwrap();
        assert!(matches!(QuantizedLinear::from_portable(owner), Err(LinearError::Shape)));
        assert!(matches!(QuantizedLinear::checked(owner.rows(), owner.columns(), owner.values(),
            owner.row_scales(), owner.row_sums()), Err(LinearError::Shape)));
    }
}

#[test]
fn streaming_bridge_refuses_a_source_chunk_larger_than_its_admitted_scratch_bound() {
    let mut fixture = StreamingFixture::expected();
    fixture.chunk_bytes = 4;
    let error = load_synthetic_with_contract(
        &fixture,
        ArtifactLoadBudget::streaming_only(28, 3),
        &contracts(),
        |_| {},
    )
    .expect_err("a source chunk may not exceed the bridge scratch budget");
    assert_eq!(
        error,
        ArtifactBridgeError::Memory {
            subject: "stream-chunk-bytes",
            observed: 4,
            limit: 3,
        }
    );
}

#[test]
fn streaming_only_budget_refuses_a_reader_style_resident_envelope_before_allocation() {
    let mut fixture = StreamingFixture::expected();
    fixture.resident_envelope_bytes = 4_690_873_282;
    let error = load_synthetic_with_contract(
        &fixture,
        ArtifactLoadBudget::streaming_only(28, 3),
        &contracts(),
        |_| {},
    )
    .expect_err("the bridge may not build weights beside an owned envelope");
    assert_eq!(
        error,
        ArtifactBridgeError::Memory {
            subject: "resident-envelope-bytes",
            observed: 4_690_873_282,
            limit: 0,
        }
    );
}

#[test]
fn one_model_entry_refuses_unresolved_oq31_before_selecting_a_quantized_dtype() {
    let mut fixture = StreamingFixture::expected();
    fixture.identity.model_id = "Nanbeige4.2-3B".to_owned();
    fixture.tensors[1].canonical_dtype = "bf16".to_owned();
    let mut lines = Vec::new();
    let error = load_nanbeige42(
        &fixture,
        ArtifactLoadBudget::streaming_only(28, 3),
        |line| lines.push(line.to_owned()),
    )
    .expect_err("OQ-31 must be ratified before an artifact representation is selected");
    assert!(matches!(error, ArtifactBridgeError::SchemaAuthority { .. }));
    assert_eq!(
        lines,
        [
            "LOAD STAGE=activation scope=synthetic evidence=non_authoritative status=REFUSED reason=oq31-authority-unresolved"
                .to_owned()
        ]
    );
}

#[test]
fn real_artifact_forensic_census_reads_only_bounded_metadata_when_model_is_present() {
    let path = Path::new(REAL_ARTIFACT);
    if !path.is_file() {
        eprintln!(
            "LOAD STAGE=forensic-census scope=real-artifact-forensic evidence=non_authoritative status=SKIPPED reason=model-artifact-unavailable"
        );
        return;
    }
    let mut lines = Vec::new();
    let report = scan_current_80_byte_forensic_census(path, |line| lines.push(line.to_owned()))
        .expect("current-writer artifact metadata has a bounded forensic census");
    for line in &lines {
        eprintln!("{line}");
    }
    assert_eq!(report.observed_file_bytes, 4_690_873_282);
    assert_eq!(report.declared_file_bytes, 4_690_873_282);
    assert_eq!(report.header_bytes, 87_571);
    assert_eq!(report.section_count, 8);
    assert_eq!(report.tensor_count, 201);
    assert_eq!(report.model_id, "Nanbeige4.2-3B");
    assert_eq!(report.revision, "f56ec5a9650268aa098496734743c25ea778bd2d");
    assert_eq!(
        report.source_root_sha256,
        "71686a7075712c2b38e80fe387b9f23e3befac6e367bb4cb0d0ba5a90374c7fd"
    );
    assert_eq!(report.canonical_dtype_counts.get("bf16"), Some(&201));
    assert_eq!(report.bf16_verbatim_tensor_count, 46);
    assert_eq!(report.portable_quant_tensor_count, 155);
    assert!(
        report.metadata_bytes_read
            <= u64::try_from(FORENSIC_METADATA_READ_CAP).expect("test cap fits u64"),
        "bounded forensic metadata I/O must not become a whole-envelope read"
    );
    assert!(lines.iter().any(|line| {
        line.contains("LOAD STAGE=forensic-prelude scope=real-artifact-forensic evidence=non_authoritative status=OBSERVED")
    }));
    assert!(lines.iter().any(|line| {
        line.contains("LOAD STAGE=forensic-directory scope=real-artifact-forensic evidence=non_authoritative status=OBSERVED")
    }));
    assert!(lines.iter().any(|line| {
        line.contains("LOAD STAGE=forensic-census scope=real-artifact-forensic evidence=non_authoritative status=OBSERVED")
    }));
    assert!(lines.iter().any(|line| {
        line.contains("LOAD STAGE=l2-from-artifact scope=real-artifact-forensic evidence=non_authoritative status=BLOCKED comparison_profile=int8")
    }));
    eprintln!(
        "LOAD STAGE=forensic-metadata-bound scope=real-artifact-forensic evidence=non_authoritative status=OBSERVED metadata_bytes_read={} cap={}",
        report.metadata_bytes_read, FORENSIC_METADATA_READ_CAP
    );
}

struct ObservedSource {
    inner: StreamingFixture,
    chunks: Cell<usize>,
    completed_mappings: Cell<usize>,
}

impl ObservedSource {
    fn new(inner: StreamingFixture) -> Self {
        Self { inner, chunks: Cell::new(0), completed_mappings: Cell::new(0) }
    }
}

impl CheckedArtifactSource for ObservedSource {
    fn identity(&self) -> &ArtifactIdentity {
        self.inner.identity()
    }

    fn tensors(&self) -> &[ArtifactTensorDescriptor] {
        self.inner.tensors()
    }

    fn resident_envelope_bytes(&self) -> u64 {
        self.inner.resident_envelope_bytes()
    }

    fn stream_mapping(
        &self,
        tensor: &ArtifactTensorDescriptor,
        mapping: TensorMapping,
        visitor: &mut dyn FnMut(&[u8]) -> Result<(), ArtifactBridgeError>,
    ) -> Result<(), ArtifactBridgeError> {
        self.inner.stream_mapping(tensor, mapping, &mut |chunk| {
            self.chunks.set(self.chunks.get() + 1);
            visitor(chunk)
        })?;
        self.completed_mappings.set(self.completed_mappings.get() + 1);
        Ok(())
    }
}

#[test]
fn candidate_preflight_preserves_reader_cancellation_as_a_typed_cause() {
    let error = CurrentCandidateArtifactSource::open_with_checkpoint(
        Path::new("cancelled-candidate-must-not-be-opened.fnlpq"),
        || Some(DecodeCancellationKind::ParentCancelled),
    ).err().expect("preflight must stop before any path inspection");
    assert_eq!(error, ArtifactBridgeError::Cancelled(DecodeCancellationKind::ParentCancelled));
}

#[test]
fn bridge_cancellation_precedes_census_and_never_requests_a_mapping() {
    let source = ObservedSource::new(StreamingFixture::expected());
    let error = load_synthetic_with_contract_with_checkpoint(
        &source,
        ArtifactLoadBudget::streaming_only(28, 3),
        &[],
        |_| panic!("pre-cancelled materialization must not emit a passing stage"),
        || Some(DecodeCancellationKind::CostBudget),
    ).unwrap_err();
    assert_eq!(error, ArtifactBridgeError::Cancelled(DecodeCancellationKind::CostBudget));
    assert_eq!(source.chunks.get(), 0);
    assert_eq!(source.completed_mappings.get(), 0);
}

#[test]
fn bridge_cancellation_during_a_mapping_stops_before_the_next_chunk() {
    let source = ObservedSource::new(StreamingFixture::expected());
    let mut lines = Vec::new();
    let error = load_synthetic_with_contract_with_checkpoint(
        &source,
        ArtifactLoadBudget::streaming_only(28, 3),
        &contracts(),
        |line| lines.push(line.to_owned()),
        || (source.chunks.get() >= 2).then_some(DecodeCancellationKind::Timeout),
    ).unwrap_err();
    assert_eq!(error, ArtifactBridgeError::Cancelled(DecodeCancellationKind::Timeout));
    assert_eq!(source.chunks.get(), 2);
    assert_eq!(source.completed_mappings.get(), 0);
    assert!(!lines.iter().any(|line| line.contains("STAGE=tensor") || line.contains("STAGE=complete")));
}

#[test]
fn continuing_control_preserves_weights_identity_receipt_and_stage_evidence() {
    let fixture = StreamingFixture::expected();
    let mut original_lines = Vec::new();
    let original = load_synthetic_with_contract(
        &fixture,
        ArtifactLoadBudget::streaming_only(28, 3),
        &contracts(),
        |line| original_lines.push(line.to_owned()),
    ).unwrap();
    let mut controlled_lines = Vec::new();
    let mut checkpoints = 0;
    let controlled = load_synthetic_with_contract_with_checkpoint(
        &fixture,
        ArtifactLoadBudget::streaming_only(28, 3),
        &contracts(),
        |line| controlled_lines.push(line.to_owned()),
        || { checkpoints += 1; None },
    ).unwrap();
    assert_eq!(controlled, original);
    assert_eq!(controlled_lines, original_lines);
    assert!(checkpoints > 4, "control must run inside tensor materialization");
}

#[test]
fn wide_row_sum_validation_remains_cancellable_after_all_mappings_are_read() {
    let mut fixture = StreamingFixture::expected();
    let mut contract = contracts()[1].clone();
    let columns = 3 * 64 * 1024 + 7;
    contract.shape = vec![1, columns as u32];
    let descriptor = &mut fixture.tensors[1];
    descriptor.shape = contract.shape.clone();
    descriptor.mapping_lengths = TensorMappingLengths {
        data: columns as u64,
        scale: 4,
        row_sum: 4,
    };
    fixture.tensors.remove(0);
    fixture.mappings.insert(contract.source_name.clone(), [
        vec![1; columns],
        1.0_f32.to_le_bytes().to_vec(),
        // A full uninterruptible row scan would report this mismatch instead.
        0_i32.to_le_bytes().to_vec(),
    ]);
    fixture.chunk_bytes = 64 * 1024;
    let source = ObservedSource::new(fixture);
    let mut after_mapping_checkpoints = 0;
    let error = load_synthetic_with_contract_with_checkpoint(
        &source,
        ArtifactLoadBudget::streaming_only(columns as u64 + 8, 64 * 1024),
        &[contract],
        |_| {},
        || {
            if source.completed_mappings.get() == 3 {
                after_mapping_checkpoints += 1;
                if after_mapping_checkpoints == 3 {
                    return Some(DecodeCancellationKind::PollQuota);
                }
            }
            None
        },
    ).unwrap_err();
    assert_eq!(source.completed_mappings.get(), 3);
    assert_eq!(error, ArtifactBridgeError::Cancelled(DecodeCancellationKind::PollQuota));
}
