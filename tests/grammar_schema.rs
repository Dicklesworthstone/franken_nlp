//! Model-free conformance coverage for the bounded v1 schema compiler.

use franken_nlp::grammar::{CompileLimits, ExactDecimal, SchemaError, compile_json_schema};

fn compile(source: &str) -> franken_nlp::grammar::CompiledSchema {
    compile_json_schema(source, CompileLimits::default()).expect("fixture schema must compile")
}

#[test]
fn schema_sampling_and_native_extraction_agree_on_unicode_lengths() {
    use franken_nlp::grammar::runtime::JsonProgram;
    let limits = CompileLimits { max_string_bytes: 4, ..CompileLimits::default() };
    let schema = r#"{"type":"object","additionalProperties":false,"required":["label"],"properties":{"label":{"type":"string","maxLength":1,"const":"🐈"}}}"#;
    let compiled = compile_json_schema(schema, limits).unwrap();
    let sample = compiled.sample_json().unwrap();
    assert_eq!(sample, r#"{"label":"🐈"}"#);
    JsonProgram::compile(schema, limits).unwrap().validate_json(&sample).unwrap();

    let schema = r#"{"type":"array","items":{"type":"string","maxLength":1}}"#;
    let compiled = compile_json_schema(schema, limits).unwrap();
    let native = JsonProgram::compile(schema, limits).unwrap();
    for (instance, valid) in [
        (r#"["é","🐈"]"#, true),
        (r#"["\uD83D\uDC08"]"#, true),
        (r#"["e\u0301"]"#, false),
        (r#"["ab"]"#, false),
    ] {
        assert_eq!(compiled.validate_json(instance).is_ok(), valid);
        assert_eq!(native.validate_json(instance).is_ok(), valid);
    }
    let narrow = CompileLimits { max_string_bytes: 3, ..limits };
    assert!(compile_json_schema(schema, narrow).unwrap().validate_json(r#"["🐈"]"#).is_err());
    assert!(JsonProgram::compile(schema, narrow).unwrap().validate_json(r#"["🐈"]"#).is_err());
}

#[test]
fn supported_nested_schema_samples_and_revalidates_without_a_model() {
    let compiled = compile(
        r#"{
          "type":"object",
          "additionalProperties":false,
          "properties":{
            "active":{"type":"boolean"},
            "count":{"type":"integer","enum":[1,2]},
            "label":{"type":"string","maxLength":12,"x-fnlp-source":"verbatim"},
            "ratio":{"type":"number","const":1.0},
            "tags":{"type":"array","maxItems":3,"items":{"type":"string"}},
            "nothing":{"type":"null"}
          },
          "required":["active","count","label","ratio","tags","nothing"]
        }"#,
    );
    let sample = compiled.sample_json().expect("sample must be valid");
    compiled
        .validate_json(&sample)
        .expect("sample must revalidate through the same exact parser");
    assert!(compiled.requires_verbatim_source());
    assert!(compiled.automaton().every_state_reaches_acceptance());
    assert!(compiled.estimate().state_count > 0);
    assert!(compiled.estimate().mask_cache_bytes > 0);

    compiled
        .validate_json(
            r#"{"active":false,"count":2,"label":"ok","ratio":1e0,"tags":["a","b"],"nothing":null}"#,
        )
        .expect("mathematically equal numeric const must validate");
}

#[test]
fn exact_decimal_equality_and_canonicalization_never_use_float_rounding() {
    let one = ExactDecimal::parse("1").expect("valid decimal");
    assert_eq!(one, ExactDecimal::parse("1.0").expect("valid decimal"));
    assert_eq!(one, ExactDecimal::parse("1e0").expect("valid decimal"));
    assert_eq!(
        ExactDecimal::parse("-0.000e12").expect("zero"),
        ExactDecimal::parse("0").expect("zero")
    );
    assert_eq!(
        ExactDecimal::parse("-0.000e12")
            .expect("zero")
            .canonical_spelling(),
        "0"
    );
    assert_eq!(
        ExactDecimal::parse("12.30")
            .expect("decimal")
            .canonical_spelling(),
        "1.23e1"
    );
    assert_eq!(
        ExactDecimal::parse("-9223372036854775808")
            .expect("i64 minimum")
            .canonical_spelling(),
        "-9223372036854775808"
    );
    assert!(ExactDecimal::parse("123456789012345678901234567890123456789").is_err());
    assert!(ExactDecimal::parse("1e309").is_err());
}

#[test]
fn mathematically_duplicate_enum_members_reject_before_automaton_build() {
    let error = compile_json_schema(
        r#"{"type":"number","enum":[1,1.0,1e0]}"#,
        CompileLimits::default(),
    )
    .expect_err("mathematically equal enum values must not fork generation");
    assert!(
        error
            .to_string()
            .contains("duplicate mathematically equal scalar")
    );
    assert_eq!(error.pointer(), "/enum/1");
}

#[test]
fn rejection_by_keyword_is_typed_and_pointer_located() {
    for keyword in [
        "$ref",
        "oneOf",
        "anyOf",
        "allOf",
        "not",
        "patternProperties",
        "uniqueItems",
        "contains",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "format",
        "pattern",
        "verbatim-normalized",
    ] {
        let schema = format!(r#"{{"type":"string","{keyword}":true}}"#);
        let error = compile_json_schema(&schema, CompileLimits::default())
            .expect_err("unsupported keyword must reject before model load");
        assert_eq!(error.keyword(), Some(keyword));
        assert_eq!(error.pointer(), format!("/{keyword}").as_str());
    }
    let error = compile_json_schema(
        r#"{"type":"object","additionalProperties":true}"#,
        CompileLimits::default(),
    )
    .expect_err("open objects are outside v1");
    assert_eq!(error.keyword(), Some("additionalProperties:true"));
}

#[test]
fn duplicate_keys_and_resource_caps_fail_before_automaton_allocation() {
    let duplicate = compile_json_schema(
        r#"{"type":"string","type":"string"}"#,
        CompileLimits::default(),
    )
    .expect_err("duplicate schema keys must not overwrite");
    assert!(matches!(duplicate, SchemaError::DuplicateKey { .. }));

    let limits = CompileLimits {
        max_states: 1,
        ..CompileLimits::default()
    };
    let error = compile_json_schema(
        r#"{"type":"object","additionalProperties":false,"properties":{"x":{"type":"string"}},"required":["x"]}"#,
        limits,
    )
    .expect_err("state cap must reject before automaton allocation");
    assert!(matches!(error, SchemaError::Resource { .. }));
    assert!(error.to_string().contains("before allocation"));
}

#[test]
fn validation_rejects_unknown_properties_nonintegers_and_overlong_arrays() {
    let compiled = compile(
        r#"{
          "type":"object",
          "additionalProperties":false,
          "properties":{
            "count":{"type":"integer"},
            "entries":{"type":"array","maxItems":1,"items":{"type":"null"}}
          },
          "required":["count","entries"]
        }"#,
    );
    assert!(
        compiled
            .validate_json(r#"{"count":1.5,"entries":[]}"#)
            .is_err()
    );
    assert!(
        compiled
            .validate_json(r#"{"count":1,"entries":[null,null]}"#)
            .is_err()
    );
    let error = compiled
        .validate_json(r#"{"count":1,"entries":[],"surplus":true}"#)
        .expect_err("additionalProperties:false is an instance boundary");
    assert_eq!(error.pointer(), "/surplus");
}

#[test]
fn arbitrary_byte_like_input_never_panics_the_compiler() {
    let mut state = 0x6d2b_79f5_u32;
    for _ in 0..256 {
        let mut bytes = Vec::with_capacity(64);
        for _ in 0..64 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            bytes.push((state >> 24) as u8);
        }
        let input = String::from_utf8_lossy(&bytes);
        let result =
            std::panic::catch_unwind(|| compile_json_schema(&input, CompileLimits::default()));
        assert!(result.is_ok(), "compiler panicked for fuzz seed");
    }
}

#[test]
fn source_bound_schema_commands_compile_and_sample_the_document_language() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    fn invoke(args: &[&str], input: &[u8]) -> std::process::Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_fnlp"))
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn().unwrap();
        child.stdin.take().unwrap().write_all(input).unwrap();
        child.wait_with_output().unwrap()
    }

    let schema = "tests/fixtures/schema/accept-grounded-choice.schema.json";
    let document = "Private source with 東京.".as_bytes();
    let checked = invoke(&["schema", "check", schema, "--source", "-"], document);
    assert!(checked.status.success());
    assert!(checked.stdout.is_empty());
    assert!(String::from_utf8_lossy(&checked.stderr).contains("source_product=BOUND"));
    let sample = invoke(&["schema", "sample", schema, "--source", "-"], document);
    assert!(sample.status.success());
    assert_eq!(String::from_utf8(sample.stdout).unwrap(), "{\"city\":\"東京\"}\n");
    assert!(!String::from_utf8_lossy(&sample.stderr).contains("東京"));

    for mode in ["check", "sample"] {
        let missing = invoke(&["schema", mode, schema, "--source", "-"], b"elsewhere");
        assert_eq!(missing.status.code(), Some(8));
        assert!(missing.stdout.is_empty());
        assert!(!String::from_utf8_lossy(&missing.stderr).contains("elsewhere"));
    }

    let from_file = invoke(&["schema", "sample", "-", "--source", "Cargo.toml"],
        br#"{"type":"string","enum":["[package]","missing-value"],"x-fnlp-source":"verbatim"}"#);
    assert!(from_file.status.success());
    assert_eq!(from_file.stdout, b"\"[package]\"\n");

    let duplicate_stdin = invoke(&["schema", "check", "-", "--source", "-"], b"");
    assert_eq!(duplicate_stdin.status.code(), Some(2));
    let invalid = invoke(&["schema", "check", schema, "--source", "-"], &[0xff]);
    assert_eq!(invalid.status.code(), Some(4));
    let oversized = invoke(&["schema", "sample", schema, "--source", "-"], &vec![b'A'; 1024 * 1024 + 1]);
    assert_eq!(oversized.status.code(), Some(9));
    assert!(oversized.stdout.is_empty());
}

#[test]
fn schema_sampling_reserves_the_minimum_for_every_required_sibling() {
    let schema = r#"{"type":"object","additionalProperties":false,"required":["a","b","c"],"properties":{"a":{"type":"boolean"},"b":{"type":"string","enum":["aaaa","z"]},"c":{"type":"boolean","enum":[false,true]}}}"#;
    let minimum = r#"{"a":true,"b":"z","c":true}"#;
    let preferred = r#"{"a":false,"b":"aaaa","c":false}"#;
    for cap in minimum.len()..=preferred.len() {
        let limits = CompileLimits { max_output_bytes: cap, ..CompileLimits::default() };
        let compiled = compile_json_schema(schema, limits).unwrap();
        assert_eq!(compiled.estimate().minimum_output_bytes, minimum.len());
        let sample = compiled.sample_json().unwrap();
        assert!(sample.len() <= cap);
        compiled.validate_json(&sample).unwrap();
        if cap == minimum.len() { assert_eq!(sample, minimum); }
        if cap == preferred.len() { assert_eq!(sample, preferred); }
    }
}

#[test]
fn resource_caps_include_the_shared_accept_state_and_root_transition() {
    let schema = r#"{"type":"string"}"#;
    let compiled = compile(schema);
    let estimate = compiled.estimate();
    assert_eq!(estimate.state_count, compiled.automaton().state_count());
    assert_eq!(estimate.transition_count, compiled.automaton().transition_count());
    for limits in [
        CompileLimits { max_states: estimate.state_count - 1, ..CompileLimits::default() },
        CompileLimits { max_transitions: estimate.transition_count - 1, ..CompileLimits::default() },
        CompileLimits { max_mask_bytes: estimate.mask_cache_bytes - 1, ..CompileLimits::default() },
    ] {
        assert!(matches!(compile_json_schema(schema, limits), Err(SchemaError::Resource { .. })));
    }
}

#[test]
fn local_definitions_use_the_same_grammar_and_validator_as_inline_fields() {
    use franken_nlp::grammar::runtime::JsonProgram;
    let schema = r##"{
        "$defs":{
            "count":{"type":"integer","const":9007199254740993},
            "record":{"type":"object","properties":{"$ref":{"$ref":"#/$defs/count"}},
                "required":["$ref"],"additionalProperties":false}
        },
        "type":"array","minItems":2,"maxItems":2,"items":{"$ref":"#/$defs/record"}
    }"##;
    let inline = r#"{"type":"array","minItems":2,"maxItems":2,"items":{
        "type":"object","properties":{"$ref":{"type":"integer","const":9007199254740993}},
        "required":["$ref"],"additionalProperties":false}}"#;
    let compiled = compile(schema);
    assert_eq!(compiled.root(), compile(inline).root());
    assert_eq!(compiled.estimate(), compile(inline).estimate());
    let program = JsonProgram::compile(schema, CompileLimits::default()).unwrap();
    let valid = r#"[{"$ref":9007199254740993},{"$ref":9007199254740993}]"#;
    assert_eq!(program.sample_json().unwrap(), valid);
    for (value, expected) in [(valid.to_owned(), true),
        (valid.replacen("9007199254740993", "9007199254740992", 1), false)] {
        let mut state = program.initial_state();
        assert_eq!(state.consume_bytes(value.as_bytes()) && state.is_accepting(), expected);
        assert_eq!(compiled.validate_json(&value).is_ok(), expected);
        assert_eq!(program.validate_json(&value).is_ok(), expected);
    }
}

#[test]
fn local_source_definitions_bind_each_instance_to_the_actual_document() {
    use franken_nlp::grammar::runtime::JsonProgram;
    let schema = r##"{"$defs":{
        "place":{"type":"string","enum":["Lima","Oslo"],"x-fnlp-source":"verbatim"},
        "pair":{"type":"array","minItems":2,"maxItems":2,"items":{"$ref":"#/$defs/place"}}
    },"$ref":"#/$defs/pair"}"##;
    assert!(JsonProgram::compile(schema, CompileLimits::default()).is_err());
    let run = JsonProgram::compile_with_source(schema, "Lima", CompileLimits::default(), Default::default()).unwrap();
    let witness = run.sample_json().unwrap();
    assert_eq!(witness, r#"["Lima","Lima"]"#);
    assert_eq!(run.source_fields(&witness).unwrap().len(), 2);
    assert!(run.validate_json(r#"["Lima","Oslo"]"#).is_err());
}

#[test]
fn local_reference_errors_and_expansion_limits_fail_before_execution() {
    let limits = CompileLimits::default();
    for schema in [
        r##"{"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"}"##,
        r##"{"$defs":{"a":{"type":"null"}},"$ref":"#/$defs/missing"}"##,
        r##"{"$defs":{"a":{"type":"null"}},"$ref":"#/$defs/a","type":"null"}"##,
        r##"{"$defs":{"a":{"type":"null"}},"$ref":"https://example.invalid/a"}"##,
        r##"{"$defs":{"a":{"type":"null"}},"$ref":"#/$defs/a/type"}"##,
        r##"{"$defs":{"unused":{"$ref":"#/$defs/unused"}},"type":"null"}"##,
        r##"{"$defs":{"unused":{"type":"string","pattern":".*"}},"type":"null"}"##,
    ] { assert!(compile_json_schema(schema, limits).is_err(), "{schema}"); }
    let mut defs = serde_json::Map::new();
    defs.insert("d0".into(), serde_json::json!({"type":"boolean"}));
    for n in 1..14 {
        let child = serde_json::json!({"$ref": format!("#/$defs/d{}", n-1)});
        defs.insert(format!("d{n}"), serde_json::json!({"type":"object","additionalProperties":false,
            "properties":{"a":child,"b":child}}));
    }
    let schema = serde_json::json!({"$defs":defs,"$ref":"#/$defs/d13"}).to_string();
    let result = compile_json_schema(&schema, CompileLimits { max_schema_bytes: schema.len(), ..limits });
    assert!(matches!(result, Err(SchemaError::Resource { .. })));
}

#[test]
fn generated_nullable_enums_accept_null_and_only_the_declared_values() {
    use franken_nlp::grammar::runtime::JsonProgram;
    for op in ["oneOf", "anyOf"] {
        for null_first in [true, false] {
            let nullable = serde_json::json!({"type":"null","const":null});
            let label = serde_json::json!({"$ref":"#/$defs/Label","description":"Categorize exactly"});
            let branches = if null_first { vec![nullable, label] } else { vec![label, nullable] };
            let mut field = serde_json::json!({"title":"Label","default":"unknown"});
            field[op] = branches.into();
            let schema = serde_json::json!({
                "$defs":{"Label":{"title":"Label","type":"string","enum":["ok","no"]}},
                "type":"object","properties":{"label":field},"required":["label"],
                "additionalProperties":false,
            }).to_string();
            let native = JsonProgram::compile(&schema, CompileLimits::default()).unwrap();
            let declared = compile(&schema);
            for (instance, legal) in [(r#"{"label":"ok"}"#, true), (r#"{"label":null}"#, true),
                (r#"{"label":"unknown"}"#, false), ("{}", false), (r#"{"label":0}"#, false)] {
                let mut state = native.initial_state();
                assert_eq!(state.consume_bytes(instance.as_bytes()) && state.is_accepting(), legal);
                assert_eq!(native.validate_json(instance).is_ok(), legal);
                assert_eq!(declared.validate_json(instance).is_ok(), legal);
            }
        }
    }
}

#[test]
fn nullable_union_source_branch_checks_membership_and_absence_separately() {
    use franken_nlp::grammar::runtime::JsonProgram;
    let schema = r#"{"description":"Extract an observed place, if present","anyOf":[
        {"type":"string","const":"Paris","x-fnlp-source":"verbatim"},{"type":"null"}],"default":null}"#;
    let run = |source| JsonProgram::compile_with_source(schema, source, CompileLimits::default(), Default::default()).unwrap();
    let absent = run("Lima");
    assert_eq!(absent.sample_json().unwrap(), "null");
    assert!(absent.source_fields("null").unwrap().is_empty());
    assert!(absent.validate_json(r#""Paris""#).is_err());
    let present = run("Paris");
    assert_eq!(present.source_fields(r#""Paris""#).unwrap().len(), 1);
    assert!(present.validate_json("null").is_ok());
}

#[test]
fn ambiguous_union_or_assertions_next_to_the_operator_still_fail_closed() {
    for schema in [
        r#"{"anyOf":[{"type":"string"},{"type":"integer"}]}"#,
        r#"{"oneOf":[{"type":["string","null"]},{"type":"null"}]}"#,
        r#"{"oneOf":[{"type":"null"},{"type":"null"}]}"#,
        r#"{"anyOf":[{"type":"string"},{"type":"number"},{"type":"null"}]}"#,
        r#"{"oneOf":[{"type":"integer"},{"type":"null"}],"enum":[null]}"#,
        r#"{"anyOf":[{"type":"integer"},{"type":"null","const":false}]}"#,
        r#"{"type":"boolean","description":[]}"#,
        r##"{"$ref":"#/$defs/X","title":true,"$defs":{"X":{"type":"integer"}}}"##,
    ] { assert!(compile_json_schema(schema, CompileLimits::default()).is_err(), "{schema}"); }
}

#[test]
fn minimum_length_counts_decoded_scalars_across_generation_and_both_validators() {
    use franken_nlp::grammar::runtime::JsonProgram;
    let schema = r#"{"type":"string","minLength":2,"maxLength":2}"#;
    let limits = CompileLimits { max_string_bytes: 5, ..CompileLimits::default() };
    let compiled = compile_json_schema(schema, limits).unwrap();
    let program = JsonProgram::compile(schema, limits).unwrap();
    assert_eq!(compiled.sample_json().unwrap(), r#""aa""#);
    assert_eq!(program.sample_json().unwrap(), r#""aa""#);
    for (json, legal) in [(r#""""#, false), (r#""🐈""#, false), (r#""🐈x""#, true),
        (r#""🐈é""#, false), (r#""é""#, true), (r#""\na""#, true), (r#""abc""#, false)] {
        assert_eq!(compiled.validate_json(json).is_ok(), legal);
        assert_eq!(program.validate_json(json).is_ok(), legal);
        let mut state = program.initial_state();
        assert_eq!(state.consume_bytes(json.as_bytes()) && state.is_accepting(), legal);
    }
    let narrow = CompileLimits { max_output_bytes: 4, ..limits };
    let program = JsonProgram::compile(schema, narrow).unwrap();
    for prefix in [b"\"\xc3".as_slice(), b"\"\\", b"\"a\""] {
        assert!(!program.initial_state().consume_bytes(prefix));
    }
    let logical = JsonProgram::compile(schema, CompileLimits { max_string_bytes: 4, ..limits }).unwrap();
    assert!(!logical.initial_state().consume_bytes(b"\"\xf0"));
    assert!(JsonProgram::compile(schema, CompileLimits { max_output_bytes: 3, ..limits }).is_err());
    assert!(compile_json_schema(r#"{"type":"string","minLength":2,"const":"é"}"#, limits).is_err());
    assert!(compile_json_schema(r#"{"type":"string","minLength":-1}"#, limits).is_err());
    let only_null = JsonProgram::compile(r#"{"type":["string","null"],"minLength":3,"maxLength":2}"#, limits).unwrap();
    assert_eq!(only_null.sample_json().unwrap(), "null");
}

#[test]
fn literal_only_fields_and_finite_unions_generate_and_validate_exactly() {
    use franken_nlp::grammar::runtime::JsonProgram;
    for (schema, legal, illegal) in [
        (r#"{"enum":["ok","unknown",null]}"#, vec![r#""ok""#, r#""unknown""#, "null"], vec!["true", r#""OK""#]),
        (r#"{"const":9007199254740993}"#, vec!["9007199254740993"], vec!["9007199254740992","null"]),
        (r#"{"enum":[true,null]}"#, vec!["true","null"], vec!["false","0"]),
        (r#"{"const":null}"#, vec!["null"], vec!["0"]),
        (r#"{"enum":[1,2.5,null]}"#, vec!["1","2.5e0","null"], vec!["2","true"]),
        (r#"{"anyOf":[{"const":1},{"enum":[1.0,2,null]},{"const":4e0}]}"#,
            vec!["1","2","4","null"], vec!["3","false"]),
        (r#"{"oneOf":[{"const":1},{"enum":[1.0,2,null]},{"const":4e0}]}"#,
            vec!["2","4","null"], vec!["1","3"]),
        (r##"{"$defs":{"statuses":{"enum":["a","b",null]}},"oneOf":[{"$ref":"#/$defs/statuses"},{"enum":["b",null,"c"]}]}"##,
            vec![r#""a""#,r#""c""#], vec![r#""b""#,"null"]),
        (r#"{"type":"object","properties":{"state":{"const":"ready"}},"additionalProperties":false,"required":["state"]}"#,
            vec![r#"{"state":"ready"}"#], vec![r#"{"state":null}"#,"{}"]),
    ] {
        let native = JsonProgram::compile(schema, CompileLimits::default()).unwrap();
        let declaration = compile(schema);
        for output in [native.sample_json().unwrap(), declaration.sample_json().unwrap()] {
            assert!(legal.contains(&output.as_str()), "{schema} {output}");
        }
        for (instance, expected) in legal.iter().map(|s| (s, true)).chain(illegal.iter().map(|s| (s, false))) {
            let mut state = native.initial_state();
            assert_eq!(state.consume_bytes(instance.as_bytes()) && state.is_accepting(), expected);
            assert_eq!(native.validate_json(instance).is_ok(), expected);
            assert_eq!(declaration.validate_json(instance).is_ok(), expected);
        }
    }
    for schema in [
        r#"{"description":"unrestricted"}"#, r#"{"const":[]}"#, r#"{"enum":[1,1.0]}"#,
        r#"{"enum":[false,"false"]}"#, r#"{"oneOf":[{"const":1e1},{"const":10.0}]}"#,
        r#"{"anyOf":[{"const":"x","x-fnlp-source":"verbatim"},{"const":"y"}]}"#,
        r#"{"anyOf":[{"const":"x"},{"enum":["y"],"unknown":false}]}"#,
    ] { assert!(compile_json_schema(schema, CompileLimits::default()).is_err(), "{schema}"); }
}
