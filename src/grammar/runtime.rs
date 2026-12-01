//! Executable, bounded canonical JSON byte language for constrained decoding.
//!
//! The descriptive compiler graph is not an execution machine. This module
//! supplies its missing byte transitions. A clone owns only a bounded parser
//! stack; schema/literal data are borrowed, and generated documents are never
//! copied into vocabulary-trie states. Every accepted prefix has a completion
//! within the output-byte bound. Bound source fields additionally advance a
//! request-owned substring cursor; unbound source annotations still refuse.

use crate::validation::{JsonValue as ValidationValue, JsonLimits, parse_json_with_limits, validate_value};

use super::{
    compiler::{CompileLimits, CompiledSchema, SchemaNode, SourceAnnotation, compile_json_schema},
    mask::ByteState,
    source_index::{SourceCursor, SourceLanguage},
    schema::{ScalarValue, SchemaError, escape_json_string},
};

mod source;
mod string_floor;
use string_floor::Floors;
pub use source::{SOURCE_JSON_RUNTIME_VERSION, SourceCompileError, SourceRuntimeLimits};
pub(crate) use source::SourceValidationError;

/// Versioned canonical byte-language and code-point length semantics.
pub const JSON_RUNTIME_VERSION: &str = "canonical-json-runtime-v1";
const MAX_DEPTH: usize = 64;
const NUMBER_BYTES: usize = 48;

#[derive(Clone, Debug)]
struct Property {
    key: Vec<u8>,
    child: usize,
    required: bool,
    // Minimum encoded bytes for required fields starting here, including
    // one leading comma per required field and excluding the closing brace.
    required_suffix_bytes: usize,
}

#[derive(Clone, Debug)]
enum Kind {
    Nullable(usize),
    Object(Vec<Property>),
    Array { child: usize, minimum: usize, maximum: usize },
    String { max_bytes: usize, min_chars: usize, max_chars: usize, verbatim: bool },
    Number { integer: bool },
    BoundedInteger { minimum: i128, maximum: i128, step: std::num::NonZeroU128 },
    Literals(Vec<Vec<u8>>),
}

#[derive(Clone, Debug)]
struct Node {
    kind: Kind,
    minimum: usize,
}

/// Compile once, then borrow for any number of independent request states.
#[derive(Clone, Debug)]
pub struct JsonProgram {
    schema: CompiledSchema,
    nodes: Vec<Node>,
    root: usize,
    max_output_bytes: usize,
    source: Option<source::SourceBinding>,
    floors: Floors,
}

/// Model-free declaration checks for private, already parsed gold values.
/// This owns no executable states, source binding or acceptance authority.
/// Actual source-bound enum feasibility remains the native planner's check.
pub(crate) struct JsonValidationSchema {
    root: SchemaNode,
    requires_source: bool,
}
impl JsonValidationSchema {
    pub(crate) fn compile(source: &str, limits: CompileLimits) -> Result<Self, SchemaError> {
        let schema = compile_json_schema(source, limits)?;
        let mut nodes = Vec::new();
        // The declaration may contain verbatim enums without an invented
        // document. Only this non-executable validator permits that state.
        let root = build(schema.root(), &mut nodes, limits.max_states, 0, None, true, &Floors::new())?
            .ok_or_else(|| invalid("empty schema language"))?;
        if nodes[root].minimum > limits.max_output_bytes { return Err(resource("no JSON value fits output byte limit")); }
        Ok(Self { root: schema.root().clone(), requires_source: schema.requires_verbatim_source() })
    }
    pub(crate) fn root(&self) -> &SchemaNode { &self.root }
    pub(crate) fn requires_verbatim_source(&self) -> bool { self.requires_source }
    pub(crate) fn validate_value(&self, value: &ValidationValue) -> Result<(), SchemaError> {
        validate_value(&self.root, value).map_err(|_| invalid("independent JSON validation failed"))
    }
}

impl JsonProgram {
    /// Compile the existing supported schema subset with standard code-point
    /// string-length bounds, separate from the engine's UTF-8 byte cap.
    pub fn compile(source: &str, limits: CompileLimits) -> Result<Self, SchemaError> {
        Self::compile_bound(compile_json_schema(source, limits)?, limits, None, Floors::new())
    }

    fn compile_bound(schema: CompiledSchema, limits: CompileLimits, binding: Option<source::SourceBinding>, floors: Floors) -> Result<Self, SchemaError> {
        if schema.requires_verbatim_source() && binding.is_none() {
            return Err(SchemaError::UnsupportedKeyword {
                pointer: "$".to_owned(), keyword: "runtime source-product gate".to_owned(),
            });
        }
        let mut nodes = Vec::new();
        let root = build(schema.root(), &mut nodes, limits.max_states, 0,
            binding.as_ref().map(|b| &b.language), false, &floors)?
            .ok_or_else(|| invalid("no schema value satisfies the source constraints"))?;
        if nodes[root].minimum > limits.max_output_bytes {
            return Err(resource("no JSON value fits output byte limit"));
        }
        Ok(Self {
            schema, nodes, root, max_output_bytes: limits.max_output_bytes, source: binding, floors,
        })
    }

    #[must_use]
    pub fn initial_state(&self) -> JsonState<'_> {
        JsonState { program: self, stack: vec![Frame::Value(self.root)], used: 0, failed: false }
    }

    #[must_use]
    pub const fn max_output_bytes(&self) -> usize { self.max_output_bytes }

    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len() + self.floors.values().map(string_floor::GroundedFloor::node_count).sum::<usize>()
    }

    /// Private addressed-sampling authority over the ACTUAL compiled program,
    /// including Unicode rules, source bytes and independent verification
    /// limits. This never accepts a caller's declared schema digest in place
    /// of executable authority, allocates, or exposes a content fingerprint.
    pub(crate) fn sampling_digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        fn number(hash: &mut Sha256, value: usize) { hash.update((value as u64).to_be_bytes()); }
        fn bytes(hash: &mut Sha256, value: &[u8]) { number(hash, value.len()); hash.update(value); }
        // Preserve the v1 sampling digest layout using the schema's length rules.
        fn lengths(hash: &mut Sha256, schema: &SchemaNode) {
            if let SchemaNode::Nullable(inner) = schema {
                hash.update([2]); lengths(hash, inner); return;
            }
            let max_chars = match schema {
                SchemaNode::String { max_chars, .. } => *max_chars,
                _ => None,
            };
            hash.update([u8::from(max_chars.is_some())]);
            number(hash, max_chars.unwrap_or(0));
            if let SchemaNode::Object { properties, .. } = schema {
                number(hash, properties.len());
                for (key, child) in properties { bytes(hash, key.as_bytes()); lengths(hash, child); }
            } else { number(hash, 0); }
            if let SchemaNode::Array { items, .. } | SchemaNode::ArrayWithMinimum { items, .. } = schema {
                hash.update([1]); lengths(hash, items);
            } else { hash.update([0]); }
        }
        // Node literals below bind exact scalar values without allocating
        // decimal/string renderings. Retain declaration distinctions and
        // source annotations that affect independent final validation too.
        fn declaration(hash: &mut Sha256, schema: &SchemaNode) {
            match schema {
                SchemaNode::Nullable(inner) => { hash.update([8]); declaration(hash, inner); }
                SchemaNode::Object { properties, required } => {
                    hash.update([0]); number(hash, properties.len()); number(hash, required.len());
                    for (key, child) in properties {
                        bytes(hash, key.as_bytes()); hash.update([u8::from(required.contains(key))]);
                        declaration(hash, child);
                    }
                }
                SchemaNode::Array { items, max_items } => {
                    hash.update([1]); number(hash, *max_items); declaration(hash, items);
                }
                SchemaNode::ArrayWithMinimum { items, min_items, max_items } => {
                    hash.update([6]); number(hash, *min_items); number(hash, *max_items); declaration(hash, items);
                }
                SchemaNode::String { max_bytes, min_chars, allowed, source, .. } => {
                    if *min_chars > 0 { hash.update([9]); number(hash, *min_chars); }
                    hash.update([2, u8::from(allowed.is_some()), u8::from(*source == SourceAnnotation::Verbatim)]);
                    number(hash, *max_bytes);
                }
                SchemaNode::BoundedInteger { minimum, maximum, step, allowed } => {
                    if step.get() != 1 { hash.update([10]); hash.update(step.get().to_be_bytes()); }
                    hash.update([7, u8::from(allowed.is_some())]);
                    hash.update(minimum.to_be_bytes()); hash.update(maximum.to_be_bytes());
                }
                SchemaNode::Number { integer, allowed } => hash.update([3, u8::from(*integer), u8::from(allowed.is_some())]),
                SchemaNode::Boolean { allowed } => hash.update([4, u8::from(allowed.is_some())]),
                SchemaNode::Null { allowed } => hash.update([5, u8::from(allowed.is_some())]),
            }
        }
        let mut hash = Sha256::new();
        bytes(&mut hash, b"fnlp-compiled-json-sampling-authority-v1");
        bytes(&mut hash, JSON_RUNTIME_VERSION.as_bytes());
        bytes(&mut hash, self.version().as_bytes());
        number(&mut hash, self.root); number(&mut hash, self.max_output_bytes);
        declaration(&mut hash, self.schema.root()); lengths(&mut hash, self.schema.root());
        number(&mut hash, self.nodes.len());
        for node in &self.nodes {
            number(&mut hash, node.minimum);
            match &node.kind {
                Kind::Nullable(child) => { hash.update([7]); number(&mut hash, *child); }
                Kind::Object(properties) => {
                    hash.update([0]); number(&mut hash, properties.len());
                    for property in properties {
                        bytes(&mut hash, &property.key); number(&mut hash, property.child);
                        hash.update([u8::from(property.required)]);
                    }
                }
                Kind::Array { child, minimum, maximum } => {
                    if *minimum == 0 { hash.update([1]); }
                    else { hash.update([5]); number(&mut hash, *minimum); }
                    number(&mut hash, *child); number(&mut hash, *maximum);
                }
                Kind::String { max_bytes, max_chars, verbatim, .. } => {
                    hash.update([2, u8::from(*verbatim)]); number(&mut hash, *max_bytes); number(&mut hash, *max_chars);
                }
                Kind::BoundedInteger { minimum, maximum, .. } => {
                    hash.update([6]); hash.update(minimum.to_be_bytes()); hash.update(maximum.to_be_bytes());
                }
                Kind::Number { integer } => hash.update([3, u8::from(*integer)]),
                Kind::Literals(literals) => {
                    hash.update([4]); number(&mut hash, literals.len());
                    for literal in literals { bytes(&mut hash, literal); }
                }
            }
        }
        hash.update([u8::from(self.source.is_some())]);
        if let Some(source) = &self.source {
            bytes(&mut hash, super::source_index::SOURCE_LANGUAGE_VERSION.as_bytes());
            bytes(&mut hash, source.language.source().as_bytes());
            let limits = source.limits;
            number(&mut hash, limits.index.max_source_bytes); number(&mut hash, limits.index.max_index_bytes);
            hash.update(limits.index.max_build_steps.to_be_bytes()); number(&mut hash, limits.index.max_matches);
            number(&mut hash, limits.verification.max_fields); number(&mut hash, limits.verification.max_matches);
            hash.update(limits.verification.max_scan_steps.to_be_bytes());
        }
        hash.finalize().into()
    }

    /// Produce a shortest canonical witness of this executable grammar. In
    /// source-bound programs, literal choices already reflect the actual
    /// document. Replay the witness and run the independent verifier before
    /// making any bytes available to the caller.
    pub fn sample_json(&self) -> Result<String, SchemaError> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.nodes[self.root].minimum)
            .map_err(|_| resource("sample allocation refused"))?;
        self.write_minimum(self.root, &mut bytes)?;
        let mut state = self.initial_state();
        if !state.consume_bytes(&bytes) || !state.is_accepting() {
            return Err(invalid("sample failed executable grammar validation"));
        }
        let text = String::from_utf8(bytes).map_err(|_| invalid("sample is not UTF-8"))?;
        self.validate_json(&text)?;
        Ok(text)
    }

    fn write_minimum(&self, node: usize, bytes: &mut Vec<u8>) -> Result<(), SchemaError> {
        match &self.nodes[node].kind {
            Kind::Nullable(child) => {
                if self.nodes[*child].minimum < 4 { self.write_minimum(*child, bytes)?; }
                else { bytes.extend_from_slice(b"null"); }
            }
            Kind::Object(properties) => {
                bytes.push(b'{');
                for (i, field) in properties.iter().filter(|field| field.required).enumerate() {
                    if i != 0 { bytes.push(b','); }
                    bytes.extend_from_slice(&field.key);
                    self.write_minimum(field.child, bytes)?;
                }
                bytes.push(b'}');
            }
            Kind::Array { child, minimum, .. } => {
                bytes.push(b'[');
                for index in 0..*minimum {
                    if index != 0 { bytes.push(b','); }
                    self.write_minimum(*child, bytes)?;
                }
                bytes.push(b']');
            }
            Kind::String { min_chars, verbatim, .. } => {
                bytes.push(b'"');
                if *verbatim && *min_chars > 0 { self.floors[min_chars].sample(bytes); }
                else { bytes.extend(std::iter::repeat_n(b'a', *min_chars)); }
                bytes.push(b'"');
            }
            Kind::BoundedInteger { minimum, maximum, .. } =>
                bytes.extend_from_slice(0_i128.clamp(*minimum, *maximum).to_string().as_bytes()),
            Kind::Number { .. } => bytes.push(b'0'),
            Kind::Literals(values) => {
                // Stored in byte order; ties are deterministic.
                let minimum = values.iter().min_by_key(|value| value.len())
                    .ok_or_else(|| invalid("empty literal language"))?;
                bytes.extend_from_slice(minimum);
            }
        }
        Ok(())
    }

    /// Independent whole-value verification, never acceptance by parser state.
    /// The existing validator receives schema data, not transitions or masks.
    pub fn validate_json(&self, text: &str) -> Result<(), SchemaError> {
        match self.validate_json_with_checkpoints(text, || Ok::<(), std::convert::Infallible>(())) {
            Ok(()) => Ok(()),
            Err(SourceValidationError::Schema(error)) => Err(error),
            Err(SourceValidationError::Cancelled(never)) => match never {},
        }
    }

    /// Complete declarative validation for a composed value whose original
    /// chunk evidence is retained separately. No source-membership authority
    /// is minted here and the originating chunk's output byte cap is not a
    /// whole-document cap. Includes Unicode scalar-length rules.
    pub(crate) fn validate_declarative_value(&self, value: &ValidationValue) -> Result<(), SchemaError> {
        validate_value(self.schema.root(), value).map_err(|_| invalid("independent JSON validation failed"))
    }

    fn validated_value(&self, text: &str) -> Result<ValidationValue, SchemaError> {
        if text.len() > self.max_output_bytes { return Err(resource("output byte limit exceeded")); }
        let value = parse_json_with_limits(text, JsonLimits {
            max_container_entries: self.max_output_bytes,
            ..JsonLimits::for_schema_instance(self.max_output_bytes)
        }).map_err(|_| invalid("independent JSON parsing failed"))?;
        validate_value(self.schema.root(), &value)
            .map_err(|_| invalid("independent JSON validation failed"))?;
        Ok(value)
    }
}

fn resource(reason: &str) -> SchemaError {
    SchemaError::Resource { pointer: "$".to_owned(), reason: reason.to_owned() }
}
fn invalid(reason: &str) -> SchemaError {
    SchemaError::InvalidSchema { pointer: "$".to_owned(), reason: reason.to_owned() }
}
// None denotes a valid declaration with no value for this particular source.
// A caller may omit such a property or emit an empty array. Resource and
// malformed-declaration errors remain errors throughout the tree.
fn build(schema: &SchemaNode, nodes: &mut Vec<Node>,
    cap: usize, depth: usize, source: Option<&SourceLanguage>, declaration_only: bool, floors: &Floors) -> Result<Option<usize>, SchemaError> {
    if depth > MAX_DEPTH || nodes.len() >= cap { return Err(resource("runtime schema state limit exceeded")); }
    let literals = |values: &[ScalarValue]| {
        let mut bytes: Vec<_> = values.iter().map(|v| v.canonical_json().into_bytes()).collect();
        bytes.sort();
        Kind::Literals(bytes)
    };
    let kind = match schema {
        SchemaNode::Nullable(inner) => match build(inner, nodes, cap, depth, source, declaration_only, floors)? {
            Some(child) => Kind::Nullable(child),
            None => Kind::Literals(vec![b"null".to_vec()]),
        },
        SchemaNode::Object { properties, required } => {
            let mut fields = Vec::new();
            let mut possible = true;
            for (name, child) in properties {
                let required = required.contains(name);
                match build(child, nodes, cap, depth + 1, source, declaration_only, floors)? {
                    Some(child) => fields.push(Property {
                        key: format!("{}:", escape_json_string(name)).into_bytes(),
                        child,
                        required,
                        required_suffix_bytes: 0,
                    }),
                    None if required => possible = false,
                    None => {}
                }
            }
            if !possible { return Ok(None); }
            // Compute this after source binding has eliminated impossible
            // optional fields. All request states share the compiled suffixes.
            let mut required_bytes = 0_usize;
            for field in fields.iter_mut().rev() {
                if field.required {
                    required_bytes = required_bytes.checked_add(1)
                        .and_then(|n| n.checked_add(field.key.len()))
                        .and_then(|n| n.checked_add(nodes[field.child].minimum))
                        .ok_or_else(|| resource("minimum output overflow"))?;
                }
                field.required_suffix_bytes = required_bytes;
            }
            Kind::Object(fields)
        }
        SchemaNode::Array { items, max_items } | SchemaNode::ArrayWithMinimum { items, max_items, .. } => {
            let minimum = schema.minimum_items();
            match build(items, nodes, cap, depth + 1, source, declaration_only, floors)? {
                Some(child) => Kind::Array { child, minimum, maximum: *max_items },
                None if minimum > 0 => return Ok(None),
                None => Kind::Literals(vec![b"[]".to_vec()]),
            }
        }
        SchemaNode::String { max_bytes, min_chars, max_chars, allowed, source: annotation } => {
            let verbatim = *annotation == SourceAnnotation::Verbatim;
            let max_chars = max_chars.unwrap_or(usize::MAX);
            if let Some(values) = allowed {
                if verbatim && !declaration_only {
                    let index = source.ok_or_else(|| invalid("source annotation has no binding"))?;
                    let filtered: Vec<_> = values.iter().filter(|v| {
                        let ScalarValue::String(text) = v else { return false; };
                        let mut cursor = index.cursor();
                        text.bytes().all(|b| cursor.push_byte(b)) && cursor.is_accepting()
                    }).cloned().collect();
                    if filtered.is_empty() { return Ok(None); }
                    literals(&filtered)
                } else { literals(values) }
            } else {
                if verbatim && *min_chars > 0 && !declaration_only && floors[min_chars].tail(0).is_none() {
                    return Ok(None);
                }
                Kind::String { max_bytes: *max_bytes, min_chars: *min_chars, max_chars, verbatim }
            }
        }
        SchemaNode::BoundedInteger { minimum, maximum, step, allowed } => match allowed {
            Some(values) => literals(values),
            None => Kind::BoundedInteger { minimum: *minimum, maximum: *maximum, step: *step },
        },
        SchemaNode::Number { integer, allowed } => match allowed {
            Some(values) => literals(values), None => Kind::Number { integer: *integer },
        },
        SchemaNode::Boolean { allowed } => match allowed {
            Some(values) => literals(values), None => Kind::Literals(vec![b"false".to_vec(), b"true".to_vec()]),
        },
        SchemaNode::Null { allowed } => match allowed {
            Some(values) => literals(values), None => Kind::Literals(vec![b"null".to_vec()]),
        },
    };
    let minimum = match &kind {
        Kind::Nullable(child) => 4.min(nodes[*child].minimum),
        Kind::Object(fields) => {
            let required = fields.first().map_or(0, |field| field.required_suffix_bytes);
            // The opening brace takes the place of the first comma.
            required.max(1).checked_add(1).ok_or_else(|| resource("minimum output overflow"))?
        }
        Kind::Array { child, minimum, .. } => nodes[*child].minimum.checked_mul(*minimum)
            .and_then(|n| n.checked_add(minimum.saturating_sub(1)))
            .and_then(|n| n.checked_add(2)).ok_or_else(|| resource("minimum array output overflow"))?,
        Kind::String { min_chars, verbatim, .. } => {
            let body = if *verbatim && *min_chars > 0 && !declaration_only {
                floors[min_chars].tail(0).ok_or_else(|| invalid("empty source string floor"))?
            } else { *min_chars };
            body.checked_add(2).ok_or_else(|| resource("minimum string output overflow"))?
        }
        Kind::BoundedInteger { minimum, maximum, .. } => 0_i128.clamp(*minimum, *maximum).to_string().len(),
        Kind::Number { .. } => 1,
        Kind::Literals(values) => values.iter().map(Vec::len).min().ok_or_else(|| invalid("empty scalar language"))?,
    };
    if nodes.len() >= cap { return Err(resource("runtime schema state limit exceeded")); }
    let id = nodes.len();
    nodes.push(Node { kind, minimum });
    Ok(Some(id))
}

#[derive(Clone, Debug)]
enum Frame<'a> {
    Value(usize),
    NullTail(usize),
    ObjectNext { node: usize, next: usize, close: bool },
    ObjectAfter { node: usize, next: usize },
    Key { node: usize, choices: Vec<usize>, position: usize },
    ArrayNext { node: usize, count: usize, close: bool },
    ArrayAfter { node: usize, count: usize },
    Literal { node: usize, choices: std::ops::Range<usize>, position: usize },
    String { node: usize, bytes: usize, chars: usize, mode: StringMode, source: Option<SourceCursor<'a>>, floor: Option<usize> },
    Number { node: usize, bytes: [u8; NUMBER_BYTES], len: usize, tail: usize },
}

#[derive(Clone, Copy, Debug)]
enum StringMode {
    Plain,
    Escape,
    Unicode { position: usize, high: u8 },
    Utf8 { remaining: u8, width: u8, low: u8, high: u8 },
}

/// A request-owned exact byte state, suitable for `VocabMaskOracle`.
#[derive(Clone, Debug)]
pub struct JsonState<'a> {
    program: &'a JsonProgram,
    stack: Vec<Frame<'a>>,
    used: usize,
    failed: bool,
}

impl<'a> JsonState<'a> {
    /// Acceptance allows EOS; it does not automatically truncate a number or
    /// an enum whose accepted spelling prefixes another accepted spelling.
    #[must_use]
    pub fn is_accepting(&self) -> bool {
        !self.failed && (self.stack.is_empty() || (self.stack.len() == 1 && self.frame_minimum(&self.stack[0]) == Some(0)))
    }

    #[must_use]
    pub const fn consumed_bytes(&self) -> usize { self.used }

    pub fn consume_bytes(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&byte| self.consume(byte))
    }

    fn fields(&self, node: usize) -> &[Property] {
        let Kind::Object(fields) = &self.program.nodes[node].kind else { unreachable!("object frame") };
        fields
    }
    fn literals(&self, node: usize) -> &[Vec<u8>] {
        let Kind::Literals(values) = &self.program.nodes[node].kind else { unreachable!("literal frame") };
        values
    }
    fn array(&self, node: usize) -> (usize, usize, usize) {
        let Kind::Array { child, minimum, maximum } = self.program.nodes[node].kind else { unreachable!("array frame") };
        (child, minimum, maximum)
    }
    fn object_tail(&self, node: usize, next: usize, comma: bool) -> usize {
        let required = self.fields(node).get(next).map_or(0, |field| field.required_suffix_bytes);
        required + usize::from(comma || required == 0)
    }
    fn frame_minimum(&self, frame: &Frame<'_>) -> Option<usize> {
        Some(match frame {
            Frame::Value(node) => self.program.nodes[*node].minimum,
            Frame::NullTail(position) => 4 - position,
            Frame::ObjectAfter { node, next } => self.object_tail(*node, *next, true),
            Frame::ObjectNext { node, next, close } => {
                let fields = self.fields(*node);
                if *close || fields.get(*next).is_some_and(|field| field.required_suffix_bytes != 0) {
                    self.object_tail(*node, *next, false)
                } else {
                    fields[*next..].iter().map(|f| f.key.len() + self.program.nodes[f.child].minimum + 1).min()?
                }
            }
            Frame::Key { node, choices, position } => choices.iter().map(|&i| {
                let field = &self.fields(*node)[i];
                field.key.len() - position + self.program.nodes[field.child].minimum + self.object_tail(*node, i + 1, true)
            }).min()?,
            Frame::ArrayNext { node, count, close } => {
                let (child, minimum, _) = self.array(*node);
                // An opening bracket can close immediately at minimum zero.
                // After a comma at least one more item is obligatory.
                let needed = minimum.saturating_sub(*count).max(usize::from(!*close));
                if needed == 0 { 1 } else {
                    let child_bytes = self.program.nodes[child].minimum;
                    child_bytes.checked_add(1)?.checked_mul(needed)?
                }
            }
            Frame::ArrayAfter { node, count } => {
                let (child, minimum, _) = self.array(*node);
                let needed = minimum.saturating_sub(*count);
                if needed == 0 { 1 } else {
                    let child_bytes = self.program.nodes[child].minimum;
                    child_bytes.checked_add(1)?.checked_mul(needed)?.checked_add(1)?
                }
            }
            Frame::Literal { node, choices, position } => self.literals(*node)[choices.clone()].iter()
                .map(|literal| literal.len() - position).min()?,
            Frame::String { node, chars, mode, source, floor, .. } => {
                let Kind::String { min_chars, .. } = self.program.nodes[*node].kind else { unreachable!("string frame") };
                if let Some(prefix) = floor {
                    return self.program.floors[&min_chars].tail(*prefix)?.checked_add(1);
                }
                let pending = usize::from(!matches!(mode, StringMode::Plain));
                let remaining = min_chars.saturating_sub(chars.checked_add(pending)?);
                let tail = match mode {
                    StringMode::Plain => 0,
                    StringMode::Escape => match source { Some(cursor) => source::escape_tail(cursor)?, None => 1 },
                    StringMode::Unicode { position, .. } => 4 - position,
                    StringMode::Utf8 { remaining, .. } => usize::from(*remaining),
                };
                remaining.checked_add(tail)?.checked_add(1)?
            }
            Frame::Number { tail, .. } => *tail,
        })
    }

    fn advance(&mut self, byte: u8) -> bool {
        // Epsilon expansion and scalar-delimiter replay consume no input.
        loop {
            let Some(frame) = self.stack.pop() else { return false; };
            match frame {
                Frame::NullTail(position) => {
                    if b"null"[position] != byte { return false; }
                    if position < 3 { self.stack.push(Frame::NullTail(position + 1)); }
                    return true;
                }
                Frame::Value(node) => match &self.program.nodes[node].kind {
                    Kind::Nullable(child) => {
                        // No other JSON type starts with 'n'.
                        if byte == b'n' { self.stack.push(Frame::NullTail(1)); return true; }
                        self.stack.push(Frame::Value(*child));
                    }
                    Kind::Object(_) => {
                        if byte != b'{' { return false; }
                        self.stack.push(Frame::ObjectNext { node, next: 0, close: true }); return true;
                    }
                    Kind::Array { .. } => {
                        if byte != b'[' { return false; }
                        self.stack.push(Frame::ArrayNext { node, count: 0, close: true }); return true;
                    }
                    Kind::String { verbatim, min_chars, .. } => {
                        if byte != b'"' { return false; }
                        let source = if *verbatim { self.program.source.as_ref().map(|b| b.language.cursor()) } else { None };
                        let floor = (*verbatim && *min_chars > 0).then_some(0);
                        self.stack.push(Frame::String { node, bytes: 0, chars: 0, mode: StringMode::Plain, source, floor }); return true;
                    }
                    Kind::Number { .. } | Kind::BoundedInteger { .. } =>
                        self.stack.push(Frame::Number { node, bytes: [0; NUMBER_BYTES], len: 0, tail: 1 }),
                    Kind::Literals(values) => self.stack.push(Frame::Literal { node, choices: 0..values.len(), position: 0 }),
                },
                Frame::ObjectNext { node, next, close } => {
                    let fields = self.fields(node);
                    let suffix_bytes = fields.get(next).map_or(0, |field| field.required_suffix_bytes);
                    if byte == b'}' && close && suffix_bytes == 0 { return true; }
                    // The suffix total drops strictly just after the first
                    // required key. All choices up to and including it are legal.
                    let end = next + fields[next..].partition_point(|field| field.required_suffix_bytes == suffix_bytes);
                    if next == end { return false; }
                    self.stack.push(Frame::Key { node, choices: (next..end).collect(), position: 0 });
                }
                Frame::Key { node, mut choices, position } => {
                    choices.retain(|&i| self.fields(node)[i].key.get(position) == Some(&byte));
                    if choices.is_empty() { return false; }
                    let position = position + 1;
                    if choices.len() == 1 && self.fields(node)[choices[0]].key.len() == position {
                        let i = choices[0]; let child = self.fields(node)[i].child;
                        self.stack.push(Frame::ObjectAfter { node, next: i + 1 });
                        self.stack.push(Frame::Value(child));
                    } else { self.stack.push(Frame::Key { node, choices, position }); }
                    return true;
                }
                Frame::ObjectAfter { node, next } => {
                    let fields = self.fields(node);
                    if byte == b'}' && fields.get(next).is_none_or(|field| field.required_suffix_bytes == 0) { return true; }
                    if byte != b',' || next == fields.len() { return false; }
                    self.stack.push(Frame::ObjectNext { node, next, close: false }); return true;
                }
                Frame::ArrayNext { node, count, close } => {
                    let (child, minimum, maximum) = self.array(node);
                    if byte == b']' && close && count >= minimum { return true; }
                    if count >= maximum { return false; }
                    self.stack.push(Frame::ArrayAfter { node, count: count + 1 });
                    self.stack.push(Frame::Value(child));
                }
                Frame::ArrayAfter { node, count } => {
                    let (_, minimum, maximum) = self.array(node);
                    if byte == b']' { return count >= minimum; }
                    if byte != b',' || count >= maximum { return false; }
                    self.stack.push(Frame::ArrayNext { node, count, close: false }); return true;
                }
                Frame::Literal { node, choices, position } => {
                    // Canonical spellings are sorted. Within a common prefix,
                    // the completed literal (if present) is first and the
                    // extensions matching a particular byte are contiguous.
                    let values = &self.literals(node)[choices.clone()];
                    let accepting = values[0].len() == position;
                    let first = values.partition_point(|value| value.get(position) < Some(&byte));
                    let end = values.partition_point(|value| value.get(position) <= Some(&byte));
                    if first == end { if accepting { continue; } return false; }
                    let position = position + 1;
                    if values[end - 1].len() > position {
                        let choices = choices.start + first..choices.start + end;
                        self.stack.push(Frame::Literal { node, choices, position });
                    }
                    return true;
                }
                Frame::String { node, mut bytes, mut chars, mode, mut source, mut floor } => {
                    if source.as_mut().is_some_and(|cursor| !source::advance(cursor, mode, byte)) { return false; }
                    let Kind::String { max_bytes, min_chars, max_chars, .. } = self.program.nodes[node].kind else { unreachable!("string frame") };
                    if let Some(prefix) = floor {
                        let index = &self.program.floors[&min_chars];
                        let Some(next) = index.advance(prefix, byte) else { return false; };
                        floor = (index.tail(next) != Some(0)).then_some(next);
                    }
                    let room = bytes < max_bytes && chars < max_chars;
                    let next_mode = match mode {
                        StringMode::Plain => match byte {
                            b'"' => return chars >= min_chars,
                            b'\\' if room => StringMode::Escape,
                            0x20..=0x7f if room => { bytes += 1; chars += 1; StringMode::Plain }
                            0xc2..=0xf4 if room => {
                                let (width, low, high) = match byte {
                                    0xc2..=0xdf => (2, 0x80, 0xbf),
                                    0xe0 => (3, 0xa0, 0xbf), 0xed => (3, 0x80, 0x9f),
                                    0xe1..=0xef => (3, 0x80, 0xbf),
                                    0xf0 => (4, 0x90, 0xbf), 0xf4 => (4, 0x80, 0x8f),
                                    _ => (4, 0x80, 0xbf),
                                };
                                let available = max_bytes - bytes;
                                if available < usize::from(width)
                                    || available - usize::from(width) < min_chars.saturating_sub(chars + 1) {
                                    return false;
                                }
                                StringMode::Utf8 { remaining: width - 1, width, low, high }
                            }
                            _ => return false,
                        },
                        StringMode::Escape => match byte {
                            b'"' | b'\\' | b'b' | b'f' | b'n' | b'r' | b't' => { bytes += 1; chars += 1; StringMode::Plain }
                            b'u' => StringMode::Unicode { position: 0, high: 0 },
                            _ => return false,
                        },
                        StringMode::Unicode { position, high } => match (position, byte) {
                            (0 | 1, b'0') => StringMode::Unicode { position: position + 1, high },
                            (2, b'0' | b'1') => StringMode::Unicode { position: 3, high: byte - b'0' },
                            (3, b'0'..=b'9' | b'a'..=b'f') => {
                                let low = if byte <= b'9' { byte - b'0' } else { byte - b'a' + 10 };
                                if [8, 9, 10, 12, 13].contains(&(high * 16 + low)) { return false; }
                                bytes += 1; chars += 1; StringMode::Plain
                            }
                            _ => return false,
                        },
                        StringMode::Utf8 { remaining, width, low, high } => {
                            if byte < low || byte > high { return false; }
                            if remaining == 1 { bytes += usize::from(width); chars += 1; StringMode::Plain }
                            else { StringMode::Utf8 { remaining: remaining - 1, width, low: 0x80, high: 0xbf } }
                        }
                    };
                    self.stack.push(Frame::String { node, bytes, chars, mode: next_mode, source, floor }); return true;
                }
                Frame::Number { node, mut bytes, len, tail } => {
                    if !matches!(byte, b'0'..=b'9' | b'-' | b'.' | b'e') {
                        if len > 0 && tail == 0 { continue; } return false;
                    }
                    if len == NUMBER_BYTES { return false; }
                    bytes[len] = byte;
                    let prefix = &bytes[..=len];
                    let tail = match self.program.nodes[node].kind {
                        Kind::Number { integer } => number_tail(prefix, integer),
                        Kind::BoundedInteger { minimum, maximum, step } => integer_range_tail(prefix, minimum, maximum, step.get()),
                        _ => unreachable!("number frame"),
                    };
                    let Some(tail) = tail else { return false; };
                    self.stack.push(Frame::Number { node, bytes, len: len + 1, tail }); return true;
                }
            }
        }
    }
}

impl ByteState for JsonState<'_> {
    fn consume(&mut self, byte: u8) -> bool {
        if self.failed || self.used == self.program.max_output_bytes { self.failed = true; return false; }
        if !self.advance(byte) { self.failed = true; return false; }
        self.used += 1;
        let needed = self.stack.iter().try_fold(self.used, |total, frame| total.checked_add(self.frame_minimum(frame)?));
        if needed.is_none_or(|n| n > self.program.max_output_bytes) { self.failed = true; return false; }
        true
    }
}

/// Exact shortest suffix of a nonempty prefix in an inclusive integer range.
/// For k appended digits the magnitudes form one interval
/// [prefix * 10^k, (prefix + 1) * 10^k - 1]. At most 20 lengths can intersect
/// the 64-bit output domain, independent of the width of the declared range.
fn integer_range_tail(bytes: &[u8], minimum: i128, maximum: i128, step: u128) -> Option<usize> {
    let (digits, low, high) = if let Some(digits) = bytes.strip_prefix(b"-") {
        if minimum >= 0 { return None; }
        (digits, (-maximum).max(1) as u128, (-minimum) as u128)
    } else {
        if maximum < 0 { return None; }
        (bytes, minimum.max(0) as u128, maximum as u128)
    };
    if digits.is_empty() {
        // The sole reachable empty magnitude follows a minus sign.
        let first = if step == 1 { low } else { low.div_ceil(step) * step };
        return (first <= high).then(|| first.ilog10() as usize + 1);
    }
    if digits[0] == b'0' {
        return (digits.len() == 1 && low == 0).then_some(0);
    }
    let mut first = 0_u128;
    for &byte in digits {
        if !byte.is_ascii_digit() { return None; }
        first = first * 10 + u128::from(byte - b'0');
        if first > high { return None; }
    }
    let mut last = first;
    let mut remaining = 0;
    loop {
        // The first grid point at or above the prefix interval must
        // also fit its upper end. Checking only interval overlap can
        // admit a prefix whose every numeric completion misses the grid.
        let start = first.max(low);
        let candidate = if step == 1 { start } else { start.div_ceil(step) * step };
        if candidate <= last.min(high) { return Some(remaining); }
        first *= 10;
        if first > high { return None; }
        last = last * 10 + 9;
        remaining += 1;
    }
}

// The finite canonical number language is: i64/u64 integers, or normalized
// scientific decimals with at most 38 significant digits and exponent -308..308.
// Representable integers never use scientific spelling. This exact prefix test
// considers exponent completions, so 1e1 is viable (1e100) but is not accepting.
fn number_tail(bytes: &[u8], integer: bool) -> Option<usize> {
    let negative = bytes.first() == Some(&b'-');
    let body = if negative { &bytes[1..] } else { bytes };
    if body.is_empty() { return Some(1); }
    if body[0] == b'0' { return (body.len() == 1 && !negative).then_some(0); }
    if !matches!(body[0], b'1'..=b'9') { return None; }
    let bound = if negative { 1_u128 << 63 } else { u128::from(u64::MAX) };
    if body.iter().all(u8::is_ascii_digit) {
        let magnitude = body.iter().try_fold(0_u128, |v, b| v.checked_mul(10)?.checked_add(u128::from(b - b'0')))?;
        return (magnitude <= bound).then_some(0);
    }
    if integer { return None; }
    let split = body.iter().position(|&b| b == b'e');
    let mantissa = split.map_or(body, |i| &body[..i]);
    let fraction = if mantissa.len() == 1 { &[][..] }
        else if mantissa.get(1) == Some(&b'.') { &mantissa[2..] }
        else { return None; };
    if !fraction.iter().all(u8::is_ascii_digit) || fraction.len() > 37 { return None; }
    let needs_digit = mantissa.len() > 1 && (fraction.is_empty() || fraction.last() == Some(&b'0'));
    if needs_digit && (split.is_some() || fraction.len() == 37) { return None; }
    let mut coefficient = u128::from(mantissa[0] - b'0');
    for &b in fraction { coefficient = coefficient * 10 + u128::from(b - b'0'); }
    if needs_digit { coefficient = coefficient * 10 + 1; }
    let fractional_digits = fraction.len() + usize::from(needs_digit);
    let mut maximum_integer_shift = None;
    if coefficient <= bound {
        let mut value = coefficient; let mut shift = 0;
        while value <= bound / 10 { value *= 10; shift += 1; }
        maximum_integer_shift = Some(shift);
    }
    let exponent_prefix = split.map_or(&[][..], |i| &body[i + 1..]);
    let plain_integers = maximum_integer_shift.map(|shift| {
        let first = fractional_digits as i32;
        (first, first + shift)
    });
    let tail = exponent_tail(exponent_prefix, plain_integers)?;
    Some(tail + usize::from(split.is_none()) + usize::from(needs_digit))
}

// Shortest completion of a normalized exponent in -308..=308. Exponents
// that would yield an i64/u64 integer require plain output instead. They
// form one contiguous interval of nonnegative exponents for each mantissa.
fn exponent_tail(prefix: &[u8], plain_integers: Option<(i32, i32)>) -> Option<usize> {
    use super::schema::{MAX_ADJUSTED_DECIMAL_EXPONENT, MIN_ADJUSTED_DECIMAL_EXPONENT};

    let all_plain = |low, high| plain_integers.is_some_and(|(first, last)| low >= first && high <= last);
    if prefix.is_empty() {
        // If all single digits are forbidden, "-1" always fits.
        return Some(if all_plain(0, 9) { 2 } else { 1 });
    }
    let negative = prefix[0] == b'-';
    let digits = if negative { &prefix[1..] } else { prefix };
    if digits.is_empty() { return Some(1); }
    if digits[0] == b'0' {
        return (!negative && digits.len() == 1 && !all_plain(0, 0)).then_some(0);
    }
    if digits.len() > 3 || !digits.iter().all(u8::is_ascii_digit) { return None; }
    let magnitude = digits.iter().fold(0_i32, |value, &byte| value * 10 + i32::from(byte - b'0'));
    if negative {
        return (-magnitude >= MIN_ADJUSTED_DECIMAL_EXPONENT).then_some(0);
    }

    // Appending a digit expands [lo, hi] to [10*lo, 10*hi + 9].
    // A completion exists at this width if any bounded endpoint lies
    // outside the excluded interval. A nonzero prefix has at most 3 widths.
    let (mut low, mut high) = (magnitude, magnitude);
    let mut extra = 0;
    while low <= MAX_ADJUSTED_DECIMAL_EXPONENT {
        if !all_plain(low, high.min(MAX_ADJUSTED_DECIMAL_EXPONENT)) { return Some(extra); }
        low *= 10;
        high = high * 10 + 9;
        extra += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(schema: &str) -> JsonProgram { JsonProgram::compile(schema, CompileLimits::default()).unwrap() }
    fn accepts(program: &JsonProgram, text: &str) -> bool {
        let mut state = program.initial_state(); state.consume_bytes(text.as_bytes()) && state.is_accepting()
    }

    #[test]
    fn every_key_prefix_matches_the_budgeted_object_language() {
        let schema = r#"{"type":"object","additionalProperties":false,"properties":{
            "a":{"type":"null"},"aa":{"type":"null"},"aaa":{"type":"null"},
            "b":{"type":"null"},"bb":{"type":"null"},"c":{"type":"null"}
        },"required":["aaa","bb"]}"#;
        let mut documents = Vec::new();
        for subset in 0..16 {
            let fields = [("a", subset & 1 != 0), ("aa", subset & 2 != 0), ("aaa", true),
                ("b", subset & 4 != 0), ("bb", true), ("c", subset & 8 != 0)];
            let entries: Vec<_> = fields.into_iter().filter(|(_, present)| *present)
                .map(|(name, _)| format!(r#""{name}":null"#)).collect();
            documents.push(format!("{{{}}}", entries.join(",")));
        }
        let minimum = documents.iter().map(String::len).min().unwrap();
        let maximum = documents.iter().map(String::len).max().unwrap();
        for cap in minimum..=maximum {
            let program = JsonProgram::compile(schema, CompileLimits {
                max_output_bytes: cap, ..CompileLimits::default()
            }).unwrap();
            for candidate in &documents {
                let mut state = program.initial_state();
                for (i, byte) in candidate.bytes().enumerate() {
                    let viable = documents.iter().any(|doc| doc.len() <= cap && doc.starts_with(&candidate[..=i]));
                    assert_eq!(state.consume(byte), viable, "cap={cap} prefix={}", &candidate[..=i]);
                    if !viable { break; }
                }
                assert_eq!(state.is_accepting(), candidate.len() <= cap);
            }
        }
    }

    #[test]
    fn string_sampling_authority_keeps_zero_floor_compatible_and_binds_positive_floors() {
        let plain = program(r#"{"type":"string","const":"xy"}"#).sampling_digest();
        assert_eq!(plain, program(r#"{"type":"string","const":"xy","minLength":0}"#).sampling_digest());
        // The canonical literal is identical; addressed sampling still binds its declaration.
        assert_ne!(plain, program(r#"{"type":"string","const":"xy","minLength":1}"#).sampling_digest());
    }

    #[test]
    fn nested_required_optional_objects_and_arrays_execute() {
        let p = program(r#"{"type":"object","properties":{"a":{"type":"boolean"},"b":{"type":"array","items":{"type":"integer"},"maxItems":2},"c":{"type":"null"}},"required":["b"],"additionalProperties":false}"#);
        for text in [r#"{"b":[]}"#, r#"{"a":true,"b":[-2,3],"c":null}"#] {
            assert!(accepts(&p, text), "{text}"); p.validate_json(text).unwrap();
        }
        for text in ["{}", r#"{"a":true}"#, r#"{"b":[1,2,3]}"#, r#"{"b":[],"a":true}"#, r#"{"b":[],}"#, r#"{"b":[1,]}"#, r#"{"b":[],"b":[]}"#] { assert!(!accepts(&p, text), "{text}"); }
    }

    #[test]
    fn optional_keys_with_common_prefix_keep_all_choices() {
        let p = program(r#"{"type":"object","properties":{"a":{"type":"null"},"aa":{"type":"null"},"ab":{"type":"null"}},"required":[],"additionalProperties":false}"#);
        for text in ["{}", r#"{"a":null}"#, r#"{"aa":null}"#, r#"{"ab":null}"#, r#"{"a":null,"aa":null,"ab":null}"#] { assert!(accepts(&p, text)); }
    }

    #[test]
    fn unicode_length_is_codepoints_with_a_separate_byte_cap() {
        let p = program(r#"{"type":"string","maxLength":1}"#);
        for text in [r#""é""#, r#""𐀀""#, r#""\n""#] { assert!(accepts(&p, text)); p.validate_json(text).unwrap(); }
        for text in [r#""éa""#, "\"e\u{301}\""] { assert!(!accepts(&p, text)); assert!(p.validate_json(text).is_err()); }
        let p = JsonProgram::compile(r#"{"type":"string"}"#, CompileLimits { max_string_bytes: 1, ..CompileLimits::default() }).unwrap();
        assert!(!accepts(&p, r#""é""#));
    }

    #[test]
    fn nullable_choice_uses_real_source_and_independent_evidence() {
        let schema = r#"{"type":"object","additionalProperties":false,"required":["city"],"properties":{
            "city":{"type":["string","null"],"enum":["Lima","NY",null],"x-fnlp-source":"verbatim"}}}"#;
        let compile = |source: &str| JsonProgram::compile_with_source(schema, source,
            CompileLimits::default(), SourceRuntimeLimits::default()).unwrap();
        let both = compile("NY NY");
        for value in [r#"{"city":"NY"}"#, r#"{"city":null}"#] {
            assert!(accepts(&both, value)); both.validate_json(value).unwrap();
        }
        assert_eq!(both.source_fields(r#"{"city":"NY"}"#).unwrap()[0].spans.len(), 2);
        assert!(both.source_fields(r#"{"city":null}"#).unwrap().is_empty());
        let absent = compile("elsewhere");
        assert_eq!(absent.sample_json().unwrap(), r#"{"city":null}"#);
        for invalid in [r#"{"city":"NY"}"#, "{}", r#"{"city":"null"}"#] {
            assert!(!accepts(&absent, invalid)); assert!(absent.validate_json(invalid).is_err());
        }
    }

    #[test]
    fn nullable_prefixes_reserve_the_chosen_branch_and_required_siblings() {
        let schema = r#"{"type":"object","additionalProperties":false,"required":["a","b"],"properties":{
            "a":{"type":["null","integer"],"maximum":9,"minimum":7},"b":{"type":"boolean","const":true}}}"#;
        let values = [r#"{"a":7,"b":true}"#,r#"{"a":8,"b":true}"#,r#"{"a":9,"b":true}"#,r#"{"a":null,"b":true}"#];
        for cap in 15..=20 {
            let limits = CompileLimits { max_output_bytes: cap, ..CompileLimits::default() };
            let fitting: Vec<_> = values.iter().copied().filter(|v| v.len() <= cap).collect();
            let compiled = compile_json_schema(schema, limits);
            let runtime = JsonProgram::compile(schema, limits);
            if fitting.is_empty() { assert!(compiled.is_err() && runtime.is_err()); continue; }
            let runtime = runtime.unwrap();
            assert!(fitting.contains(&compiled.unwrap().sample_json().unwrap().as_str()));
            assert!(fitting.contains(&runtime.sample_json().unwrap().as_str()));
            for value in values {
                for end in 0..=value.len() {
                    let prefix = &value[..end];
                    assert_eq!(runtime.initial_state().consume_bytes(prefix.as_bytes()),
                        fitting.iter().any(|candidate| candidate.starts_with(prefix)), "{cap} {prefix}");
                }
            }
        }
    }

    #[test]
    fn nullable_types_intersect_scalar_constraints_and_preserve_containers() {
        for (schema, legal, illegal) in [
            (r#"{"type":["integer","null"],"enum":[2,null]}"#, vec!["2","null"], vec!["1","3"]),
            (r#"{"type":["null","boolean"],"enum":[true]}"#, vec!["true"], vec!["null","false"]),
            (r#"{"type":["integer","null"],"minimum":5,"enum":[1,null]}"#, vec!["null"], vec!["1","5"]),
            (r#"{"type":["integer","null"],"const":null}"#, vec!["null"], vec!["1"]),
            (r#"{"type":["string","null"],"enum":["xx",null],"maxLength":1}"#, vec!["null"], vec![r#""x""#,r#""xx""#]),
            (r#"{"type":["string","null"],"maxLength":0}"#, vec![r#""""#,"null"], vec![r#""x""#]),
            (r#"{"type":["null","array"],"items":{"type":"integer"},"const":null}"#, vec!["null"], vec!["[]"]),
            (r#"{"type":["object","null"],"additionalProperties":false,"enum":[null]}"#, vec!["null"], vec!["{}"]),
            (r#"{"type":["null","array"],"items":{"type":"integer"},"minItems":2,"maxItems":2}"#,
                vec!["null","[1,2]"], vec!["[]","[1]"]),
            (r#"{"type":["object","null"],"properties":{"p":{"type":"null"}},"required":["p"],"additionalProperties":false}"#,
                vec!["null",r#"{"p":null}"#], vec!["{}",r#"{"p":2}"#]),
        ] {
            let runtime = program(schema);
            let declaration = compile_json_schema(schema, CompileLimits::default()).unwrap();
            for value in legal { assert!(accepts(&runtime, value)); runtime.validate_json(value).unwrap(); declaration.validate_json(value).unwrap(); }
            for value in illegal { assert!(!accepts(&runtime, value)); assert!(runtime.validate_json(value).is_err()); assert!(declaration.validate_json(value).is_err()); }
        }
        for bad in ["[]", r#"["null","null"]"#, r#"["string","integer"]"#, r#"["string","boolean","null"]"#] {
            assert!(JsonProgram::compile(&format!(r#"{{"type":{bad}}}"#), CompileLimits::default()).is_err());
        }
        let a = program(r#"{"type":["null","number"]}"#);
        assert_eq!(a.sampling_digest(), program(r#"{"type":["number","null"]}"#).sampling_digest());
        assert_ne!(a.sampling_digest(), program(r#"{"type":"number"}"#).sampling_digest());
    }

    #[test]
    fn bounded_integer_prefixes_match_enumerated_documents_at_every_budget() {
        for (minimum, maximum) in [(-108, -95), (-21, 13), (0, 0), (7, 12), (91, 110)] {
            let schema = format!(r#"{{"type":"array","minItems":1,"maxItems":1,"items":{{"type":"integer","minimum":{minimum},"maximum":{maximum}}}}}"#);
            let language: Vec<_> = (minimum..=maximum).map(|n| format!("[{n}]")).collect();
            for cap in 3..=7 {
                let limits = CompileLimits { max_output_bytes: cap, ..CompileLimits::default() };
                let fitting: Vec<_> = language.iter().filter(|value| value.len() <= cap).collect();
                let runtime = JsonProgram::compile(&schema, limits);
                let declaration = compile_json_schema(&schema, limits);
                if fitting.is_empty() {
                    assert!(runtime.is_err() && declaration.is_err());
                    continue;
                }
                let runtime = runtime.unwrap();
                let declaration = declaration.unwrap();
                for sample in [runtime.sample_json().unwrap(), declaration.sample_json().unwrap()] {
                    assert!(fitting.contains(&&sample));
                }
                for n in -112..=114 {
                    let text = format!("[{n}]");
                    let valid = fitting.contains(&&text);
                    assert_eq!(accepts(&runtime, &text), valid);
                    assert_eq!(runtime.validate_json(&text).is_ok(), valid);
                    assert_eq!(declaration.validate_json(&text).is_ok(), valid);
                    for end in 1..=text.len() {
                        let prefix = &text[..end];
                        assert_eq!(runtime.initial_state().consume_bytes(prefix.as_bytes()),
                            fitting.iter().any(|value| value.starts_with(prefix)), "{schema} {cap} {prefix}");
                    }
                }
            }
        }
    }

    #[test]
    fn integer_multiple_prefixes_match_the_complete_finite_language() {
        for (minimum, maximum, divisor, step) in [
            (-108, -9, "1.2", 6), (-24, 104, "0.375", 3), (91, 180, "17", 17),
            (-5, 15, "2.5", 5), (-8, 8, "2e-3", 1), (1, 5, "7", 7),
        ] {
            let schema = format!(r#"{{"type":"array","minItems":1,"maxItems":1,"items":{{"type":"integer","minimum":{minimum},"maximum":{maximum},"multipleOf":{divisor}}}}}"#);
            let all: Vec<_> = (minimum..=maximum).filter(|n| n % step == 0).map(|n| format!("[{n}]")).collect();
            for cap in 3..=6 {
                let limits = CompileLimits { max_output_bytes: cap, ..CompileLimits::default() };
                let fitting: Vec<_> = all.iter().filter(|value| value.len() <= cap).collect();
                let runtime = JsonProgram::compile(&schema, limits);
                let declaration = compile_json_schema(&schema, limits);
                if fitting.is_empty() {
                    assert!(runtime.is_err() && declaration.is_err()); continue;
                }
                let runtime = runtime.unwrap();
                let declaration = declaration.unwrap();
                for sample in [runtime.sample_json().unwrap(), declaration.sample_json().unwrap()] {
                    assert!(fitting.contains(&&sample));
                }
                for n in (minimum - 2)..=(maximum + 2) {
                    let candidate = format!("[{n}]");
                    let expected = fitting.contains(&&candidate);
                    assert_eq!(accepts(&runtime, &candidate), expected);
                    assert_eq!(runtime.validate_json(&candidate).is_ok(), expected);
                    assert_eq!(declaration.validate_json(&candidate).is_ok(), expected);
                    for end in 1..=candidate.len() {
                        let prefix = &candidate[..end];
                        assert_eq!(runtime.initial_state().consume_bytes(prefix.as_bytes()),
                            fitting.iter().any(|s| s.starts_with(prefix)), "{schema} {cap} {prefix}");
                    }
                }
            }
        }
    }

    #[test]
    fn integer_multiple_of_preserves_extreme_decimals_enum_intersections_and_null() {
        for (divisor, good, bad) in [
            ("9007199254740993", "9007199254740993", "9007199254740992"),
            ("18446744073709551615", "18446744073709551615", "18446744073709551614"),
            ("9223372036854775808", "-9223372036854775808", "-9223372036854775807"),
            ("1e308", "0", "18446744073709551615"), ("3e-308", "-6", "-7"),
            ("3.125", "-25", "-24"),
        ] {
            let schema = format!(r#"{{"type":"integer","multipleOf":{divisor}}}"#);
            let runtime = program(&schema);
            assert!(accepts(&runtime, good));
            assert!(runtime.validate_json(&format!("{good}.0")).is_ok());
            assert!(!accepts(&runtime, bad));
            assert!(runtime.validate_json(bad).is_err());
        }
        let e = program(r#"{"type":["null","integer"],"multipleOf":3,"enum":[null,1,3,6,7]}"#);
        for text in ["null","3","6"] { assert!(accepts(&e, text)); }
        for text in ["0","1","7","9"] { assert!(!accepts(&e, text)); }
        let only_null = program(r#"{"type":["null","integer"],"exclusiveMinimum":0,"maximum":3,"multipleOf":10}"#);
        assert_eq!(only_null.sample_json().unwrap(), "null");
        assert!(!accepts(&only_null, "0"));
        for divisor in ["false","0","-0.0","-1","null"] {
            let schema = format!(r#"{{"type":"integer","multipleOf":{divisor}}}"#);
            assert_eq!(JsonProgram::compile(&schema, CompileLimits::default()).unwrap_err().pointer(), "/multipleOf");
        }
        let bounded = |d| program(&format!(r#"{{"type":"integer","minimum":0,"maximum":30,"multipleOf":{d}}}"#));
        assert_eq!(bounded("2.50").sampling_digest(), bounded("5").sampling_digest());
        assert_ne!(bounded("3").sampling_digest(), bounded("5").sampling_digest());
    }

    #[test]
    fn strict_integer_bounds_agree_in_decoding_sampling_and_independent_validation() {
        for (bounds, legal, illegal) in [
            (r#""exclusiveMinimum":-2.00,"exclusiveMaximum":2e0"#, "-1", "-2"),
            (r#""exclusiveMinimum":-2.00,"exclusiveMaximum":2e0"#, "1", "2"),
            (r#""exclusiveMinimum":-2.1,"exclusiveMaximum":-1.9"#, "-2", "-1"),
            (r#""exclusiveMinimum":-1e-308,"exclusiveMaximum":1e-308"#, "0", "-1"),
            (r#""minimum":12,"exclusiveMinimum":9,"exclusiveMaximum":20,"maximum":12"#, "12", "11"),
            (r#""exclusiveMinimum":9007199254740992,"exclusiveMaximum":9007199254740994"#,
                "9007199254740993", "9007199254740992"),
            (r#""exclusiveMinimum":18446744073709551614,"exclusiveMaximum":1e308"#,
                "18446744073709551615", "18446744073709551614"),
            (r#""exclusiveMinimum":-1e308,"exclusiveMaximum":-9223372036854775807"#,
                "-9223372036854775808", "-9223372036854775807"),
            (r#""exclusiveMinimum":2,"exclusiveMaximum":4,"enum":[2,3,4]"#, "3", "4"),
        ] {
            let schema = format!(r#"{{"type":"integer",{bounds}}}"#);
            let runtime = program(&schema);
            let declaration = compile_json_schema(&schema, CompileLimits::default()).unwrap();
            for (instance, expected) in [(legal, true), (illegal, false)] {
                assert_eq!(accepts(&runtime, instance), expected, "{schema} {instance}");
                assert_eq!(runtime.validate_json(instance).is_ok(), expected);
                assert_eq!(declaration.validate_json(instance).is_ok(), expected);
            }
            for sample in [runtime.sample_json().unwrap(), declaration.sample_json().unwrap()] {
                assert!(accepts(&runtime, &sample));
                runtime.validate_json(&sample).unwrap();
            }
        }
        for bounds in [
            r#""exclusiveMinimum":1,"exclusiveMaximum":2"#,
            r#""exclusiveMinimum":18446744073709551615"#,
            r#""exclusiveMaximum":-9223372036854775808"#,
        ] {
            let schema = format!(r#"{{"type":"integer",{bounds}}}"#);
            assert!(JsonProgram::compile(&schema, CompileLimits::default()).is_err());
            let nullable = program(&format!(r#"{{"type":["integer","null"],{bounds}}}"#));
            assert_eq!(nullable.sample_json().unwrap(), "null");
            assert!(!accepts(&nullable, "0"));
        }
        for keyword in ["exclusiveMinimum", "exclusiveMaximum"] {
            let schema = format!(r#"{{"type":"integer","{keyword}":true}}"#);
            let error = JsonProgram::compile(&schema, CompileLimits::default()).unwrap_err();
            assert_eq!(error.pointer(), format!("/{keyword}"));
        }
    }

    #[test]
    fn integer_bounds_preserve_precision_through_schema_and_output_parsing() {
        for (minimum, maximum, accepted) in [
            ("9007199254740992.1", "9007199254740993.9", "9007199254740993"),
            ("-9223372036854775808.1", "-9223372036854775807.01", "-9223372036854775808"),
            ("18446744073709551614.000001", "1e308", "18446744073709551615"),
            ("-1e-308", "1e-308", "0"),
            ("-1.99999", "-0.00001", "-1"),
        ] {
            let schema = format!(r#"{{"type":"integer","minimum":{minimum},"maximum":{maximum}}}"#);
            let runtime = program(&schema);
            assert_eq!(runtime.sample_json().unwrap(), accepted);
            assert!(accepts(&runtime, accepted));
            assert!(runtime.validate_json(&format!("{accepted}.0")).is_ok());
            for bad in ["-0", "0.1", "01", "1e0", "+1"] {
                assert!(!accepts(&runtime, bad));
            }
        }
        for schema in [
            r#"{"type":"integer","minimum":0.1,"maximum":0.9}"#,
            r#"{"type":"integer","minimum":18446744073709551616}"#,
            r#"{"type":"integer","maximum":-9223372036854775809}"#,
            r#"{"type":"integer","minimum":2,"const":1}"#,
            r#"{"type":"integer","maximum":"10"}"#,
        ] { assert!(JsonProgram::compile(schema, CompileLimits::default()).is_err(), "{schema}"); }

        let schema = r#"{"type":"integer","minimum":2.1,"maximum":4,"enum":[1,2,3,4,5]}"#;
        let runtime = program(schema);
        for text in ["3", "4"] { assert!(accepts(&runtime, text)); }
        for text in ["1", "2", "5"] { assert!(!accepts(&runtime, text)); assert!(runtime.validate_json(text).is_err()); }
        let broad = program(r#"{"type":"integer","minimum":-1e308,"maximum":1e308}"#);
        assert_eq!(broad.sampling_digest(), program(r#"{"type":"integer"}"#).sampling_digest());
        let narrow = program(r#"{"type":"integer","minimum":3,"maximum":4}"#);
        assert_ne!(narrow.sampling_digest(), program(r#"{"type":"integer","minimum":3,"maximum":5}"#).sampling_digest());
    }

    #[test]
    fn minimum_array_counts_agree_at_every_budget_and_prefix() {
        let schema = r#"{"type":"array","minItems":2,"maxItems":3,"items":{"type":"boolean"}}"#;
        let values = ["[true,true]", "[true,false]", "[false,true]", "[false,false]",
            "[true,true,true]", "[true,true,false]", "[true,false,true]", "[false,true,true]",
            "[false,false,true]", "[false,true,false]", "[true,false,false]", "[false,false,false]"];
        for cap in 9..=22 {
            let limits = CompileLimits { max_output_bytes: cap, ..CompileLimits::default() };
            let compiled = compile_json_schema(schema, limits);
            let runtime = JsonProgram::compile(schema, limits);
            let fitting: Vec<_> = values.iter().copied().filter(|text| text.len() <= cap).collect();
            if fitting.is_empty() {
                assert!(runtime.is_err() && compiled.is_err()); continue;
            }
            let (runtime, compiled) = (runtime.unwrap(), compiled.unwrap());
            assert_eq!(compiled.estimate().minimum_output_bytes, 11);
            assert!(fitting.contains(&compiled.sample_json().unwrap().as_str()));
            assert_eq!(runtime.sample_json().unwrap(), "[true,true]");
            for value in values {
                for offset in 0..=value.len() {
                    let prefix = &value[..offset];
                    assert_eq!(runtime.initial_state().consume_bytes(prefix.as_bytes()),
                        fitting.iter().any(|candidate| candidate.starts_with(prefix)), "{cap} {prefix}");
                }
            }
            for invalid in ["[]","[true]","[true,]","[true,true,true,true]"] {
                assert!(!accepts(&runtime, invalid));
                assert!(compiled.validate_json(invalid).is_err());
                assert!(runtime.validate_json(invalid).is_err());
            }
        }
    }

    #[test]
    fn array_minimum_survives_source_binding_and_preserves_zero_minimum_identity() {
        let schema = r#"{"type":"array","minItems":2,"maxItems":2,"items":{"type":"string","enum":["NY","LA"],"x-fnlp-source":"verbatim"}}"#;
        let bound = |schema: &str, source: &str| JsonProgram::compile_with_source(schema, source,
            CompileLimits::default(), SourceRuntimeLimits::default());
        assert!(bound(schema, "Paris").is_err());
        let p = bound(schema, "in NY").unwrap();
        let sample = p.sample_json().unwrap();
        assert_eq!(sample, r#"["NY","NY"]"#);
        assert_eq!(p.source_fields(&sample).unwrap().len(), 2);
        let zero = schema.replace(r#""minItems":2,"#, r#""minItems":0,"#);
        let absent = schema.replace(r#""minItems":2,"#, "");
        assert_eq!(bound(&zero, "Paris").unwrap().sample_json().unwrap(), "[]");
        assert_eq!(bound(&zero, "in NY").unwrap().sampling_digest(), bound(&absent, "in NY").unwrap().sampling_digest());
        assert_ne!(bound(&zero, "in NY").unwrap().sampling_digest(), p.sampling_digest());
        assert!(compile_json_schema(schema, CompileLimits { max_array_items: 1, ..CompileLimits::default() }).is_err());
        let optional = format!(r#"{{"type":"object","properties":{{"cities":{schema}}},"additionalProperties":false}}"#);
        assert_eq!(bound(&optional, "Paris").unwrap().sample_json().unwrap(), "{}");
    }

    #[test]
    fn invalid_utf8_surrogates_and_noncanonical_escapes_are_excluded() {
        let p = program(r#"{"type":"string"}"#);
        for bytes in [vec![b'"', 0xc0], vec![b'"', 0xed, 0xa0], vec![b'"', 0xf4, 0x90], b"\"\\uD800\"".to_vec(), b"\"\\/\"".to_vec(), b"\"\\u000a\"".to_vec()] {
            assert!(!p.initial_state().consume_bytes(&bytes));
        }
        assert!(accepts(&p, r#""\u0000\u001f\t\\\"""#));
    }

    #[test]
    fn incomplete_utf8_is_viable_but_never_accepting() {
        let p = program(r#"{"type":"string","maxLength":1}"#);
        let mut s = p.initial_state();
        for &b in &[b'"', 0xf0, 0x90, 0x80] { assert!(s.consume(b)); assert!(!s.is_accepting()); }
        assert!(s.consume_bytes(&[0x80, b'"'])); assert!(s.is_accepting());
    }

    #[test]
    fn exponent_completion_matches_all_617_canonical_spellings() {
        use std::collections::{BTreeMap, BTreeSet};

        let spellings: Vec<_> = (-308_i32..=308).map(|e| (e, e.to_string())).collect();
        let mut prefixes = BTreeSet::new();
        for (_, text) in &spellings {
            for n in 0..=text.len() { prefixes.insert(&text[..n]); }
        }
        prefixes.extend(["-0", "00", "01", "+1", "--", "1-", "309", "-309", "3080", "e", "0x"]);
        for plain in [None, Some((0, 0)), Some((0, 19)), Some((1, 18)),
            Some((9, 10)), Some((18, 32)), Some((37, 37))] {
            let mut oracle = BTreeMap::new();
            for (e, text) in &spellings {
                if plain.is_some_and(|(lo, hi)| (lo..=hi).contains(e)) { continue; }
                for n in 0..=text.len() {
                    let remaining = text.len() - n;
                    let best = oracle.entry(&text[..n]).or_insert(remaining);
                    *best = (*best).min(remaining);
                }
            }
            for &prefix in &prefixes {
                assert_eq!(exponent_tail(prefix.as_bytes(), plain), oracle.get(prefix).copied(),
                    "prefix={prefix:?} plain={plain:?}");
            }
        }
    }

    #[test]
    fn numbers_match_exact_canonical_domain_and_bounds() {
        let p = program(r#"{"type":"number"}"#);
        for text in ["0", "-1", "18446744073709551615", "-9223372036854775808", "1.5e0", "1e-308", "1e308", "1e100"] { assert!(accepts(&p, text), "{text}"); p.validate_json(text).unwrap(); }
        for text in ["-0", "01", "1.0", "1e0", "1e309", "1e-309", "18446744073709551616", "-9223372036854775809", "1.0e3", "1e+20", "1e01"] { assert!(!accepts(&p, text), "{text}"); }
        let mut s = p.initial_state(); assert!(s.consume_bytes(b"1e1")); assert!(!s.is_accepting());
        assert!(s.consume_bytes(b"00")); assert!(s.is_accepting());
    }

    #[test]
    fn literal_ranges_preserve_shared_prefixes_and_delimiter_replay() {
        let schema = r#"{"type":"array","items":{"type":"integer","enum":[1,10,100,101,109,11,110,19,2,20]},"maxItems":2}"#;
        let p = program(schema);
        let numbers = [1, 10, 100, 101, 109, 11, 110, 19, 2, 20];
        for left in numbers {
            for right in numbers {
                let value = format!("[{left},{right}]");
                assert!(accepts(&p, &value));
                p.validate_json(&value).unwrap();
            }
        }
        for invalid in ["[0]", "[102]", "[111]", "[190]", "[21]", "[,1]"] {
            assert!(!accepts(&p, invalid));
        }
        let mut shared = p.initial_state();
        assert!(shared.consume_bytes(b"[10"));
        assert!(shared.clone().consume_bytes(b"1,"));
        assert!(!shared.clone().consume_bytes(b"2,"));
        assert!(shared.consume_bytes(b"]"));
        assert!(shared.is_accepting());
    }

    #[test]
    fn numeric_enum_prefixes_do_not_force_early_completion() {
        let p = program(r#"{"type":"array","items":{"type":"integer","enum":[1,10]},"maxItems":1}"#);
        assert!(accepts(&p, "[1]")); assert!(accepts(&p, "[10]")); assert!(!accepts(&p, "[11]"));
    }

    #[test]
    fn output_budget_reserves_every_required_suffix() {
        let schema = r#"{"type":"object","properties":{"x":{"type":"string"},"y":{"type":"null"}},"required":["x","y"],"additionalProperties":false}"#;
        let text = r#"{"x":"","y":null}"#;
        let p = JsonProgram::compile(schema, CompileLimits { max_output_bytes: text.len(), ..CompileLimits::default() }).unwrap();
        assert!(accepts(&p, text));
        assert!(!p.initial_state().consume_bytes(br#"{"x":"a"#));
    }

    #[test]
    fn clones_are_independent_and_failed_states_stay_failed() {
        let p = program(r#"{"type":"boolean"}"#); let s = p.initial_state();
        let mut left = s.clone(); let mut right = s.clone();
        assert!(left.consume_bytes(b"true")); assert!(right.consume_bytes(b"false"));
        assert!(!left.consume(b'x')); assert!(!left.consume(b' ')); assert!(right.is_accepting());
        assert_eq!(s.consumed_bytes(), 0);
    }

    #[test]
    fn unknown_keywords_duplicate_keys_and_unbound_source_refuse() {
        for schema in [r#"{"type":"string","type":"string"}"#, r#"{"type":"string","pattern":".*"}"#, r#"{"type":"string","x-fnlp-source":"verbatim"}"#, r#"{"type":"string","maxLength":-1}"#] {
            assert!(JsonProgram::compile(schema, CompileLimits::default()).is_err());
        }
    }

    #[test]
    fn zero_length_string_and_zero_item_array_have_real_transitions() {
        let p = program(r#"{"type":"string","maxLength":0}"#); assert!(accepts(&p, "\"\"")); assert!(!accepts(&p, "\"a\""));
        let p = program(r#"{"type":"array","items":{"type":"boolean"},"maxItems":0}"#); assert!(accepts(&p, "[]")); assert!(!accepts(&p, "[true]"));
    }

    #[test]
    fn every_prefix_of_valid_nested_output_remains_live() {
        let p = program(r#"{"type":"array","items":{"type":"string","maxLength":8},"maxItems":4}"#);
        let text = "[\"é\",\"\\n\",\"𐀀\"]";
        let mut s = p.initial_state();
        for &b in text.as_bytes() { assert!(s.consume(b)); }
        assert!(s.is_accepting()); assert_eq!(s.consumed_bytes(), text.len()); p.validate_json(text).unwrap();
    }

    #[test]
    fn declaration_validation_shares_native_scalar_length_and_enum_semantics() {
        for schema in [r#"{"type":"string","maxLength":2}"#,
            r#"{"type":"string","maxLength":2,"enum":["é","上海"]}"#] {
            let declaration = JsonValidationSchema::compile(schema, CompileLimits::default()).unwrap();
            let native = JsonProgram::compile(schema, CompileLimits::default()).unwrap();
            for text in [r#""é""#, r#""上海""#, r#""é上海""#, "null"] {
                let value = crate::validation::parse_json(text).unwrap();
                assert_eq!(declaration.validate_value(&value).is_ok(), native.validate_json(text).is_ok());
            }
        }
        let invalid = r#"{"type":"string","maxLength":1,"enum":["上海"]}"#;
        assert!(JsonValidationSchema::compile(invalid, CompileLimits::default()).is_err());
        assert!(JsonProgram::compile(invalid, CompileLimits::default()).is_err());
    }

    #[test]
    fn declaration_validation_never_grants_unbound_source_execution() {
        let schema = r#"{"type":"string","maxLength":1,"enum":["é"],"x-fnlp-source":"verbatim"}"#;
        let declaration = JsonValidationSchema::compile(schema, CompileLimits::default()).unwrap();
        assert!(declaration.requires_verbatim_source());
        declaration.validate_value(&crate::validation::parse_json(r#""é""#).unwrap()).unwrap();
        assert!(JsonProgram::compile(schema, CompileLimits::default()).is_err());
        let actual = JsonProgram::compile_with_source(schema, "é", CompileLimits::default(), SourceRuntimeLimits::default()).unwrap();
        actual.validate_json(r#""é""#).unwrap();
        assert!(JsonProgram::compile_with_source(schema, "absent", CompileLimits::default(), SourceRuntimeLimits::default()).is_err());
    }

    #[test]
    fn declaration_validation_keeps_native_depth_and_minimum_output_caps() {
        let too_small = CompileLimits { max_output_bytes: 1, ..CompileLimits::default() };
        let schema = r#"{"type":"string"}"#;
        assert!(JsonValidationSchema::compile(schema, too_small).is_err());
        assert!(JsonProgram::compile(schema, too_small).is_err());
        let mut nested = "{\"type\":\"null\"}".to_owned();
        for _ in 0..65 { nested = format!("{{\"type\":\"array\",\"items\":{nested},\"maxItems\":1}}"); }
        assert!(JsonValidationSchema::compile(&nested, CompileLimits::default()).is_err());
        assert!(JsonProgram::compile(&nested, CompileLimits::default()).is_err());
    }

    #[test]
    fn length_rule_storage_never_repeats_long_ancestor_property_names() {
        fn stored_key_bytes(schema: &SchemaNode) -> usize {
            match schema {
                SchemaNode::Object { properties, .. } => properties.iter().map(|(key, child)| key.len() + stored_key_bytes(child)).sum(),
                SchemaNode::Array { items, .. } | SchemaNode::ArrayWithMinimum { items, .. } => stored_key_bytes(items),
                _ => 0,
            }
        }
        let long = "private/~".repeat(256);
        let mut properties = serde_json::Map::new(); let mut values = serde_json::Map::new();
        for index in 0..64 {
            let key = format!("k{index:02}");
            properties.insert(key.clone(), serde_json::json!({"type":"string","maxLength":1}));
            values.insert(key, serde_json::json!("é"));
        }
        let mut outer = serde_json::Map::new();
        outer.insert(long.clone(), serde_json::json!({"type":"object","properties":properties,"additionalProperties":false}));
        let schema = serde_json::to_string(&serde_json::json!({"type":"object","properties":outer,"additionalProperties":false})).unwrap();
        let native = JsonProgram::compile(&schema, CompileLimits::default()).unwrap();
        let declaration = JsonValidationSchema::compile(&schema, CompileLimits::default()).unwrap();
        assert_eq!(stored_key_bytes(native.schema.root()), long.len() + 64 * 3);
        assert_eq!(stored_key_bytes(&declaration.root), long.len() + 64 * 3);
        assert!(stored_key_bytes(native.schema.root()) < schema.len());
        let mut document = serde_json::Map::new(); document.insert(long, serde_json::Value::Object(values));
        let text = serde_json::to_string(&document).unwrap();
        let value = crate::validation::parse_json(&text).unwrap();
        native.validate_json(&text).unwrap(); declaration.validate_value(&value).unwrap();
    }
}
