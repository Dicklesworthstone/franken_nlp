//! Lower acyclic local references into the ordinary extraction schema. Only
//! schema positions resolve references. Instance property names and scalar
//! literals keep their exact meaning, including names such as "$ref".
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Position { Schema, SchemaList, PropertyMap, Data }

struct Definitions<'a> {
    entries: &'a BTreeMap<String, JsonValue>,
    active: Vec<&'a str>,
    visited: BTreeSet<&'a str>,
    bytes_left: usize,
    ref_bytes_left: usize,
}

fn invalid(pointer: &str, reason: &str) -> SchemaError {
    SchemaError::InvalidSchema { pointer: pointer.to_owned(), reason: reason.to_owned() }
}

fn resource(pointer: &str, reason: &str) -> SchemaError {
    SchemaError::Resource { pointer: pointer.to_owned(), reason: reason.to_owned() }
}

fn name_ok(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

pub(super) fn compile(mut raw: JsonValue, limits: CompileLimits) -> Result<SchemaNode, SchemaError> {
    let JsonValue::Object(root) = &mut raw else { return compile_node(&raw, "$", limits) };
    let Some(definitions) = root.remove("$defs") else { return compile_node(&raw, "$", limits) };
    let entries = definitions.as_object().ok_or_else(|| invalid("/$defs", "expected a map of named schemas"))?;
    for (name, value) in entries {
        if !name_ok(name) || value.as_object().is_none() {
            return Err(invalid(&pointer_key("/$defs", name), "expected a local definition name and schema object"));
        }
    }
    let mut defs = Definitions {
        entries, active: Vec::new(), visited: BTreeSet::new(),
        bytes_left: limits.max_schema_bytes, ref_bytes_left: limits.max_schema_bytes,
    };
    let lowered = defs.lower(&raw, Position::Schema, "$", 0)?;
    let root = compile_node(&lowered, "$", limits)?;
    drop(lowered);

    // A reusable definitions document may contain unused entries. Check
    // those too, including cycles and unsupported constructs, without adding
    // their nodes to the executable grammar or its masks.
    for (name, value) in entries {
        if !defs.visited.contains(name.as_str()) {
            let pointer = pointer_key("/$defs", name);
            let lowered = defs.lower(value, Position::Schema, &pointer, 0)?;
            compile_node(&lowered, &pointer, limits)?;
        }
    }
    Ok(root)
}

impl<'a> Definitions<'a> {
    fn charge(&mut self, n: usize, pointer: &str) -> Result<(), SchemaError> {
        self.bytes_left = self.bytes_left.checked_sub(n)
            .ok_or_else(|| resource(pointer, "local reference expansion exceeds schema byte cap"))?;
        Ok(())
    }

    fn charge_string(&mut self, s: &str, pointer: &str) -> Result<(), SchemaError> {
        // Charge the unescaped length before scanning any repeated literal.
        self.charge(s.len().saturating_add(2), pointer)?;
        for b in s.bytes() {
            let extra = match b {
            b'"' | b'\\' | 8 | 9 | 10 | 12 | 13 => 1usize,
            0..=31 => 5,
                _ => continue,
            };
            self.charge(extra, pointer)?;
        }
        Ok(())
    }

    fn lower(&mut self, value: &JsonValue, position: Position, pointer: &str, depth: usize)
        -> Result<JsonValue, SchemaError> {
        if depth + self.active.len() > 128 {
            return Err(resource(pointer, "local reference nesting exceeds 128"));
        }
        match value {
            JsonValue::Object(map) => {
                if position == Position::Schema && let Some(reference) = map.get("$ref") {
                    let at = pointer_key(pointer, "$ref");
                    validate_annotations(map, pointer)?;
                    if map.keys().any(|key| key != "$ref" && !is_annotation(key)) {
                        return Err(invalid(&at, "a local reference accepts only annotation siblings"));
                    }
                    let path = reference.as_string().ok_or_else(|| invalid(&at, "expected a local reference string"))?;
                    self.ref_bytes_left = self.ref_bytes_left.checked_sub(path.len().saturating_add(1))
                        .ok_or_else(|| resource(&at, "local reference traversal exceeds schema byte cap"))?;
                    let name = path.strip_prefix("#/$defs/").filter(|s| name_ok(s))
                        .ok_or_else(|| invalid(&at, "expected #/$defs/NAME"))?;
                    let (key, target) = self.entries.get_key_value(name)
                        .ok_or_else(|| invalid(&at, "unknown local schema definition"))?;
                    if self.active.contains(&key.as_str()) { return Err(invalid(&at, "cyclic local schema reference")); }
                    self.active.push(key);
                    self.visited.insert(key);
                    let result = self.lower(target, Position::Schema, &pointer_key("/$defs", key), depth);
                    self.active.pop();
                    return result;
                }
                self.charge(2 + map.len().saturating_sub(1), pointer)?;
                let mut out = BTreeMap::new();
                for (key, child) in map {
                    self.charge_string(key, pointer)?;
                    self.charge(1, pointer)?;
                    let child_position = match (position, key.as_str()) {
                        (Position::Schema, "properties") => Position::PropertyMap,
                        (Position::Schema, "anyOf" | "oneOf") => Position::SchemaList,
                        (Position::Schema, "items") | (Position::PropertyMap, _) => Position::Schema,
                        _ => Position::Data,
                    };
                    let child = self.lower(child, child_position, &pointer_key(pointer, key), depth + 1)?;
                    out.insert(key.clone(), child);
                }
                Ok(JsonValue::Object(out))
            }
            JsonValue::Array(items) => {
                self.charge(2 + items.len().saturating_sub(1), pointer)?;
                let mut out = Vec::new();
                let child_position = if position == Position::SchemaList { Position::Schema } else { Position::Data };
                for (i, item) in items.iter().enumerate() {
                    out.push(self.lower(item, child_position, &pointer_index(pointer, i), depth + 1)?);
                }
                Ok(JsonValue::Array(out))
            }
            JsonValue::String(s) => { self.charge_string(s, pointer)?; Ok(value.clone()) }
            JsonValue::Number(n) => { self.charge(n.canonical_spelling().len(), pointer)?; Ok(value.clone()) }
            JsonValue::Boolean(b) => { self.charge(if *b { 4 } else { 5 }, pointer)?; Ok(value.clone()) }
            JsonValue::Null => { self.charge(4, pointer)?; Ok(JsonValue::Null) }
        }
    }
}
