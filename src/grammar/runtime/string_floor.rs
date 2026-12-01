//! Source-bound prefixes for positive Unicode string length floors. Once a
//! decoded value reaches its floor, the ordinary suffix cursor handles arbitrary
//! further source bytes. No complete substrings longer than the floor are stored.

use super::*;
use std::collections::BTreeMap;

pub(super) type Floors = BTreeMap<usize, GroundedFloor>;

#[derive(Clone, Default)]
pub(super) struct GroundedFloor {
    nodes: Vec<Prefix>,
}

impl std::fmt::Debug for GroundedFloor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroundedFloor")
            .field("states", &self.nodes.len())
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug)]
struct Prefix {
    edges: Vec<(u8, usize)>,
    tail: usize,
}

impl GroundedFloor {
    pub(super) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub(super) fn tail(&self, node: usize) -> Option<usize> {
        self.nodes
            .get(node)
            .map(|p| p.tail)
            .filter(|n| *n != usize::MAX)
    }

    pub(super) fn advance(&self, node: usize, byte: u8) -> Option<usize> {
        let edges = &self.nodes[node].edges;
        edges
            .binary_search_by_key(&byte, |edge| edge.0)
            .ok()
            .map(|i| edges[i].1)
    }

    pub(super) fn sample(&self, output: &mut Vec<u8>) {
        let mut node = 0;
        while self.nodes[node].tail != 0 {
            let tail = self.nodes[node].tail - 1;
            let &(byte, next) = self.nodes[node]
                .edges
                .iter()
                .find(|(_, child)| self.nodes[*child].tail == tail)
                .expect("compiled shortest path");
            output.push(byte);
            node = next;
        }
    }
}

struct Budget {
    states: usize,
    transitions: usize,
    work: u64,
    until_checkpoint: u64,
}

impl Budget {
    fn charge<E>(
        &mut self,
        units: u64,
        checkpoint: &mut impl FnMut() -> Option<E>,
    ) -> Result<(), SourceCompileError<E>> {
        self.work = self.work.checked_sub(units).ok_or_else(|| {
            SourceCompileError::Schema(resource("source string floor exceeds build work limit"))
        })?;
        if self.until_checkpoint <= units {
            if let Some(cause) = checkpoint() {
                return Err(SourceCompileError::Cancelled(cause));
            }
            self.until_checkpoint = 4096;
        } else {
            self.until_checkpoint -= units;
        }
        Ok(())
    }
}

impl GroundedFloor {
    fn add_node(&mut self, budget: &mut Budget) -> Result<usize, SchemaError> {
        budget.states = budget
            .states
            .checked_sub(1)
            .ok_or_else(|| resource("source string floor exceeds state limit"))?;
        let index = self.nodes.len();
        self.nodes
            .try_reserve(1)
            .map_err(|_| resource("source string floor allocation refused"))?;
        self.nodes.push(Prefix {
            tail: usize::MAX,
            edges: Vec::new(),
        });
        Ok(index)
    }

    fn insert<E>(
        &mut self,
        node: usize,
        byte: u8,
        budget: &mut Budget,
        checkpoint: &mut impl FnMut() -> Option<E>,
    ) -> Result<usize, SourceCompileError<E>> {
        // The byte alphabet bounds binary search to nine comparisons.
        budget.charge(10, checkpoint)?;
        match self.nodes[node]
            .edges
            .binary_search_by_key(&byte, |edge| edge.0)
        {
            Ok(i) => Ok(self.nodes[node].edges[i].1),
            Err(i) => {
                // Include growth and shifting in the sorted child vector.
                budget.charge(1 + 2 * self.nodes[node].edges.len() as u64, checkpoint)?;
                budget.transitions = budget.transitions.checked_sub(1).ok_or_else(|| {
                    SourceCompileError::Schema(resource(
                        "source string floor exceeds transition limit",
                    ))
                })?;
                let child = self.add_node(budget).map_err(SourceCompileError::Schema)?;
                let edges = &mut self.nodes[node].edges;
                edges.try_reserve(1).map_err(|_| {
                    SourceCompileError::Schema(resource("source string floor allocation refused"))
                })?;
                edges.insert(i, (byte, child));
                Ok(child)
            }
        }
    }

    fn build<E>(
        language: &SourceLanguage,
        count: usize,
        max_bytes: usize,
        budget: &mut Budget,
        checkpoint: &mut impl FnMut() -> Option<E>,
    ) -> Result<Self, SourceCompileError<E>> {
        let mut floor = Self::default();
        for window in language.scalar_windows(count) {
            budget.charge(1, checkpoint)?;
            if window.len() > max_bytes {
                continue;
            }
            if floor.nodes.is_empty() {
                floor.add_node(budget).map_err(SourceCompileError::Schema)?;
            }
            let mut node = 0;
            for ch in window.chars() {
                let mut buf = [0; 6];
                for &byte in super::super::schema::escaped_scalar(ch, &mut buf).as_bytes() {
                    node = floor.insert(node, byte, budget, checkpoint)?;
                }
            }
            floor.nodes[node].tail = 0;
        }
        // Children always have larger indices. Store one exact distance per
        // prefix for constant-time mask and output-budget decisions.
        for i in (0..floor.nodes.len()).rev() {
            budget.charge(1 + floor.nodes[i].edges.len() as u64, checkpoint)?;
            if floor.nodes[i].tail == 0 {
                continue;
            }
            let tail = floor.nodes[i]
                .edges
                .iter()
                .map(|(_, j)| floor.nodes[*j].tail)
                .min();
            if let Some(child_tail) = tail {
                floor.nodes[i].tail = child_tail.saturating_add(1);
            }
        }
        Ok(floor)
    }
}

pub(super) fn prepare<E>(
    schema: &CompiledSchema,
    limits: CompileLimits,
    language: &SourceLanguage,
    checkpoint: &mut impl FnMut() -> Option<E>,
) -> Result<Floors, SourceCompileError<E>> {
    let estimate = schema.estimate();
    let mut budget = Budget {
        states: limits.max_states - estimate.state_count,
        transitions: limits.max_transitions - estimate.transition_count,
        work: language.limits().max_build_steps - language.estimate().build_step_bound,
        until_checkpoint: 0,
    };
    fn visit<E>(
        node: &SchemaNode,
        floors: &mut Floors,
        language: &SourceLanguage,
        budget: &mut Budget,
        checkpoint: &mut impl FnMut() -> Option<E>,
    ) -> Result<(), SourceCompileError<E>> {
        match node {
            SchemaNode::Nullable(child)
            | SchemaNode::Array { items: child, .. }
            | SchemaNode::ArrayWithMinimum { items: child, .. } => {
                visit(child, floors, language, budget, checkpoint)?
            }
            SchemaNode::Object { properties, .. } => {
                for child in properties.values() {
                    visit(child, floors, language, budget, checkpoint)?;
                }
            }
            SchemaNode::String {
                min_chars,
                max_bytes,
                source: SourceAnnotation::Verbatim,
                allowed: None,
                ..
            } if *min_chars != 0 => {
                if let std::collections::btree_map::Entry::Vacant(slot) = floors.entry(*min_chars) {
                    slot.insert(GroundedFloor::build(
                        language, *min_chars, *max_bytes, budget, checkpoint,
                    )?);
                }
            }
            _ => {}
        }
        Ok(())
    }
    let mut floors = Floors::new();
    visit(
        schema.root(),
        &mut floors,
        language,
        &mut budget,
        checkpoint,
    )?;
    Ok(floors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::source_index::SourceLanguageLimits;

    const SCHEMA: &str = r#"{"type":"string","minLength":2,"x-fnlp-source":"verbatim"}"#;

    #[test]
    fn prefix_states_edges_and_source_build_work_have_separate_hard_ceilings() {
        let source = "aéa";
        let limits = CompileLimits::default();
        let schema = compile_json_schema(SCHEMA, limits).unwrap();
        let estimate = schema.estimate();
        let index = SourceLanguage::build(source, SourceLanguageLimits::default()).unwrap();
        // The two windows "aé" and "éa" have disjoint first bytes: root + six edges.
        let exact = CompileLimits {
            max_states: estimate.state_count + 7,
            max_transitions: estimate.transition_count + 6,
            ..limits
        };
        assert!(prepare(&schema, exact, &index, &mut || None::<()>).is_ok());
        for short in [
            CompileLimits {
                max_states: exact.max_states - 1,
                ..exact
            },
            CompileLimits {
                max_transitions: exact.max_transitions - 1,
                ..exact
            },
        ] {
            assert!(matches!(
                prepare(&schema, short, &index, &mut || None::<()>),
                Err(SourceCompileError::Schema(SchemaError::Resource { .. }))
            ));
        }
        let bounded = SourceLanguage::build(
            source,
            SourceLanguageLimits {
                max_build_steps: index.estimate().build_step_bound,
                ..index.limits()
            },
        )
        .unwrap();
        assert!(matches!(
            prepare(&schema, limits, &bounded, &mut || None::<()>),
            Err(SourceCompileError::Schema(SchemaError::Resource { .. }))
        ));
        assert!(matches!(
            prepare(&schema, limits, &index, &mut || Some("stop")),
            Err(SourceCompileError::Cancelled("stop"))
        ));
    }
}
