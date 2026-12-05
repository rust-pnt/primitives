//! Where a block's states sit in the joint vector.

/// `add_states` gives them.
///
/// A range is positional: a removal compacts the states, so a range taken
/// before a removal below it then points at the wrong states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateRange {
    first: usize,
    count: usize,
}

impl StateRange {
    /// Ranges come from `add_states`.
    pub fn new(first: usize, count: usize) -> Self {
        Self { first, count }
    }

    /// The first state index.
    pub fn first(&self) -> usize {
        self.first
    }

    /// The number of states.
    pub fn count(&self) -> usize {
        self.count
    }

    /// One state after the last state. The range is half-open.
    pub fn end(&self) -> usize {
        self.first + self.count
    }

    /// True with no states.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}
