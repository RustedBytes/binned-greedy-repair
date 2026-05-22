use std::error::Error;
use std::fmt;

/// One object in a 0/1 knapsack instance.
///
/// Profits and weights must be finite and non-negative. Zero-weight items are
/// allowed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Item {
    /// Value gained when the item is selected.
    pub profit: f64,
    /// Capacity consumed when the item is selected.
    pub weight: f64,
}

impl Item {
    /// Creates a new item.
    #[must_use]
    pub const fn new(profit: f64, weight: f64) -> Self {
        Self { profit, weight }
    }
}

/// Solver output.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Solution {
    /// Total profit of the selected items.
    pub profit: f64,
    /// Total weight of the selected items.
    pub weight: f64,
    /// Greedy-plus fractional upper-bound certificate.
    pub p_max: f64,
    /// A-posteriori fractional error bound, `(p_max - profit) / p_max`.
    pub relative_error: f64,
    /// Indexes of selected items in the caller's input slice.
    pub selected: Vec<usize>,
}

/// Invalid input supplied to a solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InputError {
    /// Capacity must be finite and non-negative.
    InvalidCapacity { capacity: f64 },
    /// Each item must have finite, non-negative profit and weight.
    InvalidItem {
        index: usize,
        profit: f64,
        weight: f64,
    },
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCapacity { capacity } => {
                write!(f, "capacity must be finite and non-negative, got {capacity}")
            }
            Self::InvalidItem {
                index,
                profit,
                weight,
            } => write!(
                f,
                "item {index} must have finite non-negative profit and weight, got profit={profit}, weight={weight}"
            ),
        }
    }
}

impl Error for InputError {}
