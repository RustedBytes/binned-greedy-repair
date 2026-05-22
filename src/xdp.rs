use crate::common::{
    bin_index, ceil_log2, finish_solution, greedy_plus_upper_bound, prepare_items,
};
use crate::{InputError, Solution};

/// Configuration for [`solve_xdp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XdpOptions {
    /// Bin multiplier used as `bin_factor * ceil(log2(n))`.
    pub bin_factor: usize,
}

impl Default for XdpOptions {
    fn default() -> Self {
        Self { bin_factor: 12 }
    }
}

impl XdpOptions {
    fn normalized(self) -> Self {
        let defaults = Self::default();
        Self {
            bin_factor: if self.bin_factor == 0 {
                defaults.bin_factor
            } else {
                self.bin_factor
            },
        }
    }
}

/// Runs an XDP-style approximate 0/1 knapsack solver.
///
/// XDP keeps one representative subset per weight bin while scanning the items
/// in density order. It is usually slower than [`crate::solve_bgr`] but useful
/// as a stronger comparison heuristic.
pub fn solve_xdp(
    input: &[crate::Item],
    capacity: f64,
    options: XdpOptions,
) -> Result<Solution, InputError> {
    let items = prepare_items(input, capacity)?;
    let n = items.len();
    if n == 0 {
        return Ok(Solution::default());
    }

    let options = options.normalized();
    let bins = (options.bin_factor * ceil_log2(n)).max(1);

    let mut states = vec![None; bins + 1];
    states[0] = Some(State {
        profit: 0.0,
        weight: 0.0,
        node: None,
    });

    let mut nodes = Vec::new();
    let mut best_bin = 0;
    let mut best_profit = 0.0;

    for (item_index, indexed) in items.iter().enumerate() {
        let item = indexed.item;

        for bin in (0..=bins).rev() {
            let Some(previous) = states[bin] else {
                continue;
            };

            let candidate_profit = previous.profit + item.profit;
            let candidate_weight = previous.weight + item.weight;
            if candidate_weight > capacity {
                continue;
            }

            let target_bin = bin_index(candidate_weight, capacity, bins);
            if states[target_bin].is_some_and(|state| candidate_profit <= state.profit) {
                continue;
            }

            nodes.push(Node {
                item_index,
                previous: previous.node,
            });
            states[target_bin] = Some(State {
                profit: candidate_profit,
                weight: candidate_weight,
                node: Some(nodes.len() - 1),
            });

            if candidate_profit > best_profit {
                best_profit = candidate_profit;
                best_bin = target_bin;
            }
        }
    }

    let best_state = states[best_bin].unwrap_or(State {
        profit: 0.0,
        weight: 0.0,
        node: None,
    });
    let mut selected = vec![false; n];
    let mut node = best_state.node;
    while let Some(node_index) = node {
        let current = nodes[node_index];
        selected[current.item_index] = true;
        node = current.previous;
    }

    let p_max = greedy_plus_upper_bound(&items, capacity);
    Ok(finish_solution(
        &items,
        &selected,
        best_state.profit,
        best_state.weight,
        p_max,
    ))
}

#[derive(Debug, Clone, Copy)]
struct State {
    profit: f64,
    weight: f64,
    node: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct Node {
    item_index: usize,
    previous: Option<usize>,
}
