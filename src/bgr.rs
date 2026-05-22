use crate::common::{
    bin_index, ceil_log2, finish_solution, greedy_plus_upper_bound, prepare_items, IndexedItem,
};
use crate::{InputError, Solution};

/// Configuration for [`solve_bgr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BgrOptions {
    /// Bin multiplier used as `bin_factor * ceil(log2(n))`.
    pub bin_factor: usize,
    /// Number of repair passes after the initial greedy solution.
    pub repair_passes: usize,
    /// Number of candidate items retained per bin.
    pub items_per_bin: usize,
}

impl Default for BgrOptions {
    fn default() -> Self {
        Self {
            bin_factor: 8,
            repair_passes: 2,
            items_per_bin: 4,
        }
    }
}

impl BgrOptions {
    fn normalized(self) -> Self {
        let defaults = Self::default();
        Self {
            bin_factor: nonzero_or(self.bin_factor, defaults.bin_factor),
            repair_passes: nonzero_or(self.repair_passes, defaults.repair_passes),
            items_per_bin: nonzero_or(self.items_per_bin, defaults.items_per_bin),
        }
    }
}

/// Runs the Binned Greedy Repair heuristic.
///
/// BGR starts from a density-sorted greedy solution, then uses weight bins to
/// find direct additions and profitable one-for-one swaps. It is intended as a
/// fast first-pass solver for large non-negative 0/1 knapsack instances.
pub fn solve_bgr(
    input: &[crate::Item],
    capacity: f64,
    options: BgrOptions,
) -> Result<Solution, InputError> {
    let items = prepare_items(input, capacity)?;
    let n = items.len();
    if n == 0 {
        return Ok(Solution::default());
    }

    let options = options.normalized();
    let bins = (options.bin_factor * ceil_log2(n)).max(1);

    let mut selected = vec![false; n];
    let mut profit = 0.0;
    let mut weight = 0.0;

    for (index, indexed) in items.iter().enumerate() {
        let item = indexed.item;
        if weight + item.weight <= capacity {
            selected[index] = true;
            profit += item.profit;
            weight += item.weight;
        }
    }

    for _ in 0..options.repair_passes {
        match next_repair(
            &items,
            &selected,
            capacity,
            weight,
            bins,
            options.items_per_bin,
        ) {
            Repair::Add(add) => {
                selected[add] = true;
                profit += items[add].item.profit;
                weight += items[add].item.weight;
            }
            Repair::Swap { drop, add } => {
                selected[drop] = false;
                selected[add] = true;
                profit += items[add].item.profit - items[drop].item.profit;
                weight += items[add].item.weight - items[drop].item.weight;
            }
            Repair::None => break,
        }
    }

    let p_max = greedy_plus_upper_bound(&items, capacity);
    Ok(finish_solution(&items, &selected, profit, weight, p_max))
}

#[derive(Debug, Clone, Copy)]
enum Repair {
    Add(usize),
    Swap { drop: usize, add: usize },
    None,
}

fn next_repair(
    items: &[IndexedItem],
    selected: &[bool],
    capacity: f64,
    weight: f64,
    bins: usize,
    items_per_bin: usize,
) -> Repair {
    let index = RepairIndex::new(items, selected, capacity, bins, items_per_bin);

    if let Some(add) = index.best_with_weight_at_most(capacity - weight) {
        return Repair::Add(add);
    }

    let mut best_gain = 0.0;
    let mut best_swap = None;

    for (drop, &is_selected) in selected.iter().enumerate() {
        if !is_selected {
            continue;
        }

        let limit = capacity - weight + items[drop].item.weight;
        let Some(add) = index.best_with_weight_at_most(limit) else {
            continue;
        };

        let gain = items[add].item.profit - items[drop].item.profit;
        if gain > best_gain {
            best_gain = gain;
            best_swap = Some((drop, add));
        }
    }

    if let Some((drop, add)) = best_swap {
        Repair::Swap { drop, add }
    } else {
        Repair::None
    }
}

struct RepairIndex<'a> {
    items: &'a [IndexedItem],
    selected: &'a [bool],
    capacity: f64,
    bins: usize,
    bin_best: Vec<Vec<usize>>,
    prefix_best: Vec<Vec<usize>>,
}

impl<'a> RepairIndex<'a> {
    fn new(
        items: &'a [IndexedItem],
        selected: &'a [bool],
        capacity: f64,
        bins: usize,
        items_per_bin: usize,
    ) -> Self {
        let mut index = Self {
            items,
            selected,
            capacity,
            bins,
            bin_best: vec![Vec::new(); bins + 1],
            prefix_best: vec![Vec::new(); bins + 1],
        };

        for (item_index, indexed) in items.iter().enumerate() {
            if selected[item_index] || indexed.item.weight > capacity {
                continue;
            }

            let bin = bin_index(indexed.item.weight, capacity, bins);
            insert_top(&mut index.bin_best[bin], item_index, items, items_per_bin);
        }

        for bin in 0..=bins {
            if bin > 0 {
                index.prefix_best[bin] = index.prefix_best[bin - 1].clone();
            }

            for &item_index in &index.bin_best[bin] {
                insert_top(
                    &mut index.prefix_best[bin],
                    item_index,
                    items,
                    items_per_bin,
                );
            }
        }

        index
    }

    fn best_with_weight_at_most(&self, limit: f64) -> Option<usize> {
        if limit < 0.0 {
            return None;
        }

        let bin = bin_index(limit.min(self.capacity), self.capacity, self.bins);
        for &item_index in &self.prefix_best[bin] {
            if !self.selected[item_index] && self.items[item_index].item.weight <= limit {
                return Some(item_index);
            }
        }

        for bin in (0..=bin).rev() {
            for &item_index in &self.bin_best[bin] {
                if !self.selected[item_index] && self.items[item_index].item.weight <= limit {
                    return Some(item_index);
                }
            }
        }

        None
    }
}

fn insert_top(top: &mut Vec<usize>, candidate: usize, items: &[IndexedItem], limit: usize) {
    if limit == 0 || top.contains(&candidate) {
        return;
    }

    top.push(candidate);
    top.sort_by(|&a, &b| {
        let a = items[a];
        let b = items[b];

        b.item
            .profit
            .total_cmp(&a.item.profit)
            .then_with(|| a.item.weight.total_cmp(&b.item.weight))
            .then_with(|| a.original_index.cmp(&b.original_index))
    });
    top.truncate(limit);
}

const fn nonzero_or(value: usize, fallback: usize) -> usize {
    if value == 0 {
        fallback
    } else {
        value
    }
}
