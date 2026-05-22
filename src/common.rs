use crate::{InputError, Item, Solution};

#[derive(Debug, Clone, Copy)]
pub(crate) struct IndexedItem {
    pub item: Item,
    pub density: f64,
    pub original_index: usize,
}

pub(crate) fn prepare_items(input: &[Item], capacity: f64) -> Result<Vec<IndexedItem>, InputError> {
    validate_capacity(capacity)?;

    let mut items = Vec::with_capacity(input.len());
    for (index, &item) in input.iter().enumerate() {
        validate_item(index, item)?;
        items.push(IndexedItem {
            item,
            density: 0.0,
            original_index: index,
        });
    }
    fill_densities(&mut items);
    sort_by_density(&mut items);
    Ok(items)
}

pub(crate) fn ceil_log2(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }

    (usize::BITS - (n - 1).leading_zeros()) as usize
}

pub(crate) fn bin_index(weight: f64, capacity: f64, bins: usize) -> usize {
    if bins == 0 || capacity <= 0.0 || weight <= 0.0 {
        return 0;
    }

    let scaled = (weight * bins as f64 / capacity).floor();
    if scaled <= 0.0 {
        0
    } else {
        (scaled as usize).min(bins)
    }
}

pub(crate) fn greedy_plus_upper_bound(items: &[IndexedItem], capacity: f64) -> f64 {
    let mut profit = 0.0;
    let mut weight = 0.0;

    for indexed in items {
        let item = indexed.item;
        if weight + item.weight <= capacity {
            profit += item.profit;
            weight += item.weight;
            continue;
        }

        if item.weight > 0.0 {
            return profit + (capacity - weight) * item.profit / item.weight;
        }

        return profit;
    }

    profit
}

pub(crate) fn finish_solution(
    items: &[IndexedItem],
    selected_sorted: &[bool],
    profit: f64,
    weight: f64,
    p_max: f64,
) -> Solution {
    let mut selected = selected_sorted
        .iter()
        .enumerate()
        .filter_map(|(index, &is_selected)| is_selected.then_some(items[index].original_index))
        .collect::<Vec<_>>();
    selected.sort_unstable();

    let mut relative_error = 0.0;
    if p_max > 0.0 {
        relative_error = (p_max - profit) / p_max;
        if relative_error < 0.0 && relative_error > -1e-12 {
            relative_error = 0.0;
        }
    }

    Solution {
        profit,
        weight,
        p_max,
        relative_error,
        selected,
    }
}

fn validate_capacity(capacity: f64) -> Result<(), InputError> {
    if capacity.is_finite() && capacity >= 0.0 {
        Ok(())
    } else {
        Err(InputError::InvalidCapacity { capacity })
    }
}

fn validate_item(index: usize, item: Item) -> Result<(), InputError> {
    if item.profit.is_finite()
        && item.profit >= 0.0
        && item.weight.is_finite()
        && item.weight >= 0.0
    {
        Ok(())
    } else {
        Err(InputError::InvalidItem {
            index,
            profit: item.profit,
            weight: item.weight,
        })
    }
}

fn sort_by_density(items: &mut [IndexedItem]) {
    items.sort_by(|a, b| {
        b.density
            .total_cmp(&a.density)
            .then_with(|| b.item.profit.total_cmp(&a.item.profit))
            .then_with(|| a.item.weight.total_cmp(&b.item.weight))
            .then_with(|| a.original_index.cmp(&b.original_index))
    });
}

#[cfg(feature = "portable-simd")]
fn fill_densities(items: &mut [IndexedItem]) {
    use std::simd::{cmp::SimdPartialEq, Select, Simd};

    const LANES: usize = 8;

    let zero = Simd::<f64, LANES>::splat(0.0);
    let infinity = Simd::<f64, LANES>::splat(f64::INFINITY);

    let mut chunks = items.chunks_exact_mut(LANES);

    for chunk in &mut chunks {
        let profits = Simd::from_array(std::array::from_fn(|i| chunk[i].item.profit));
        let weights = Simd::from_array(std::array::from_fn(|i| chunk[i].item.weight));
        let densities = weights.simd_eq(zero).select(infinity, profits / weights);

        for (indexed, density) in chunk.iter_mut().zip(densities.to_array()) {
            indexed.density = density;
        }
    }

    for indexed in chunks.into_remainder() {
        indexed.density = density(indexed.item);
    }
}

#[cfg(not(feature = "portable-simd"))]
fn fill_densities(items: &mut [IndexedItem]) {
    for indexed in items {
        indexed.density = density(indexed.item);
    }
}

fn density(item: Item) -> f64 {
    if item.weight == 0.0 {
        f64::INFINITY
    } else {
        item.profit / item.weight
    }
}
