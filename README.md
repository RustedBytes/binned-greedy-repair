# Binned Greedy Repair

[![Crates.io Version](https://img.shields.io/crates/v/binned-greedy-repair)](https://crates.io/crates/binned-greedy-repair)

Fast approximate solvers for non-negative 0/1 knapsack instances.

This crate provides:

- `solve_bgr`: Binned Greedy Repair, a density-greedy heuristic with cheap local repair passes.
- `solve_xdp`: an XDP-style binned dynamic-programming solver for comparison.
- A `p_max` certificate and `relative_error` bound on each returned `Solution`.

The crate is dependency-free and intended to be publishable as `binned-greedy-repair`.

## Install

```toml
[dependencies]
binned-greedy-repair = "0.1"
```

## Example

```rust
use binned_greedy_repair::{solve_bgr, BgrOptions, Item};

fn main() -> Result<(), binned_greedy_repair::InputError> {
    let items = [
        Item::new(10.0, 5.0),
        Item::new(7.0, 3.0),
        Item::new(4.0, 2.0),
    ];

    let solution = solve_bgr(&items, 5.0, BgrOptions::default())?;

    println!("profit: {}", solution.profit);
    println!("weight: {}", solution.weight);
    println!("selected input indexes: {:?}", solution.selected);
    println!("relative error bound: {}", solution.relative_error);

    Ok(())
}
```

## Algorithm

BGR is a simpler, faster heuristic inspired by XDP for large 0/1 knapsack instances.

1. Sort items by decreasing density, `profit / weight`.
2. Build the ordinary greedy solution.
3. Put every unselected item into a weight bin, retaining the best-profit candidates per bin.
4. Build prefix maxima so a query can find a strong unselected item under a weight limit.
5. Run a small number of repair passes:
   - add one unselected item if it fits the remaining capacity;
   - otherwise swap one selected item for a better unselected item when profitable.
6. Compute the same greedy-plus fractional upper bound, `p_max`, used by XDP-style solvers.

The returned `Solution::selected` indexes refer to the original input slice order.

## Defaults

```rust
use binned_greedy_repair::{BgrOptions, XdpOptions};

assert_eq!(BgrOptions::default().bin_factor, 8);
assert_eq!(BgrOptions::default().repair_passes, 2);
assert_eq!(BgrOptions::default().items_per_bin, 4);

assert_eq!(XdpOptions::default().bin_factor, 12);
```

For maximum speed, reduce BGR to one repair pass and a bin factor around `4`. For stronger repairs,
try a bin factor around `12`, three repair passes, and `8` items per bin.

## Comparison Runner

```sh
cargo run --release --example compare -- --n 10000 --trials 5 --seed 1
cargo run --release --example compare -- --n 100000 --trials 3 --xdp-g 12 --bgr-g 8 --bgr-passes 2 --items-per-bin 4
cargo run --release --example compare -- --n 10000 --trials 5 --csv > comparison.csv
```

## SIMD

Density preparation precomputes `profit / weight` once before sorting. On nightly Rust, enable
`std::simd` acceleration for that step with:

```sh
cargo +nightly run --release --features portable-simd --example compare -- --n 100000 --trials 3
```

## Implementations

- in Go: https://github.com/GoingBytes/binned-greedy-repair

## License

Apache-2.0. See `LICENSE-2.0.txt`.
