use binned_greedy_repair::{
    solve_bgr, solve_xdp, BgrOptions, InputError, Item, Solution, XdpOptions,
};

#[test]
fn solvers_return_feasible_consistent_selections() {
    let mut rng = SplitMix64::new(11);

    for _ in 0..20 {
        let (items, capacity) = random_instance(&mut rng, 200, 0.45);

        let results = [
            (
                "xdp",
                solve_xdp(&items, capacity, XdpOptions::default()).unwrap(),
            ),
            (
                "bgr",
                solve_bgr(&items, capacity, BgrOptions::default()).unwrap(),
            ),
        ];

        for (name, solution) in results {
            assert_solution_matches_selection(name, &items, capacity, &solution);
        }
    }
}

#[test]
fn selected_indexes_refer_to_input_positions() {
    let items = [
        Item::new(4.0, 4.0),
        Item::new(8.0, 2.0),
        Item::new(7.0, 3.0),
    ];

    let solution = solve_bgr(&items, 5.0, BgrOptions::default()).unwrap();

    assert_eq!(solution.selected, vec![1, 2]);
    assert_eq!(solution.profit, 15.0);
    assert_eq!(solution.weight, 5.0);
}

#[test]
fn zero_options_use_defaults() {
    let items = [Item::new(3.0, 2.0), Item::new(4.0, 3.0)];
    let bgr = solve_bgr(
        &items,
        3.0,
        BgrOptions {
            bin_factor: 0,
            repair_passes: 0,
            items_per_bin: 0,
        },
    )
    .unwrap();
    let xdp = solve_xdp(&items, 3.0, XdpOptions { bin_factor: 0 }).unwrap();

    assert!(bgr.weight <= 3.0);
    assert!(xdp.weight <= 3.0);
}

#[test]
fn zero_capacity_can_select_zero_weight_profit() {
    let items = [Item::new(2.0, 0.0), Item::new(10.0, 1.0)];

    let bgr = solve_bgr(&items, 0.0, BgrOptions::default()).unwrap();
    let xdp = solve_xdp(&items, 0.0, XdpOptions::default()).unwrap();

    assert_eq!(bgr.selected, vec![0]);
    assert_eq!(xdp.selected, vec![0]);
    assert_eq!(bgr.profit, 2.0);
    assert_eq!(xdp.profit, 2.0);
}

#[test]
fn invalid_inputs_are_rejected() {
    let negative_capacity = solve_bgr(&[], -1.0, BgrOptions::default()).unwrap_err();
    assert_eq!(
        negative_capacity,
        InputError::InvalidCapacity { capacity: -1.0 }
    );

    let invalid_item = solve_xdp(
        &[Item::new(1.0, 1.0), Item::new(f64::NAN, 2.0)],
        10.0,
        XdpOptions::default(),
    )
    .unwrap_err();
    match invalid_item {
        InputError::InvalidItem {
            index,
            profit,
            weight,
        } => {
            assert_eq!(index, 1);
            assert!(profit.is_nan());
            assert_eq!(weight, 2.0);
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

fn assert_solution_matches_selection(
    name: &str,
    items: &[Item],
    capacity: f64,
    solution: &Solution,
) {
    let (profit, weight) = selected_totals(items, &solution.selected);

    assert!(
        weight <= capacity + 1e-9,
        "{name} returned infeasible weight {weight:.12} > capacity {capacity:.12}"
    );
    assert!(
        (profit - solution.profit).abs() <= 1e-9,
        "{name} profit mismatch: selected {profit:.12}, result {:.12}",
        solution.profit
    );
    assert!(
        (weight - solution.weight).abs() <= 1e-9,
        "{name} weight mismatch: selected {weight:.12}, result {:.12}",
        solution.weight
    );
}

fn random_instance(rng: &mut SplitMix64, n: usize, capacity_frac: f64) -> (Vec<Item>, f64) {
    let mut items = Vec::with_capacity(n);
    let mut total_weight = 0.0;

    for _ in 0..n {
        let profit = 1e-9 + rng.next_f64();
        let weight = 1e-9 + rng.next_f64();
        items.push(Item::new(profit, weight));
        total_weight += weight;
    }

    (items, capacity_frac * total_weight)
}

fn selected_totals(items: &[Item], selected: &[usize]) -> (f64, f64) {
    let mut profit = 0.0;
    let mut weight = 0.0;

    for &index in selected {
        profit += items[index].profit;
        weight += items[index].weight;
    }

    (profit, weight)
}

#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }
}
