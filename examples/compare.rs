use std::env;
use std::process;
use std::time::{Duration, Instant};

use binned_greedy_repair::{solve_bgr, solve_xdp, BgrOptions, Item, Solution, XdpOptions};

fn main() {
    let args = Args::parse().unwrap_or_else(|error| {
        eprintln!("{error}");
        eprintln!("{}", Args::usage());
        process::exit(2);
    });

    let mut rng = SplitMix64::new(args.seed);
    let mut rows = Vec::with_capacity(args.trials);

    for trial in 1..=args.trials {
        let (items, capacity) = random_instance(&mut rng, args.n, args.capacity_frac);

        let xdp_start = Instant::now();
        let xdp = solve_xdp(
            &items,
            capacity,
            XdpOptions {
                bin_factor: args.xdp_bin_factor,
            },
        )
        .expect("generated input is valid");
        let xdp_elapsed = xdp_start.elapsed();

        let bgr_start = Instant::now();
        let bgr = solve_bgr(
            &items,
            capacity,
            BgrOptions {
                bin_factor: args.bgr_bin_factor,
                repair_passes: args.bgr_repair_passes,
                items_per_bin: args.items_per_bin,
            },
        )
        .expect("generated input is valid");
        let bgr_elapsed = bgr_start.elapsed();

        rows.push(Row {
            trial,
            n: args.n,
            capacity,
            profit_gap: xdp.profit - bgr.profit,
            xdp,
            bgr,
            xdp_elapsed,
            bgr_elapsed,
        });
    }

    if args.csv {
        write_csv(&rows);
    } else {
        write_table(&rows);
    }
}

#[derive(Debug, Clone)]
struct Args {
    n: usize,
    trials: usize,
    seed: u64,
    capacity_frac: f64,
    xdp_bin_factor: usize,
    bgr_bin_factor: usize,
    bgr_repair_passes: usize,
    items_per_bin: usize,
    csv: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            n: 10_000,
            trials: 5,
            seed: 1,
            capacity_frac: 0.5,
            xdp_bin_factor: XdpOptions::default().bin_factor,
            bgr_bin_factor: BgrOptions::default().bin_factor,
            bgr_repair_passes: BgrOptions::default().repair_passes,
            items_per_bin: BgrOptions::default().items_per_bin,
            csv: false,
        }
    }
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut args = Self::default();
        let mut raw = env::args().skip(1);

        while let Some(flag) = raw.next() {
            match flag.as_str() {
                "-h" | "--help" => {
                    println!("{}", Self::usage());
                    process::exit(0);
                }
                "-n" | "--n" => args.n = parse_value(&flag, raw.next())?,
                "--trials" => args.trials = parse_value(&flag, raw.next())?,
                "--seed" => args.seed = parse_value(&flag, raw.next())?,
                "--capacity-frac" => args.capacity_frac = parse_value(&flag, raw.next())?,
                "--xdp-g" | "--xdp-bin-factor" => {
                    args.xdp_bin_factor = parse_value(&flag, raw.next())?;
                }
                "--bgr-g" | "--bgr-bin-factor" => {
                    args.bgr_bin_factor = parse_value(&flag, raw.next())?;
                }
                "--bgr-passes" | "--bgr-repair-passes" => {
                    args.bgr_repair_passes = parse_value(&flag, raw.next())?;
                }
                "--items-per-bin" => args.items_per_bin = parse_value(&flag, raw.next())?,
                "--csv" => args.csv = true,
                other => return Err(format!("unknown argument: {other}")),
            }
        }

        if args.n == 0 || args.trials == 0 {
            return Err("--n and --trials must be positive".to_string());
        }
        if !(args.capacity_frac > 0.0 && args.capacity_frac <= 1.0) {
            return Err("--capacity-frac must be in (0, 1]".to_string());
        }

        Ok(args)
    }

    fn usage() -> &'static str {
        "usage: cargo run --example compare -- [--n N] [--trials N] [--seed N] [--capacity-frac F] [--xdp-g G] [--bgr-g G] [--bgr-passes R] [--items-per-bin K] [--csv]"
    }
}

#[derive(Debug, Clone)]
struct Row {
    trial: usize,
    n: usize,
    capacity: f64,
    xdp: Solution,
    bgr: Solution,
    xdp_elapsed: Duration,
    bgr_elapsed: Duration,
    profit_gap: f64,
}

fn parse_value<T>(flag: &str, value: Option<String>) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let value = value.ok_or_else(|| format!("{flag} requires a value"))?;
    value
        .parse()
        .map_err(|error| format!("invalid value for {flag}: {error}"))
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

fn write_table(rows: &[Row]) {
    println!(
        "trial\tn\txdp_profit\tbgr_profit\tgap_xdp_minus_bgr\txdp_err\tbgr_err\txdp_ms\tbgr_ms\tspeedup"
    );

    let mut total_xdp_profit = 0.0;
    let mut total_bgr_profit = 0.0;
    let mut total_xdp_elapsed = Duration::ZERO;
    let mut total_bgr_elapsed = Duration::ZERO;

    for row in rows {
        total_xdp_profit += row.xdp.profit;
        total_bgr_profit += row.bgr.profit;
        total_xdp_elapsed += row.xdp_elapsed;
        total_bgr_elapsed += row.bgr_elapsed;

        println!(
            "{}\t{}\t{:.9}\t{:.9}\t{:.9}\t{:.6}\t{:.6}\t{:.3}\t{:.3}\t{:.2}x",
            row.trial,
            row.n,
            row.xdp.profit,
            row.bgr.profit,
            row.profit_gap,
            row.xdp.relative_error,
            row.bgr.relative_error,
            duration_ms(row.xdp_elapsed),
            duration_ms(row.bgr_elapsed),
            speedup(row.xdp_elapsed, row.bgr_elapsed),
        );
    }

    let count = rows.len() as f64;
    println!(
        "avg\t{}\t{:.9}\t{:.9}\t{:.9}\t\t\t{:.3}\t{:.3}\t{:.2}x",
        rows[0].n,
        total_xdp_profit / count,
        total_bgr_profit / count,
        (total_xdp_profit - total_bgr_profit) / count,
        duration_ms(total_xdp_elapsed) / count,
        duration_ms(total_bgr_elapsed) / count,
        speedup(total_xdp_elapsed, total_bgr_elapsed),
    );
}

fn write_csv(rows: &[Row]) {
    println!(
        "trial,n,capacity,xdp_profit,xdp_weight,xdp_pmax,xdp_error,xdp_selected,xdp_ns,bgr_profit,bgr_weight,bgr_pmax,bgr_error,bgr_selected,bgr_ns,profit_gap_xdp_minus_bgr,speedup"
    );

    for row in rows {
        println!(
            "{},{},{:.17},{:.17},{:.17},{:.17},{:.17},{},{},{:.17},{:.17},{:.17},{:.17},{},{},{:.17},{:.6}",
            row.trial,
            row.n,
            row.capacity,
            row.xdp.profit,
            row.xdp.weight,
            row.xdp.p_max,
            row.xdp.relative_error,
            row.xdp.selected.len(),
            row.xdp_elapsed.as_nanos(),
            row.bgr.profit,
            row.bgr.weight,
            row.bgr.p_max,
            row.bgr.relative_error,
            row.bgr.selected.len(),
            row.bgr_elapsed.as_nanos(),
            row.profit_gap,
            speedup(row.xdp_elapsed, row.bgr_elapsed),
        );
    }
}

fn duration_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn speedup(slow: Duration, fast: Duration) -> f64 {
    if fast.is_zero() {
        0.0
    } else {
        slow.as_secs_f64() / fast.as_secs_f64()
    }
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
