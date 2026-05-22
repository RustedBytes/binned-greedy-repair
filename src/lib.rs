#![cfg_attr(feature = "portable-simd", feature(portable_simd))]

//! Fast approximate solvers for 0/1 knapsack instances.
//!
//! The crate exposes two solvers:
//!
//! - [`solve_bgr`], the Binned Greedy Repair heuristic.
//! - [`solve_xdp`], a compact XDP-style dynamic-programming comparison solver.
//!
//! Both solvers accept non-negative finite profits and weights. The
//! [`Solution::selected`] vector contains indexes into the input slice.
//!
//! ```
//! use binned_greedy_repair::{solve_bgr, BgrOptions, Item};
//!
//! let items = [
//!     Item::new(10.0, 5.0),
//!     Item::new(7.0, 3.0),
//!     Item::new(4.0, 2.0),
//! ];
//!
//! let solution = solve_bgr(&items, 5.0, BgrOptions::default())?;
//! assert!(solution.weight <= 5.0);
//! # Ok::<(), binned_greedy_repair::InputError>(())
//! ```

mod bgr;
mod common;
mod types;
mod xdp;

pub use bgr::{solve_bgr, BgrOptions};
pub use types::{InputError, Item, Solution};
pub use xdp::{solve_xdp, XdpOptions};
