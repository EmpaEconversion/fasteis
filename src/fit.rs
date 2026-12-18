// Copyright © 2026, Empa.
use std::cell::RefCell;
use std::f64::consts::TAU;

use argmin::core::{CostFunction, Executor, State};
use argmin::solver::neldermead::NelderMead;
use argmin::solver::particleswarm::ParticleSwarm;
use argmin::solver::simulatedannealing::{Anneal, SimulatedAnnealing};
use differential_evolution::self_adaptive_de;
use levenberg_marquardt::{LeastSquaresProblem, LevenbergMarquardt};
use nalgebra::{DMatrix, DVector, Dyn};
use std::sync::atomic::{AtomicU64, Ordering};

use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::arcs;
use crate::circuit::{self, Node, Series};
use crate::models::apply_permutation;

#[derive(Clone, Copy, Debug)]
pub enum Weighting {
    Unit,
    Modulus,
}

#[derive(Clone, Copy, Debug)]
pub struct FitOptions {
    pub max_iterations: u32,
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions {
            max_iterations: 200,
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-8,
        }
    }
}

/// Counts full impedance sweeps, the unit of work a fit actually spends.
///
/// Every sweep goes through `residuals`, so counting there cannot miss one. A
/// finite-difference Jacobian is `2 * n_params` sweeps and is counted the same way.
/// Shared across restarts and across the rayon threads inside `jacobian_columns`.
#[derive(Debug, Clone, Default)]
pub(crate) struct Evaluations(std::sync::Arc<AtomicU64>);

impl Evaluations {
    fn bump(&self) {
        self.add(1);
    }

    fn add(&self, n: u64) {
        self.0.fetch_add(n, Ordering::Relaxed);
    }

    fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

#[derive(Debug)]
pub struct FitOutcome {
    pub node: Series,
    pub param_names: Vec<String>,
    pub params: Vec<f64>,
    pub success: bool,
    pub iterations: u64,
    pub impedance_evals: u64,
    pub cost: f64,
    pub chi_square: f64,
    /// Aligned with `params`, NaN for parameters held fixed and infinite for
    /// parameters the data does not determine. None without spare degrees of freedom.
    pub stderr: Option<Vec<f64>>,
}

/// A circuit to fit, with some parameters held at their starting values.
/// Solvers only see the free parameters; `expand` fills the fixed ones back in.
#[derive(Debug, Clone)]
pub struct Problem {
    topology: Series,
    values: Vec<f64>,
    free: Vec<usize>,
}

impl Problem {
    /// Every parameter free, starting from the circuit's current values.
    pub fn new(topology: &[Node]) -> Self {
        Self::with_fixed(topology, &[])
    }

    /// Hold the parameters at `fixed` (indices into `param_names()`) at their
    /// current values.
    pub fn with_fixed(topology: &[Node], fixed: &[usize]) -> Self {
        let values = circuit::param_values(topology);
        let free = (0..values.len()).filter(|i| !fixed.contains(i)).collect();
        Problem {
            topology: topology.to_vec(),
            values,
            free,
        }
    }

    fn n_free(&self) -> usize {
        self.free.len()
    }

    /// Starting values of the free parameters.
    fn start(&self) -> Vec<f64> {
        self.restrict(&self.values)
    }

    fn bounds(&self) -> Vec<(f64, f64)> {
        let all = circuit::param_bounds(&self.topology);
        self.free.iter().map(|&i| all[i]).collect()
    }

    /// Full parameter vector from free values.
    fn expand(&self, free: &[f64]) -> Vec<f64> {
        let mut full = self.values.clone();
        for (&i, &v) in self.free.iter().zip(free) {
            full[i] = v;
        }
        full
    }

    /// Free values picked out of a full parameter vector.
    fn restrict(&self, full: &[f64]) -> Vec<f64> {
        self.free.iter().map(|&i| full[i]).collect()
    }

    /// The same problem, starting from other free values.
    fn starting_at(&self, free: &[f64]) -> Problem {
        Problem {
            topology: self.topology.clone(),
            values: self.expand(free),
            free: self.free.clone(),
        }
    }

    fn residuals(
        &self,
        free: &[f64],
        omegas: &[f64],
        z_measured: &[Complex64],
        weights: &[f64],
        evals: &Evaluations,
    ) -> Vec<f64> {
        residuals(
            &self.topology,
            &self.expand(free),
            omegas,
            z_measured,
            weights,
            evals,
        )
    }
}

#[derive(Debug)]
pub enum FitError {
    LengthMismatch,
    EmptyData,
    NoFreeParameters,
    SolverError(String),
    UnknownMethod(String),
}

impl std::fmt::Display for FitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FitError::LengthMismatch => {
                f.write_str("frequencies and impedances must have the same length")
            }
            FitError::EmptyData => f.write_str("frequencies and impedances must not be empty"),
            FitError::NoFreeParameters => f.write_str("circuit has no free parameters to fit"),
            FitError::SolverError(msg) => write!(f, "solver error: {msg}"),
            FitError::UnknownMethod(m) => {
                write!(
                    f,
                    "unknown fit method {m:?}, expected one of \"levenberg_marquardt\", \"particle_swarm\", \
                     \"nelder_mead\", \"differential_evolution\", \"simulated_annealing\", \"basin_hopping\""
                )
            }
        }
    }
}

pub(crate) fn compute_weights(z_measured: &[Complex64], weighting: Weighting) -> Vec<f64> {
    match weighting {
        Weighting::Unit => vec![1.0; z_measured.len()],
        Weighting::Modulus => z_measured.iter().map(|z| z.norm().max(1e-30)).collect(),
    }
}

/// Interleaved `[re0, im0, re1, im1, ...]` weighted residual vector, length `2N`.
/// Optimizer-agnostic: operates on plain `Vec<f64>`, reused unchanged by any future
/// non-LM backend (see the `argmin` extensibility note in the fit() design).
pub(crate) fn residuals(
    topology: &[Node],
    p: &[f64],
    omegas: &[f64],
    z_measured: &[Complex64],
    weights: &[f64],
    evals: &Evaluations,
) -> Vec<f64> {
    evals.bump();
    let mut r = vec![0.0; 2 * omegas.len()];
    for (i, &omega) in omegas.iter().enumerate() {
        let z = circuit::impedance_with_params(topology, p, omega);
        let w = weights[i];
        r[2 * i] = (z.re - z_measured[i].re) / w;
        r[2 * i + 1] = (z.im - z_measured[i].im) / w;
    }
    r
}

/// Central-difference Jacobian columns.
/// Perturbations are not clamped to physical bounds: impedance() is smooth well outside
/// those ranges, so clamping here would bias the derivative estimate near a boundary.
/// One column per free parameter of `problem`, with `p` holding the free values.
pub(crate) fn jacobian_columns(
    problem: &Problem,
    p: &[f64],
    omegas: &[f64],
    z_measured: &[Complex64],
    weights: &[f64],
    evals: &Evaluations,
) -> Vec<Vec<f64>> {
    (0..p.len())
        .into_par_iter()
        .map(|j| {
            let h = f64::EPSILON.cbrt() * p[j].abs().max(1e-8);
            let mut p_plus = p.to_vec();
            p_plus[j] += h;
            let mut p_minus = p.to_vec();
            p_minus[j] -= h;
            let r_plus = problem.residuals(&p_plus, omegas, z_measured, weights, evals);
            let r_minus = problem.residuals(&p_minus, omegas, z_measured, weights, evals);
            r_plus
                .iter()
                .zip(&r_minus)
                .map(|(a, b)| (a - b) / (2.0 * h))
                .collect()
        })
        .collect()
}

/// Adapter implementing `LeastSquaresProblem` for the `levenberg-marquardt` crate.
/// Operates in log-coordinate space for open-bound (lower-bound-only) parameters --
/// reusing the same `to_pso_coord`/`from_pso_coord` transform PSO uses -- and raw
/// physical space for double-bounded ones (alpha/gamma).
struct LmProblem<'a> {
    evals: &'a Evaluations,
    problem: &'a Problem,
    omegas: Vec<f64>,
    z_measured: &'a [Complex64],
    weights: Vec<f64>,
    bounds: Vec<(f64, f64)>,
    coord: DVector<f64>,
    /// Parameters held at their starting coordinate for the whole run, via a
    /// zeroed Jacobian column in `jacobian()`.
    pinned: Vec<bool>,
}

impl LmProblem<'_> {
    fn physical(&self) -> Vec<f64> {
        self.coord
            .iter()
            .zip(&self.bounds)
            .map(|(&c, &b)| from_pso_coord(c, b))
            .collect()
    }
}

impl LeastSquaresProblem<f64, Dyn, Dyn> for LmProblem<'_> {
    type ParameterStorage = nalgebra::storage::Owned<f64, Dyn>;
    type ResidualStorage = nalgebra::storage::Owned<f64, Dyn>;
    type JacobianStorage = nalgebra::storage::Owned<f64, Dyn, Dyn>;

    fn set_params(&mut self, c: &DVector<f64>) {
        self.coord = c.clone();
    }

    fn params(&self) -> DVector<f64> {
        self.coord.clone()
    }

    fn residuals(&self) -> Option<DVector<f64>> {
        let p = self.physical();
        Some(DVector::from_vec(self.problem.residuals(
            &p,
            &self.omegas,
            self.z_measured,
            &self.weights,
            self.evals,
        )))
    }

    fn jacobian(&self) -> Option<DMatrix<f64>> {
        let p = self.physical();
        let cols = jacobian_columns(
            self.problem,
            &p,
            &self.omegas,
            self.z_measured,
            &self.weights,
            self.evals,
        );
        let m = cols.first()?.len();
        let n = cols.len();
        Some(DMatrix::from_fn(m, n, |i, j| {
            if self.pinned[j] {
                return 0.0;
            }
            let (lo, hi) = self.bounds[j];
            // d(physical)/d(coord): identity for double-bounded (hi finite), else
            // p = lo + 10^c => dp/dc = ln(10) * 10^c = ln(10) * (p - lo).
            let dp_dc = if hi.is_finite() {
                1.0
            } else {
                (p[j] - lo) * std::f64::consts::LN_10
            };
            cols[j][i] * dp_dc
        }))
    }
}

/// One LM run from a specific starting coordinate vector; returns (params, success,
/// evaluations). `pinned[j] == true` holds parameter `j` at `start_coord[j]` for the
/// whole run; pass an all-`false` mask for a normal, fully free run.
#[allow(clippy::too_many_arguments)] // threading the evaluation counter through
fn levenberg_marquardt_single_start(
    problem: &Problem,
    omegas: &[f64],
    z_measured: &[Complex64],
    weights: &[f64],
    bounds: &[(f64, f64)],
    start_coord: DVector<f64>,
    pinned: &[bool],
    options: &FitOptions,
    evals: &Evaluations,
) -> (Vec<f64>, bool, u64) {
    let problem = LmProblem {
        evals,
        problem,
        omegas: omegas.to_vec(),
        z_measured,
        weights: weights.to_vec(),
        bounds: bounds.to_vec(),
        coord: start_coord,
        pinned: pinned.to_vec(),
    };

    let solver = LevenbergMarquardt::new()
        .with_ftol(options.ftol)
        .with_xtol(options.xtol)
        .with_gtol(options.gtol)
        .with_patience(options.max_iterations.max(1) as usize);

    let (solved, report) = solver.minimize(problem);
    let success = report.termination.was_successful();
    let params: Vec<f64> = solved
        .params()
        .iter()
        .zip(bounds)
        .map(|(&c, &b)| from_pso_coord(c, b))
        .collect();
    (params, success, report.number_of_evaluations as u64)
}

/// Multiplicative perturbations applied to open-bound (lower-bound-only)
/// parameters when generating candidate starting points, alongside the caller's
/// own guess (factor 1.0).
const LM_RESTART_FACTORS: [f64; 5] = [1.0, 3.0, 1.0 / 3.0, 8.0, 1.0 / 8.0];

/// Spread tried for double-bounded parameters (alpha/gamma) when generating
/// candidate starting points, alongside the caller's own guess.
const ALPHA_GAMMA_PROBES: [f64; 4] = [0.2, 0.4, 0.6, 0.8];

/// A candidate starting point: physical-space parameter values, plus its cost at a
/// single `residuals()` evaluation (no optimization).
struct Candidate {
    params: Vec<f64>,
    screening_cost: f64,
}

/// Candidate starting points for `levenberg_marquardt_fit`, ranked by screening
/// cost. Sweeps the open-bound parameters (`LM_RESTART_FACTORS`) and the
/// double-bounded parameters (`ALPHA_GAMMA_PROBES`) independently, each holding
/// the other group at the caller's guess.
fn candidate_starting_points(
    problem: &Problem,
    p0: &[f64],
    bounds: &[(f64, f64)],
    omegas: &[f64],
    z_measured: &[Complex64],
    weights: &[f64],
    evals: &Evaluations,
) -> Vec<Candidate> {
    let screen = |params: Vec<f64>| {
        let r = problem.residuals(&params, omegas, z_measured, weights, evals);
        let cost = 0.5 * r.iter().map(|x| x * x).sum::<f64>();
        Candidate {
            params,
            screening_cost: cost,
        }
    };

    let mut candidates = vec![screen(p0.to_vec())];

    for &factor in &LM_RESTART_FACTORS[1..] {
        let params: Vec<f64> = p0
            .iter()
            .zip(bounds)
            .map(|(&p, &(_lo, hi))| if hi.is_finite() { p } else { p * factor })
            .collect();
        candidates.push(screen(params));
    }

    for &probe in &ALPHA_GAMMA_PROBES {
        let params: Vec<f64> = p0
            .iter()
            .zip(bounds)
            .map(|(&p, &(lo, hi))| {
                if hi.is_finite() {
                    lo + probe * (hi - lo)
                } else {
                    p
                }
            })
            .collect();
        candidates.push(screen(params));
    }

    candidates.sort_by(|a, b| a.screening_cost.total_cmp(&b.screening_cost));
    candidates
}

/// Distance from either edge of `[0, 1]`, where a double-bounded parameter
/// counts as pinned in `looks_reliable`.
const BOUND_PIN_TOLERANCE: f64 = 1e-6;

/// Multiplicative distance from its starting value beyond which an open-bound
/// parameter counts as runaway in `looks_reliable`.
const RUNAWAY_RATIO: f64 = 1e6;

/// Multiplicative distance from its lower bound within which an open-bound
/// parameter counts as pinned in `looks_reliable`. Note that `lo` is a fixed
/// numerical floor (`1e-12`, see `Element::param_bounds`).
const LOWER_BOUND_PIN_FACTOR: f64 = 100.0;

/// Judge whether a converged value is trustworthy enough to stop restarting on.
/// If the solver says not converged, or any parameter landed pinned or runaway,
/// then more restarts are attempted.
fn looks_reliable(
    params: &[f64],
    p0: &[f64],
    bounds: &[(f64, f64)],
    success: bool,
    cost: f64,
) -> bool {
    if !success || !cost.is_finite() {
        return false;
    }
    params
        .iter()
        .zip(p0)
        .zip(bounds)
        .all(|((&p, &p0), &(lo, hi))| {
            if hi.is_finite() {
                let span = hi - lo;
                (p - lo).abs() > BOUND_PIN_TOLERANCE * span
                    && (hi - p).abs() > BOUND_PIN_TOLERANCE * span
            } else {
                let ratio = p / p0.abs().max(1e-300);
                p > lo * LOWER_BOUND_PIN_FACTOR
                    && ratio.is_finite()
                    && (1.0 / RUNAWAY_RATIO..RUNAWAY_RATIO).contains(&ratio)
            }
        })
}

/// Fit a circuit to impedance data with Levenberg-Marquardt.
/// Starts with several candidate starting points.
/// Fits most promising first.
/// Each run is clamped to the bounds (`in_bounds_result`) before its cost is compared.
/// Stops when fit converged and `looks_reliable` trusts the result.
/// Fallback to whichever run had the lowest cost.
pub fn levenberg_marquardt_fit(
    problem: &Problem,
    frequencies: &[f64],
    z_measured: &[Complex64],
    weighting: Weighting,
    options: &FitOptions,
) -> Result<FitOutcome, FitError> {
    if frequencies.len() != z_measured.len() {
        return Err(FitError::LengthMismatch);
    }
    if frequencies.is_empty() {
        return Err(FitError::EmptyData);
    }
    if problem.n_free() == 0 {
        return Err(FitError::NoFreeParameters);
    }

    let omegas: Vec<f64> = frequencies.iter().map(|f| TAU * f).collect();
    let weights = compute_weights(z_measured, weighting);
    let evals = Evaluations::default();
    let bounds = problem.bounds();
    let p0 = problem.start();

    let candidates =
        candidate_starting_points(problem, &p0, &bounds, &omegas, z_measured, &weights, &evals);

    let mut best: Option<(Vec<f64>, bool, f64)> = None;
    let mut total_evaluations = 0u64;

    let no_pinned = vec![false; p0.len()];
    for candidate in &candidates {
        let start_coord: Vec<f64> = candidate
            .params
            .iter()
            .zip(&bounds)
            .map(|(&p, &b)| to_pso_coord(p, b))
            .collect();

        let (params, success, evaluations) = levenberg_marquardt_single_start(
            problem,
            &omegas,
            z_measured,
            &weights,
            &bounds,
            DVector::from_vec(start_coord),
            &no_pinned,
            options,
            &evals,
        );
        total_evaluations += evaluations;

        let (params, success, cost, repolish_evals) = in_bounds_result(
            problem, params, success, &omegas, z_measured, &weights, &bounds, options, &evals,
        );
        total_evaluations += repolish_evals;

        let is_better = best
            .as_ref()
            .is_none_or(|(_, _, best_cost)| cost < *best_cost);
        let reliable = looks_reliable(&params, &p0, &bounds, success, cost);
        if is_better {
            best = Some((params, success, cost));
        }
        if reliable {
            break;
        }
    }

    let (final_params, final_success, _) =
        best.expect("candidate_starting_points always returns at least one candidate");

    Ok(build_outcome(
        problem,
        final_params,
        final_success,
        total_evaluations,
        &omegas,
        z_measured,
        &weights,
        &evals,
    ))
}

/// Bring one LM endpoint inside bounds so its cost is comparable between runs.
/// Double-bounded parameters outside their range are clamped, the rest refit with
/// those held at the bound, and the lower-cost of clamped/repolished is returned.
#[allow(clippy::too_many_arguments)] // threading the evaluation counter through
fn in_bounds_result(
    problem: &Problem,
    params: Vec<f64>,
    success: bool,
    omegas: &[f64],
    z_measured: &[Complex64],
    weights: &[f64],
    bounds: &[(f64, f64)],
    options: &FitOptions,
    evals: &Evaluations,
) -> (Vec<f64>, bool, f64, u64) {
    let cost_of = |p: &[f64]| {
        let r = problem.residuals(p, omegas, z_measured, weights, evals);
        0.5 * r.iter().map(|x| x * x).sum::<f64>()
    };
    let clamp = |p: &[f64]| -> Vec<f64> {
        p.iter()
            .zip(bounds)
            .map(|(&v, &(lo, hi))| v.clamp(lo, hi))
            .collect()
    };

    let clamped = clamp(&params);
    let clamped_cost = cost_of(&clamped);
    let pinned: Vec<bool> = params
        .iter()
        .zip(bounds)
        .map(|(&p, &(lo, hi))| hi.is_finite() && (p <= lo || p >= hi))
        .collect();
    if !pinned.iter().any(|&f| f) {
        return (clamped, success, clamped_cost, 0);
    }

    let start_coord: Vec<f64> = clamped
        .iter()
        .zip(bounds)
        .map(|(&p, &b)| to_pso_coord(p, b))
        .collect();
    let (repolished, repolished_success, repolish_evals) = levenberg_marquardt_single_start(
        problem,
        omegas,
        z_measured,
        weights,
        bounds,
        DVector::from_vec(start_coord),
        &pinned,
        options,
        evals,
    );
    let repolished = clamp(&repolished);
    let repolished_cost = cost_of(&repolished);
    if repolished_cost < clamped_cost {
        (
            repolished,
            repolished_success,
            repolished_cost,
            repolish_evals,
        )
    } else {
        (clamped, success, clamped_cost, repolish_evals)
    }
}

/// Growth in a parameter's error from correlation with the others, beyond which
/// the parameter counts as undetermined.
const MAX_ERROR_INFLATION: f64 = 1e8;

/// Floor on singular values of the unit-column Jacobian. Keeps rounding in a null
/// direction from leaking into the errors of parameters outside it.
const SINGULAR_VALUE_FLOOR: f64 = 1e-12;

/// Standard error of each parameter for unit residual variance, the root diagonal
/// of `(J^T J)^-1`. Infinite for parameters that the data does not determine.
fn unit_stderr(columns: &[Vec<f64>]) -> Vec<f64> {
    let m = columns.first().map_or(0, Vec::len);
    let mut j = DMatrix::from_fn(m, columns.len(), |i, k| columns[k][i]);

    // Unit columns make the singular values independent of parameter units
    let norms: Vec<f64> = j.column_iter().map(|c| c.norm()).collect();
    let usable = |norm: f64| norm.is_finite() && norm > 0.0;
    for (mut column, &norm) in j.column_iter_mut().zip(&norms) {
        if usable(norm) {
            column /= norm;
        } else {
            column.fill(0.0);
        }
    }

    let svd = j.svd(false, true);
    let v_t = svd.v_t.expect("right singular vectors were requested");
    norms
        .iter()
        .enumerate()
        .map(|(k, &norm)| {
            let inflation = v_t
                .column(k)
                .iter()
                .zip(svd.singular_values.iter())
                .map(|(v, s)| (v / s.max(SINGULAR_VALUE_FLOOR)).powi(2))
                .sum::<f64>()
                .sqrt();
            if usable(norm) && inflation < MAX_ERROR_INFLATION {
                inflation / norm
            } else {
                f64::INFINITY
            }
        })
        .collect()
}

/// Assemble a `FitOutcome` from free parameter values: cost/chi_square/stderr
/// are always recomputed as the params may not come directly from that solver's
/// own endpoint. Interchangeable arcs are put fastest first.
#[allow(clippy::too_many_arguments)] // threading the evaluation counter through
fn build_outcome(
    problem: &Problem,
    params: Vec<f64>,
    success: bool,
    iterations: u64,
    omegas: &[f64],
    z_measured: &[Complex64],
    weights: &[f64],
    evals: &Evaluations,
) -> FitOutcome {
    // Final safety clamp into physical bounds as methods can produce a slightly
    // out-of-range value.
    let bounds = problem.bounds();
    let params: Vec<f64> = params
        .into_iter()
        .zip(&bounds)
        .map(|(v, &(lo, hi))| v.clamp(lo, hi))
        .collect();

    let cost = {
        let r = problem.residuals(&params, omegas, z_measured, weights, evals);
        0.5 * r.iter().map(|x| x * x).sum::<f64>()
    };
    let chi_square = 2.0 * cost;

    let stderr = {
        let cols = jacobian_columns(problem, &params, omegas, z_measured, weights, evals);
        let m = cols.first().map_or(0, Vec::len);
        let dof = m as f64 - cols.len() as f64;
        if dof <= 0.0 {
            None
        } else {
            let sigma = (chi_square / dof).sqrt();
            let mut full = vec![f64::NAN; problem.values.len()];
            for (&i, unit) in problem.free.iter().zip(unit_stderr(&cols)) {
                // An exact fit has sigma = 0, and 0 * inf is NaN
                full[i] = if unit.is_finite() { unit * sigma } else { unit };
            }
            Some(full)
        }
    };

    let params = problem.expand(&params);
    let order = arcs::fastest_first(
        &circuit::with_param_values(&problem.topology, &params),
        &problem.free,
    );
    let params = apply_permutation(&order, &params);
    let stderr = stderr.map(|se| apply_permutation(&order, &se));
    FitOutcome {
        node: circuit::with_param_values(&problem.topology, &params),
        param_names: circuit::param_names(&problem.topology),
        params,
        success,
        iterations,
        impedance_evals: evals.get(),
        cost,
        chi_square,
        stderr,
    }
}

/// Coordinate PSO actually searches in for one parameter: `log10(p - lo)` for
/// an open-ended (lower-bound-only) parameter e.g. R/C/L/Q, `p` itself
/// (identity) for a double-bounded one (e.g. alpha/gamma).
fn to_pso_coord(p: f64, (lo, hi): (f64, f64)) -> f64 {
    if hi.is_finite() {
        p
    } else {
        (p - lo).max(1e-300).log10()
    }
}

fn from_pso_coord(c: f64, (lo, hi): (f64, f64)) -> f64 {
    if hi.is_finite() {
        c
    } else {
        lo + 10f64.powf(c)
    }
}

/// `argmin::core::CostFunction` adapter for particle swarm optimization.
/// `Param` here is the PSO-coordinate vector (see `to_pso_coord`), converted to
/// physical parameters via `bounds` before evaluating the model.
struct PsoProblem<'a> {
    evals: &'a Evaluations,
    problem: &'a Problem,
    omegas: &'a [f64],
    z_measured: &'a [Complex64],
    weights: &'a [f64],
    bounds: &'a [(f64, f64)],
}

impl CostFunction for PsoProblem<'_> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, coord: &Vec<f64>) -> Result<f64, argmin::core::Error> {
        let p: Vec<f64> = coord
            .iter()
            .zip(self.bounds)
            .map(|(&c, &b)| from_pso_coord(c, b))
            .collect();
        let r = self
            .problem
            .residuals(&p, self.omegas, self.z_measured, self.weights, self.evals);
        Ok(0.5 * r.iter().map(|x| x * x).sum::<f64>())
    }
}

/// Derive a finite search box, in PSO-coordinate space, from each parameter's
/// physical bounds and its current value. PSO requires both endpoints, so for
/// singly-bounded parameters center a wide (8-decade) window on the current
/// value, then convert that window to PSO-coordinate space.
/// Double-bounded parameters just get their native `[lo, hi]` range directly.
fn pso_search_box(bounds: &[(f64, f64)], guess: &[f64]) -> (Vec<f64>, Vec<f64>) {
    bounds
        .iter()
        .zip(guess)
        .map(|(&b @ (lo, hi), &g)| {
            if hi.is_finite() {
                (lo, hi)
            } else {
                let g = g.abs().max(1e-6);
                let window = ((g * 1e-4).max(lo), g * 1e4);
                (to_pso_coord(window.0, b), to_pso_coord(window.1, b))
            }
        })
        .unzip()
}

/// Fit via particle swarm optimization followed by a LM polish.
/// Pass `Some(seed)` for a reproducible run.
pub fn particle_swarm_fit(
    problem: &Problem,
    frequencies: &[f64],
    z_measured: &[Complex64],
    weighting: Weighting,
    num_particles: usize,
    generations: u64,
    seed: Option<u64>,
) -> Result<FitOutcome, FitError> {
    if frequencies.len() != z_measured.len() {
        return Err(FitError::LengthMismatch);
    }
    if frequencies.is_empty() {
        return Err(FitError::EmptyData);
    }
    if problem.n_free() == 0 {
        return Err(FitError::NoFreeParameters);
    }

    let omegas: Vec<f64> = frequencies.iter().map(|f| TAU * f).collect();
    let weights = compute_weights(z_measured, weighting);
    let evals = Evaluations::default();
    let bounds = problem.bounds();
    let guess = problem.start();
    let (lower, upper) = pso_search_box(&bounds, &guess);

    let rng = match seed {
        Some(s) => rand::rngs::StdRng::seed_from_u64(s),
        None => rand::rngs::StdRng::from_os_rng(),
    };
    let pso_problem = PsoProblem {
        evals: &evals,
        problem,
        omegas: &omegas,
        z_measured,
        weights: &weights,
        bounds: &bounds,
    };
    let solver = ParticleSwarm::new((lower, upper), num_particles).with_rng_generator(rng);

    let result = Executor::new(pso_problem, solver)
        .configure(|state| state.max_iters(generations))
        .run()
        .map_err(|e| FitError::SolverError(e.to_string()))?;

    let best_coord = result
        .state
        .get_best_param()
        .map(|particle| particle.position.clone())
        .ok_or_else(|| {
            FitError::SolverError("particle swarm found no best position".to_string())
        })?;
    let best: Vec<f64> = best_coord
        .iter()
        .zip(&bounds)
        .map(|(&c, &b)| from_pso_coord(c, b))
        .collect();
    let pso_evaluations = result.state.get_iter();

    polish_or_fallback(
        problem,
        best,
        pso_evaluations,
        frequencies,
        z_measured,
        weighting,
        &omegas,
        &weights,
        &evals,
    )
}

/// Polish a candidate parameter vector with local unconstrained LM.
#[allow(clippy::too_many_arguments)]
fn polish_or_fallback(
    problem: &Problem,
    candidate: Vec<f64>,
    candidate_iterations: u64,
    frequencies: &[f64],
    z_measured: &[Complex64],
    weighting: Weighting,
    omegas: &[f64],
    weights: &[f64],
    evals: &Evaluations,
) -> Result<FitOutcome, FitError> {
    let candidate_outcome = build_outcome(
        problem,
        candidate.clone(),
        true,
        candidate_iterations,
        omegas,
        z_measured,
        weights,
        evals,
    );

    let polished = levenberg_marquardt_fit(
        &problem.starting_at(&candidate),
        frequencies,
        z_measured,
        weighting,
        &FitOptions::default(),
    )?;
    // the polish counts separately, so fold its sweeps into the search's total
    evals.add(polished.impedance_evals);

    let mut chosen = if polished.cost.is_finite() && polished.cost <= candidate_outcome.cost {
        polished
    } else {
        candidate_outcome
    };
    chosen.impedance_evals = evals.get();
    Ok(chosen)
}

/// Fit via the Nelder-Mead simplex method (derivative-free, local-ish) followed
/// by an LM polish. Cheaper than PSO but might not escape a bad basin.
pub fn nelder_mead_fit(
    problem: &Problem,
    frequencies: &[f64],
    z_measured: &[Complex64],
    weighting: Weighting,
    max_iterations: u64,
) -> Result<FitOutcome, FitError> {
    if frequencies.len() != z_measured.len() {
        return Err(FitError::LengthMismatch);
    }
    if frequencies.is_empty() {
        return Err(FitError::EmptyData);
    }
    if problem.n_free() == 0 {
        return Err(FitError::NoFreeParameters);
    }

    let omegas: Vec<f64> = frequencies.iter().map(|f| TAU * f).collect();
    let weights = compute_weights(z_measured, weighting);
    let evals = Evaluations::default();
    let bounds = problem.bounds();
    let guess = problem.start();
    let guess_coord: Vec<f64> = guess
        .iter()
        .zip(&bounds)
        .map(|(&p, &b)| to_pso_coord(p, b))
        .collect();

    // A simplex needs n+1 vertices for an n-dimensional problem: the guess itself,
    // plus one point per dimension nudged along that axis (10% of its own coordinate
    // magnitude, or a fixed small step if the coordinate is ~0).
    let n = guess_coord.len();
    let mut simplex = vec![guess_coord.clone()];
    for i in 0..n {
        let mut point = guess_coord.clone();
        point[i] += if point[i].abs() > 1e-8 {
            point[i].abs() * 0.1
        } else {
            0.1
        };
        simplex.push(point);
    }

    let pso_problem = PsoProblem {
        evals: &evals,
        problem,
        omegas: &omegas,
        z_measured,
        weights: &weights,
        bounds: &bounds,
    };
    let solver = NelderMead::new(simplex);

    let result = Executor::new(pso_problem, solver)
        .configure(|state| state.max_iters(max_iterations))
        .run()
        .map_err(|e| FitError::SolverError(e.to_string()))?;

    let best_coord =
        result.state.get_best_param().cloned().ok_or_else(|| {
            FitError::SolverError("nelder-mead found no best position".to_string())
        })?;
    let best: Vec<f64> = best_coord
        .iter()
        .zip(&bounds)
        .map(|(&c, &b)| from_pso_coord(c, b))
        .collect();
    let iterations = result.state.get_iter();

    polish_or_fallback(
        problem,
        best,
        iterations,
        frequencies,
        z_measured,
        weighting,
        &omegas,
        &weights,
        &evals,
    )
}

/// Number of independent restarts for `differential_evolution_fit`.
const DE_RESTARTS: usize = 10;

/// Fit via self-adaptive differential evolution followed by LM polish.
/// The DE crate works in `f32`, LM recovers full `f64` precision.
pub fn differential_evolution_fit(
    problem: &Problem,
    frequencies: &[f64],
    z_measured: &[Complex64],
    weighting: Weighting,
    num_evaluations: usize,
) -> Result<FitOutcome, FitError> {
    if frequencies.len() != z_measured.len() {
        return Err(FitError::LengthMismatch);
    }
    if frequencies.is_empty() {
        return Err(FitError::EmptyData);
    }
    if problem.n_free() == 0 {
        return Err(FitError::NoFreeParameters);
    }

    let omegas: Vec<f64> = frequencies.iter().map(|f| TAU * f).collect();
    let weights = compute_weights(z_measured, weighting);
    let evals = Evaluations::default();
    let bounds = problem.bounds();
    let guess = problem.start();
    let (lower, upper) = pso_search_box(&bounds, &guess);
    let coord_bounds: Vec<(f32, f32)> = lower
        .iter()
        .zip(&upper)
        .map(|(&lo, &hi)| (lo as f32, hi as f32))
        .collect();

    // Selection across restarts is done with our own f64 residuals(), not the DE
    // crate's internal f32 cost. A solution with a wildly wrong parameter (e.g. R in
    // a nearly-flat cost direction pushed to an extreme value) can round to the same
    // or lower f32 cost as the true optimum, so we cannot trust the crate's own
    // f32 comparison to pick "best across restarts".
    let mut overall_best: Option<(f64, Vec<f64>)> = None;
    let mut total_evaluations = 0u64;

    for _ in 0..DE_RESTARTS {
        let problem_owned = problem.clone();
        let omegas_owned = omegas.clone();
        let z_owned = z_measured.to_vec();
        let weights_owned = weights.clone();
        let bounds_owned = bounds.clone();
        let evals_de = evals.clone();

        let mut de = self_adaptive_de(coord_bounds.clone(), move |coord: &[f32]| {
            let p: Vec<f64> = coord
                .iter()
                .zip(&bounds_owned)
                .map(|(&c, &b)| from_pso_coord(f64::from(c), b))
                .collect();
            let r = problem_owned.residuals(&p, &omegas_owned, &z_owned, &weights_owned, &evals_de);
            (0.5 * r.iter().map(|x| x * x).sum::<f64>()) as f32
        });

        de.iter().nth(num_evaluations.max(1) - 1);
        total_evaluations += de.num_cost_evaluations() as u64;

        if let Some((_, coord)) = de.best() {
            let p: Vec<f64> = coord
                .iter()
                .zip(&bounds)
                .map(|(&c, &b)| from_pso_coord(f64::from(c), b))
                .collect();
            let r = problem.residuals(&p, &omegas, z_measured, &weights, &evals);
            let cost_f64 = 0.5 * r.iter().map(|x| x * x).sum::<f64>();
            if overall_best
                .as_ref()
                .is_none_or(|(best_cost, _)| cost_f64 < *best_cost)
            {
                overall_best = Some((cost_f64, p));
            }
        }
    }

    let (_, best) = overall_best.ok_or_else(|| {
        FitError::SolverError("differential evolution found no best position".to_string())
    })?;

    polish_or_fallback(
        problem,
        best,
        total_evaluations,
        frequencies,
        z_measured,
        weighting,
        &omegas,
        &weights,
        &evals,
    )
}

/// `argmin::core::CostFunction` + `Anneal` adapter for simulated annealing. Shares
/// `PsoProblem`'s coordinate convention (log-space for open-ended parameters) but
/// needs its own struct since `Anneal::anneal` requires interior-mutable RNG state
/// (`&self`, not `&mut self`).
struct SaProblem<'a> {
    evals: &'a Evaluations,
    problem: &'a Problem,
    omegas: &'a [f64],
    z_measured: &'a [Complex64],
    weights: &'a [f64],
    bounds: &'a [(f64, f64)],
    rng: RefCell<rand::rngs::StdRng>,
}

impl CostFunction for SaProblem<'_> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, coord: &Vec<f64>) -> Result<f64, argmin::core::Error> {
        let p: Vec<f64> = coord
            .iter()
            .zip(self.bounds)
            .map(|(&c, &b)| from_pso_coord(c, b))
            .collect();
        let r = self
            .problem
            .residuals(&p, self.omegas, self.z_measured, self.weights, self.evals);
        Ok(0.5 * r.iter().map(|x| x * x).sum::<f64>())
    }
}

impl Anneal for SaProblem<'_> {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Float = f64;

    /// `extent` is the solver's current temperature (see argmin's SimulatedAnnealing
    /// source: `problem.anneal(&prev_param, self.cur_temp)`), so perturbing uniformly
    /// within `[-extent, extent]` per coordinate naturally shrinks the step size as
    /// the temperature cools -- the standard SA convention.
    fn anneal(&self, param: &Vec<f64>, extent: f64) -> Result<Vec<f64>, argmin::core::Error> {
        let mut rng = self.rng.borrow_mut();
        Ok(param
            .iter()
            .map(|&c| c + rng.random_range(-extent..=extent))
            .collect())
    }
}

/// Fit via simulated annealing followed by an LM polish.
/// `seed`: pass `Some(seed)` for a reproducible run.
#[allow(clippy::too_many_arguments)]
pub fn simulated_annealing_fit(
    problem: &Problem,
    frequencies: &[f64],
    z_measured: &[Complex64],
    weighting: Weighting,
    max_iterations: u64,
    initial_temperature: f64,
    seed: Option<u64>,
) -> Result<FitOutcome, FitError> {
    if frequencies.len() != z_measured.len() {
        return Err(FitError::LengthMismatch);
    }
    if frequencies.is_empty() {
        return Err(FitError::EmptyData);
    }
    if problem.n_free() == 0 {
        return Err(FitError::NoFreeParameters);
    }

    let omegas: Vec<f64> = frequencies.iter().map(|f| TAU * f).collect();
    let weights = compute_weights(z_measured, weighting);
    let evals = Evaluations::default();
    let bounds = problem.bounds();
    let guess = problem.start();
    let guess_coord: Vec<f64> = guess
        .iter()
        .zip(&bounds)
        .map(|(&p, &b)| to_pso_coord(p, b))
        .collect();

    let anneal_rng = match seed {
        Some(s) => rand::rngs::StdRng::seed_from_u64(s),
        None => rand::rngs::StdRng::from_os_rng(),
    };
    let accept_rng = match seed {
        Some(s) => rand::rngs::StdRng::seed_from_u64(s.wrapping_add(1)),
        None => rand::rngs::StdRng::from_os_rng(),
    };
    let sa_problem = SaProblem {
        evals: &evals,
        problem,
        omegas: &omegas,
        z_measured,
        weights: &weights,
        bounds: &bounds,
        rng: RefCell::new(anneal_rng),
    };
    let solver = SimulatedAnnealing::new_with_rng(initial_temperature, accept_rng)
        .map_err(|e| FitError::SolverError(e.to_string()))?;

    let result = Executor::new(sa_problem, solver)
        .configure(|state| state.param(guess_coord).max_iters(max_iterations))
        .run()
        .map_err(|e| FitError::SolverError(e.to_string()))?;

    let best_coord = result.state.get_best_param().cloned().ok_or_else(|| {
        FitError::SolverError("simulated annealing found no best position".to_string())
    })?;
    let best: Vec<f64> = best_coord
        .iter()
        .zip(&bounds)
        .map(|(&c, &b)| from_pso_coord(c, b))
        .collect();
    let iterations = result.state.get_iter();

    polish_or_fallback(
        problem,
        best,
        iterations,
        frequencies,
        z_measured,
        weighting,
        &omegas,
        &weights,
        &evals,
    )
}

/// Fit via basin-hopping: repeated perturbation + LM.
/// `seed`: pass `Some(seed)` for a reproducible run.
#[allow(clippy::too_many_arguments)]
pub fn basin_hopping_fit(
    problem: &Problem,
    frequencies: &[f64],
    z_measured: &[Complex64],
    weighting: Weighting,
    num_hops: u32,
    step_size: f64,
    temperature: f64,
    seed: Option<u64>,
) -> Result<FitOutcome, FitError> {
    if frequencies.len() != z_measured.len() {
        return Err(FitError::LengthMismatch);
    }
    if frequencies.is_empty() {
        return Err(FitError::EmptyData);
    }
    if problem.n_free() == 0 {
        return Err(FitError::NoFreeParameters);
    }

    let mut rng = match seed {
        Some(s) => rand::rngs::StdRng::seed_from_u64(s),
        None => rand::rngs::StdRng::from_os_rng(),
    };
    let bounds = problem.bounds();

    // Step 0: a full local LM fit from the caller's own initial guess, exactly like
    // scipy.optimize.basinhopping's first step.
    let mut current = levenberg_marquardt_fit(
        problem,
        frequencies,
        z_measured,
        weighting,
        &FitOptions::default(),
    )?;
    let mut best = problem.restrict(&current.params);
    let mut best_cost = current.cost;
    let mut total_iterations = current.iterations;

    for _ in 0..num_hops {
        let current_coord: Vec<f64> = problem
            .restrict(&current.params)
            .iter()
            .zip(&bounds)
            .map(|(&p, &b)| to_pso_coord(p, b))
            .collect();
        let proposal_coord: Vec<f64> = current_coord
            .iter()
            .map(|&c| c + rng.random_range(-step_size..=step_size))
            .collect();
        let proposal: Vec<f64> = proposal_coord
            .iter()
            .zip(&bounds)
            .map(|(&c, &b)| from_pso_coord(c, b))
            .collect();

        let candidate = levenberg_marquardt_fit(
            &problem.starting_at(&proposal),
            frequencies,
            z_measured,
            weighting,
            &FitOptions::default(),
        )?;
        total_iterations += candidate.iterations;

        if candidate.cost.is_finite() && candidate.cost < best_cost {
            best = problem.restrict(&candidate.params);
            best_cost = candidate.cost;
        }

        let accept = candidate.cost.is_finite()
            && (candidate.cost < current.cost
                || rng.random::<f64>() < (-(candidate.cost - current.cost) / temperature).exp());
        if accept {
            current = candidate;
        }
    }

    let omegas: Vec<f64> = frequencies.iter().map(|f| TAU * f).collect();
    let weights = compute_weights(z_measured, weighting);
    let evals = Evaluations::default();
    Ok(build_outcome(
        problem,
        best,
        true,
        total_iterations,
        &omegas,
        z_measured,
        &weights,
        &evals,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elements::Element;

    fn r(value: f64) -> Node {
        Node::Element(Element::R { r: value }, None)
    }

    fn cpe(q: f64, alpha: f64) -> Node {
        Node::Element(Element::Cpe { q, alpha }, None)
    }

    fn zarc(r: f64, tau_k: f64, gamma: f64) -> Series {
        vec![Node::Element(Element::Zarc { r, tau_k, gamma }, None)]
    }

    fn synthetic_data(truth: &[Node], frequencies: &[f64]) -> Vec<Complex64> {
        frequencies
            .iter()
            .map(|f| circuit::impedance(truth, TAU * f))
            .collect()
    }

    fn log_spaced_freqs(low: f64, high: f64, n: usize) -> Vec<f64> {
        let log_low = low.ln();
        let log_high = high.ln();
        (0..n)
            .map(|i| (log_low + (log_high - log_low) * i as f64 / (n - 1) as f64).exp())
            .collect()
    }

    #[test]
    fn recovers_single_resistor_from_noise_free_data() {
        let truth = vec![r(100.0)];
        let guess = vec![r(50.0)];
        let freqs = log_spaced_freqs(1.0, 1e5, 20);
        let z = synthetic_data(&truth, &freqs);

        let outcome = levenberg_marquardt_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            &FitOptions::default(),
        )
        .unwrap();

        assert!(outcome.success);
        assert!(
            (outcome.params[0] - 100.0).abs() < 1e-6,
            "params={:?}",
            outcome.params
        );
    }

    #[test]
    fn impedance_evals_counts_jacobian_sweeps_not_just_residual_calls() {
        // A Jacobian is 2 sweeps per parameter, so the count must exceed `iterations`
        // (residual calls) by roughly that factor. Reporting only `iterations` would
        // understate the work by about 10x on a 5-parameter circuit.
        let topology = vec![
            r(20.0),
            Node::Parallel(vec![
                vec![r(200.0)],
                vec![Node::Element(Element::W { aw: 50.0 }, None)],
            ]),
        ];
        let n_params = circuit::param_count(&topology);
        let freqs: Vec<f64> = (0..40)
            .map(|i| 10f64.powf(-1.0 + 0.2 * f64::from(i)))
            .collect();
        let z: Vec<Complex64> = freqs
            .iter()
            .map(|f| circuit::impedance(&topology, TAU * f))
            .collect();

        let start = circuit::with_param_values(&topology, &[5.0, 40.0, 10.0]);
        let outcome = levenberg_marquardt_fit(
            &Problem::new(&start),
            &freqs,
            &z,
            Weighting::Modulus,
            &FitOptions::default(),
        )
        .expect("fit should succeed");

        assert!(outcome.impedance_evals > outcome.iterations);
        // one sweep per residual call, plus 2*n_params per Jacobian
        let per_jacobian = 2 * n_params as u64;
        assert!(
            outcome.impedance_evals >= outcome.iterations * per_jacobian / 2,
            "evaluations={} iterations={}",
            outcome.impedance_evals,
            outcome.iterations
        );
    }

    #[test]
    fn recovers_randles_cell_from_noise_free_synthetic_data() {
        // Rs - p(Rct, W) - Cdl-style Randles cell, mirroring the Python test fixtures.
        let truth = vec![
            r(20.0),
            Node::Parallel(vec![
                vec![r(200.0)],
                vec![Node::Element(Element::W { aw: 50.0 }, None)],
            ]),
            Node::Element(Element::C { c: 1e-5 }, None),
        ];
        let guess = vec![
            r(25.0),
            Node::Parallel(vec![
                vec![r(150.0)],
                vec![Node::Element(Element::W { aw: 65.0 }, None)],
            ]),
            Node::Element(Element::C { c: 1.3e-5 }, None),
        ];
        let freqs = log_spaced_freqs(0.1, 1e5, 50);
        let z = synthetic_data(&truth, &freqs);

        let outcome = levenberg_marquardt_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            &FitOptions::default(),
        )
        .unwrap();

        assert!(outcome.success);
        let expected = circuit::param_values(&truth);
        for (fitted, exp) in outcome.params.iter().zip(&expected) {
            let rel_err = (fitted - exp).abs() / exp.abs();
            assert!(
                rel_err < 1e-3,
                "fitted={:?} expected={:?}",
                outcome.params,
                expected
            );
        }
    }

    #[test]
    fn modulus_weighting_differs_from_unit_weighting_on_multiscale_data() {
        // Two elements whose impedance contributions differ by several orders of
        // magnitude across the sweep -- unweighted LS should be dominated by the
        // low-frequency (large-|Z|) end, giving a different optimum than modulus weighting.
        let truth = vec![r(1.0), cpe(1e-2, 0.7)];
        let guess = vec![r(3.0), cpe(5e-3, 0.5)];
        let freqs = log_spaced_freqs(1.0, 1e6, 40);
        let mut z = synthetic_data(&truth, &freqs);
        // Light deterministic perturbation so the two weightings aren't trivially identical.
        for (i, zi) in z.iter_mut().enumerate() {
            let bump = 1.0 + 0.01 * ((i as f64) * 0.7).sin();
            *zi *= bump;
        }

        let modulus = levenberg_marquardt_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            &FitOptions::default(),
        )
        .unwrap();
        let unit = levenberg_marquardt_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Unit,
            &FitOptions::default(),
        )
        .unwrap();

        let differ = modulus
            .params
            .iter()
            .zip(&unit.params)
            .any(|(a, b)| (a - b).abs() > 1e-6);
        assert!(
            differ,
            "modulus={:?} unit={:?}",
            modulus.params, unit.params
        );
    }

    #[test]
    fn respects_bounds_and_never_returns_out_of_range_values() {
        // Adversarial guess/data pulling a Zarc gamma toward/past the [0,1] boundary.
        let truth = zarc(50.0, 0.2, 0.95);
        let guess = zarc(10.0, 0.05, 0.3);
        let freqs = log_spaced_freqs(1.0, 1e6, 30);
        let z = synthetic_data(&truth, &freqs);

        let outcome = levenberg_marquardt_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            &FitOptions::default(),
        )
        .unwrap();

        let bounds = circuit::param_bounds(&guess);
        for (&value, &(lo, hi)) in outcome.params.iter().zip(&bounds) {
            assert!(
                value >= lo && value <= hi,
                "value {value} outside [{lo}, {hi}]"
            );
        }
    }

    #[test]
    fn particle_swarm_converges_on_a_hard_multi_branch_topology() {
        // Two correlated R//CPE branches plus a series inductor, fit from a rough
        // initial guess. A multi-modal landscape that needs a global optimiser to
        // solve. For PSO it is possible but dependends heavily on the seed.
        let truth = vec![
            Node::Element(Element::L { l: 1e-7 }, None),
            r(0.05),
            Node::Parallel(vec![vec![r(0.02)], vec![cpe(0.5, 0.85)]]),
            Node::Parallel(vec![vec![r(0.08)], vec![cpe(0.05, 0.7)]]),
        ];
        let guess = vec![
            Node::Element(Element::L { l: 1e-8 }, None),
            r(0.03),
            Node::Parallel(vec![vec![r(0.01)], vec![cpe(1.0, 1.0)]]),
            Node::Parallel(vec![vec![r(0.05)], vec![cpe(1.0, 1.0)]]),
        ];
        let freqs = log_spaced_freqs(1e-1, 1e5, 40);
        let z = synthetic_data(&truth, &freqs);

        let pso = particle_swarm_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            200,
            1000,
            Some(1729),
        )
        .unwrap();

        assert!(pso.success);
        // R//CPE branches are notoriously non-identifiable, so this doesn't demand
        // recovering the exact parameters, just a good fit
        assert!(
            pso.cost < 5e-3,
            "pso.cost={} too high, params={:?}",
            pso.cost,
            pso.params
        );
    }

    /// Same Randles-cell scenario as `recovers_randles_cell_from_noise_free_synthetic_data`,
    /// reused across the new solvers below so each test is just "does this method
    /// actually converge on a moderately hard, realistic topology".
    fn randles_case() -> (Series, Series, Vec<f64>, Vec<Complex64>) {
        let truth = vec![
            r(20.0),
            Node::Parallel(vec![
                vec![r(200.0)],
                vec![Node::Element(Element::W { aw: 50.0 }, None)],
            ]),
            Node::Element(Element::C { c: 1e-5 }, None),
        ];
        let guess = vec![
            r(25.0),
            Node::Parallel(vec![
                vec![r(150.0)],
                vec![Node::Element(Element::W { aw: 65.0 }, None)],
            ]),
            Node::Element(Element::C { c: 1.3e-5 }, None),
        ];
        let freqs = log_spaced_freqs(0.1, 1e5, 50);
        let z = synthetic_data(&truth, &freqs);
        (truth, guess, freqs, z)
    }

    /// Checks impedance-space agreement. R1 turns out to sit in a nearly-flat
    /// cost direction across this frequency range specifically --
    /// R0/W/C all converge tightly for every method here, but a global search can
    /// occasionally drift R1 to an extreme value while still reproducing
    /// the impedance curve well, since 1/R1 -> 0 just means that branch degenerates
    /// toward the Warburg element alone. Does not mean a bad fit.
    fn assert_recovers_randles(freqs: &[f64], z_measured: &[Complex64], outcome: &FitOutcome) {
        assert!(outcome.success);
        for (&f, &z) in freqs.iter().zip(z_measured) {
            let model = circuit::impedance(&outcome.node, TAU * f);
            let rel_err = (model - z).norm() / z.norm();
            assert!(
                rel_err < 1e-2,
                "f={f} model={model:?} measured={z:?} params={:?}",
                outcome.params
            );
        }
    }

    #[test]
    fn nelder_mead_recovers_randles_cell() {
        let (_truth, guess, freqs, z) = randles_case();
        let outcome =
            nelder_mead_fit(&Problem::new(&guess), &freqs, &z, Weighting::Modulus, 2000).unwrap();
        assert_recovers_randles(&freqs, &z, &outcome);
    }

    #[test]
    fn differential_evolution_recovers_randles_cell() {
        let (_truth, guess, freqs, z) = randles_case();
        let outcome = differential_evolution_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            20_000,
        )
        .unwrap();
        assert_recovers_randles(&freqs, &z, &outcome);
    }

    #[test]
    fn simulated_annealing_recovers_randles_cell() {
        let (_truth, guess, freqs, z) = randles_case();
        let outcome = simulated_annealing_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            5000,
            2.0,
            Some(1729),
        )
        .unwrap();
        assert_recovers_randles(&freqs, &z, &outcome);
    }

    #[test]
    fn basin_hopping_recovers_randles_cell() {
        let (_truth, guess, freqs, z) = randles_case();
        let outcome = basin_hopping_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            20,
            1.0,
            1.0,
            Some(1729),
        )
        .unwrap();
        assert_recovers_randles(&freqs, &z, &outcome);
    }

    #[test]
    fn new_solvers_reject_mismatched_or_empty_input() {
        let topo = vec![r(100.0)];
        let freqs = vec![1.0, 2.0];
        let z = vec![Complex64::new(1.0, 0.0)];
        assert!(matches!(
            nelder_mead_fit(&Problem::new(&topo), &freqs, &z, Weighting::Unit, 100),
            Err(FitError::LengthMismatch)
        ));
        assert!(matches!(
            differential_evolution_fit(&Problem::new(&topo), &freqs, &z, Weighting::Unit, 100),
            Err(FitError::LengthMismatch)
        ));
        assert!(matches!(
            simulated_annealing_fit(
                &Problem::new(&topo),
                &freqs,
                &z,
                Weighting::Unit,
                100,
                1.0,
                Some(1)
            ),
            Err(FitError::LengthMismatch)
        ));
        assert!(matches!(
            basin_hopping_fit(
                &Problem::new(&topo),
                &freqs,
                &z,
                Weighting::Unit,
                5,
                1.0,
                1.0,
                Some(1)
            ),
            Err(FitError::LengthMismatch)
        ));
    }

    #[test]
    fn fixed_parameter_at_truth_recovers_the_rest() {
        let (truth, guess, freqs, z) = randles_case();
        let mut start = circuit::param_values(&guess);
        start[0] = 20.0;
        let problem = Problem::with_fixed(&circuit::with_param_values(&guess, &start), &[0]);
        let outcome = levenberg_marquardt_fit(
            &problem,
            &freqs,
            &z,
            Weighting::Modulus,
            &FitOptions::default(),
        )
        .unwrap();

        assert_eq!(outcome.params[0], 20.0);
        for (&fitted, &expected) in outcome.params.iter().zip(&circuit::param_values(&truth)) {
            assert!(
                ((fitted - expected) / expected).abs() < 1e-4,
                "params={:?}",
                outcome.params
            );
        }
        let stderr = outcome.stderr.unwrap();
        assert!(stderr[0].is_nan());
        assert!(stderr[1..].iter().all(|e| e.is_finite()));
    }

    #[test]
    fn every_solver_holds_a_fixed_parameter() {
        let (_truth, guess, freqs, z) = randles_case();
        let mut start = circuit::param_values(&guess);
        start[0] = 30.0;
        let problem = Problem::with_fixed(&circuit::with_param_values(&guess, &start), &[0]);
        let w = Weighting::Modulus;
        let outcomes = [
            levenberg_marquardt_fit(&problem, &freqs, &z, w, &FitOptions::default()),
            particle_swarm_fit(&problem, &freqs, &z, w, 50, 50, Some(1)),
            nelder_mead_fit(&problem, &freqs, &z, w, 500),
            differential_evolution_fit(&problem, &freqs, &z, w, 2000),
            simulated_annealing_fit(&problem, &freqs, &z, w, 500, 2.0, Some(1)),
            basin_hopping_fit(&problem, &freqs, &z, w, 3, 1.0, 1.0, Some(1)),
        ];
        for outcome in outcomes {
            let outcome = outcome.unwrap();
            assert_eq!(outcome.params[0], 30.0);
            assert_eq!(circuit::param_values(&outcome.node)[0], 30.0);
            assert!(outcome.cost.is_finite());
        }
    }

    #[test]
    fn all_parameters_fixed_is_rejected() {
        let (_truth, guess, freqs, z) = randles_case();
        let problem = Problem::with_fixed(&guess, &[0, 1, 2, 3]);
        assert!(matches!(
            levenberg_marquardt_fit(
                &problem,
                &freqs,
                &z,
                Weighting::Unit,
                &FitOptions::default()
            ),
            Err(FitError::NoFreeParameters)
        ));
    }

    #[test]
    fn converges_cleanly_when_initial_guess_sits_exactly_on_a_bound() {
        // LM should still convertge when initial guess is exactly on a bound.
        // Regression test, as a CPE alpha starting at 1.0 used to break the fit
        // due to a particular bound clamping method.
        let truth = Node::Element(
            Element::Cpe {
                q: 1e-2,
                alpha: 0.85,
            },
            None,
        );
        let guess = Node::Element(Element::Cpe { q: 1.0, alpha: 1.0 }, None);
        let freqs = log_spaced_freqs(1.0, 1e5, 30);
        let z = synthetic_data(&[truth], &freqs);

        let outcome = levenberg_marquardt_fit(
            &Problem::new(&[guess]),
            &freqs,
            &z,
            Weighting::Modulus,
            &FitOptions::default(),
        )
        .unwrap();

        assert!(outcome.success);
        assert!(
            (outcome.params[1] - 0.85).abs() < 1e-2,
            "alpha should not be pinned to a boundary: params={:?}",
            outcome.params
        );
        let bounds =
            circuit::param_bounds(&[Node::Element(Element::Cpe { q: 1.0, alpha: 1.0 }, None)]);
        for (&v, &(lo, hi)) in outcome.params.iter().zip(&bounds) {
            assert!(
                v > lo && v < hi,
                "param {v} not strictly inside ({lo}, {hi})"
            );
        }
    }

    #[test]
    fn out_of_bounds_run_does_not_beat_an_in_bounds_one() {
        // Real flow-battery spectrum and its ML guess. One start converges with
        // CPE1.alpha < 0 at a slightly lower unclamped cost than the in-bounds optimum;
        // clamping that alpha to 0 used to give cost ~1.4 instead of ~0.012.
        let freqs: [f64; 33] = [
            10001.0,
            6830.00048828125,
            4664.00048828125,
            3184.999755859375,
            2173.825439453125,
            1484.5164794921875,
            1013.9867553710938,
            694.3056030273438,
            473.05364990234375,
            323.03155517578125,
            220.4556884765625,
            150.6437530517578,
            102.86923217773438,
            70.22637176513672,
            47.94448471069336,
            32.75461196899414,
            22.351741790771484,
            15.266704559326172,
            10.426156044006348,
            7.1176323890686035,
            4.861503601074219,
            3.320164918899536,
            2.267770290374756,
            1.5483237504959106,
            1.0570510625839233,
            0.7217749953269958,
            0.4936009645462036,
            0.33760443329811096,
            0.23050233721733093,
            0.15599653124809265,
            0.10710209608078003,
            0.07217749953269958,
            0.04889443516731262,
        ];
        let re: [f64; 33] = [
            0.0863666906952858,
            0.09199195355176926,
            0.0990152508020401,
            0.107029490172863,
            0.1164800375699997,
            0.12753964960575104,
            0.14043661952018738,
            0.15481404960155487,
            0.17050641775131226,
            0.18581852316856384,
            0.19949419796466827,
            0.21019701659679413,
            0.21781191229820251,
            0.2222135215997696,
            0.2244926244020462,
            0.22541706264019012,
            0.22580932080745697,
            0.22568179666996002,
            0.2261979579925537,
            0.2248728722333908,
            0.22467122972011566,
            0.22442176938056946,
            0.22381362318992615,
            0.22281959652900696,
            0.22293490171432495,
            0.2232980877161026,
            0.22309762239456177,
            0.2224569469690323,
            0.22119340300559998,
            0.21992772817611694,
            0.21817173063755035,
            0.21702422201633453,
            0.21935082972049713,
        ];
        let im: [f64; 33] = [
            -0.026679527014493942,
            -0.027410825714468956,
            -0.03165239095687866,
            -0.03609868511557579,
            -0.04073849320411682,
            -0.045259878039360046,
            -0.04916021227836609,
            -0.0515509657561779,
            -0.05153527110815048,
            -0.04865412041544914,
            -0.043123647570610046,
            -0.035756610333919525,
            -0.027746370062232018,
            -0.02056850492954254,
            -0.014725793153047562,
            -0.010378963313996792,
            -0.007203212473541498,
            -0.0050815073773264885,
            -0.0039666397497057915,
            -0.002706887200474739,
            -0.002072566421702504,
            -0.0013590704184025526,
            -0.0015714192995801568,
            -0.0007453903090208769,
            -0.0003136723826173693,
            -0.00086463603656739,
            -0.0019562148954719305,
            -0.003543640486896038,
            -0.005345718469470739,
            -0.007769303862005472,
            -0.010690219700336456,
            -0.014855200424790382,
            -0.018751952797174454,
        ];
        let z: Vec<Complex64> = re
            .iter()
            .zip(&im)
            .map(|(&a, &b)| Complex64::new(a, b))
            .collect();
        let guess = vec![
            Node::Element(
                Element::L {
                    l: 2.784_351_670_652_513_6e-8,
                },
                None,
            ),
            r(0.066_196_651_884_292_7),
            Node::Parallel(vec![
                vec![r(0.085_652_012_353_663_47)],
                vec![cpe(0.038_889_908_973_658_89, 0.625_534_025_858_915_7)],
            ]),
            Node::Parallel(vec![
                vec![r(0.047_380_437_461_164_5)],
                vec![cpe(0.166_016_896_420_181_97, 0.804_535_521_838_677_4)],
            ]),
        ];

        let outcome = levenberg_marquardt_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            &FitOptions::default(),
        )
        .unwrap();

        assert!(
            outcome.cost < 0.012,
            "cost={} params={:?}",
            outcome.cost,
            outcome.params
        );
    }

    #[test]
    fn returns_success_false_but_still_usable_when_max_iterations_too_small() {
        let truth = vec![
            r(20.0),
            Node::Parallel(vec![
                vec![r(200.0)],
                vec![Node::Element(Element::W { aw: 50.0 }, None)],
            ]),
        ];
        let guess = vec![
            r(80.0),
            Node::Parallel(vec![
                vec![r(20.0)],
                vec![Node::Element(Element::W { aw: 5.0 }, None)],
            ]),
        ];
        let freqs = log_spaced_freqs(0.1, 1e5, 40);
        let z = synthetic_data(&truth, &freqs);

        let options = FitOptions {
            max_iterations: 1,
            ..FitOptions::default()
        };
        let outcome = levenberg_marquardt_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            &options,
        )
        .unwrap();

        for &v in &outcome.params {
            assert!(v.is_finite());
        }
        assert_eq!(outcome.params.len(), 3);
    }

    #[test]
    fn unit_stderr_matches_inverse_of_normal_matrix() {
        let columns = vec![
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1e6, -1e6, 2e6, 0.0],
            vec![0.0, 1e-6, 1e-6, -3e-6],
        ];
        let j = DMatrix::from_fn(4, 3, |i, k| columns[k][i]);
        let inverse = (j.transpose() * &j).try_inverse().unwrap();

        for (k, got) in unit_stderr(&columns).into_iter().enumerate() {
            let expected = inverse[(k, k)].sqrt();
            assert!(
                ((got - expected) / expected).abs() < 1e-9,
                "parameter {k}: {got} vs {expected}"
            );
        }
    }

    #[test]
    fn unit_stderr_is_infinite_only_for_undetermined_parameters() {
        let well_determined = vec![1.0, 1.0, 1.0, 1.0];
        let shared = vec![1.0, -2.0, 3.0, 5.0];
        let expected = unit_stderr(&[well_determined.clone(), shared.clone()])[0];

        let doubled = shared.iter().map(|v| 2.0 * v).collect();
        let no_effect = vec![0.0; 4];
        let not_finite = vec![f64::NAN; 4];
        for undetermined in [
            vec![shared.clone(), doubled],
            vec![shared.clone(), no_effect],
            vec![shared.clone(), not_finite],
        ] {
            let mut columns = vec![well_determined.clone()];
            columns.extend(undetermined);
            let got = unit_stderr(&columns);
            assert!((got[0] - expected).abs() < 1e-9, "{got:?}");
            assert_eq!(got[2], f64::INFINITY, "{got:?}");
        }
    }

    #[test]
    fn no_stderr_without_spare_degrees_of_freedom() {
        // 5 parameters, 4 residuals
        let truth = vec![r(10.0), r(20.0), r(30.0), r(40.0), r(50.0)];
        let guess = vec![r(11.0), r(21.0), r(31.0), r(41.0), r(51.0)];
        let freqs = vec![1.0, 10.0];
        let z = synthetic_data(&truth, &freqs);

        let outcome = levenberg_marquardt_fit(
            &Problem::new(&guess),
            &freqs,
            &z,
            Weighting::Modulus,
            &FitOptions::default(),
        )
        .unwrap();

        assert!(outcome.stderr.is_none());
        assert_eq!(outcome.params.len(), 5);
    }

    #[test]
    fn rejects_mismatched_or_empty_input() {
        let topo = vec![r(100.0)];
        assert!(matches!(
            levenberg_marquardt_fit(
                &Problem::new(&topo),
                &[1.0, 2.0],
                &[Complex64::new(1.0, 0.0)],
                Weighting::Unit,
                &FitOptions::default()
            ),
            Err(FitError::LengthMismatch)
        ));
        assert!(matches!(
            levenberg_marquardt_fit(
                &Problem::new(&topo),
                &[],
                &[],
                Weighting::Unit,
                &FitOptions::default()
            ),
            Err(FitError::EmptyData)
        ));
    }

    /// Check fasteis finite-difference Jacobian against the levenberg-marquardt
    /// crate's own (much slower, debug-oriented) numerical differentiation helper.
    #[test]
    fn jacobian_matches_crate_numerical_differentiation() {
        // Use only simple elements (R/L) so this is a check of
        // jacobian_columns/DMatrix-assembly mechanics.
        let topology = vec![
            r(20.0),
            Node::Parallel(vec![
                vec![r(200.0)],
                vec![Node::Element(Element::L { l: 0.05 }, None)],
            ]),
        ];
        let freqs = log_spaced_freqs(1.0, 1e5, 15);
        let omegas: Vec<f64> = freqs.iter().map(|f| TAU * f).collect();
        let z_measured: Vec<Complex64> = freqs
            .iter()
            .map(|f| circuit::impedance(&topology, TAU * f))
            .collect();
        let weights = compute_weights(&z_measured, Weighting::Modulus);
        let bounds = circuit::param_bounds(&topology);
        let p0 = circuit::param_values(&topology);
        let coord = DVector::from_vec(
            p0.iter()
                .zip(&bounds)
                .map(|(&p, &b)| to_pso_coord(p, b))
                .collect(),
        );
        let pinned = vec![false; p0.len()];

        let evals = Evaluations::default();
        let fit_problem = Problem::new(&topology);
        let mut problem = LmProblem {
            evals: &evals,
            problem: &fit_problem,
            omegas,
            z_measured: &z_measured,
            weights,
            bounds,
            coord,
            pinned,
        };

        let ours = problem.jacobian().unwrap();
        let numerical = levenberg_marquardt::differentiate_numerically(&mut problem).unwrap();

        let max_rel_err = ours
            .iter()
            .zip(numerical.iter())
            .map(|(a, b)| (a - b).abs() / b.abs().max(1e-8))
            .fold(0.0, f64::max);
        assert!(
            max_rel_err < 1e-4,
            "max_rel_err={max_rel_err} ours={ours:?} numerical={numerical:?}"
        );
    }
}
