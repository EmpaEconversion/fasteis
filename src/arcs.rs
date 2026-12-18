// Copyright © 2026, Empa.
use crate::circuit::Node;
use crate::elements::Element;

/// A relaxation arc: `(R,C)`, `(R,Cpe)`, `K` or `Zarc`.
struct Arc {
    /// Only arcs of the same kind have interchangeable parameters.
    kind: &'static str,
    tau: f64,
    /// Parameter indices (R first then C or CPE).
    slots: Vec<usize>,
}

/// Permutation putting interchangeable arcs fastest first.
///
/// Entry `i` is the index of the value that moves to parameter `i`. Arcs are
/// interchangeable when they are the same kind and in series with each other.
/// Arcs with a parameter outside `free` stay in place.
pub fn fastest_first(series: &[Node], free: &[usize]) -> Vec<usize> {
    let mut permutation = Vec::new();
    sort_series(series, free, &mut permutation);
    permutation
}

/// Appends the entries for `series` to `permutation`, whose length is the index
/// of the next parameter.
fn sort_series(series: &[Node], free: &[usize], permutation: &mut Vec<usize>) {
    let mut arcs: Vec<Arc> = Vec::new();
    for node in series {
        let start = permutation.len();
        arcs.extend(as_arc(node, start));
        match node {
            Node::Element(e, _) => permutation.extend(start..start + e.param_names().len()),
            Node::Parallel(branches) => {
                for branch in branches {
                    sort_series(branch, free, permutation);
                }
            }
        }
    }
    arcs.retain(|arc| arc.slots.iter().all(|i| free.contains(i)));

    for kind in ["RC", "RCpe", "K", "Zarc"] {
        let written: Vec<&Arc> = arcs.iter().filter(|arc| arc.kind == kind).collect();
        let mut sorted = written.clone();
        sorted.sort_by(|a, b| a.tau.total_cmp(&b.tau));
        for (to, from) in written.iter().zip(&sorted) {
            for (&to, &from) in to.slots.iter().zip(&from.slots) {
                permutation[to] = from;
            }
        }
    }
}

/// `node` as an arc whose first parameter has index `start`.
fn as_arc(node: &Node, start: usize) -> Option<Arc> {
    match node {
        Node::Element(Element::K { tau_k, .. }, _) => Some(Arc {
            kind: "K",
            tau: *tau_k,
            slots: vec![start, start + 1],
        }),
        Node::Element(Element::Zarc { tau_k, .. }, _) => Some(Arc {
            kind: "Zarc",
            tau: *tau_k,
            slots: vec![start, start + 1, start + 2],
        }),
        Node::Element(..) => None,
        Node::Parallel(branches) => {
            let [a, b] = branches.as_slice() else {
                return None;
            };
            let ([Node::Element(a, _)], [Node::Element(b, _)]) = (a.as_slice(), b.as_slice())
            else {
                return None;
            };
            match (a, b) {
                (Element::R { r }, shunt) => pair(*r, start, shunt, start + 1),
                (shunt, Element::R { r }) => {
                    pair(*r, start + shunt.param_names().len(), shunt, start)
                }
                _ => None,
            }
        }
    }
}

/// Arc of a resistance and the element in parallel with it.
fn pair(r: f64, r_slot: usize, shunt: &Element, shunt_slot: usize) -> Option<Arc> {
    match *shunt {
        Element::C { c } => Some(Arc {
            kind: "RC",
            tau: r * c,
            slots: vec![r_slot, shunt_slot],
        }),
        Element::Cpe { q, alpha } => Some(Arc {
            kind: "RCpe",
            tau: (r * q).powf(1.0 / alpha),
            slots: vec![r_slot, shunt_slot, shunt_slot + 1],
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{impedance, param_count, parse, with_param_values};
    use crate::models::apply_permutation;

    /// Values after sorting, checking that the impedance does not change.
    fn sorted(circuit: &str, values: &[f64], fixed: &[usize]) -> Vec<f64> {
        let series = with_param_values(&parse(circuit).unwrap(), values);
        let free: Vec<usize> = (0..param_count(&series))
            .filter(|i| !fixed.contains(i))
            .collect();
        let out = apply_permutation(&fastest_first(&series, &free), values);
        let moved = with_param_values(&series, &out);
        for omega in [1e-2, 1.0, 1e2, 1e4] {
            let (before, after) = (impedance(&series, omega), impedance(&moved, omega));
            assert!(
                (before - after).norm() < 1e-9 * before.norm(),
                "{circuit}: {before} != {after}"
            );
        }
        out
    }

    #[test]
    fn slow_arcs_move_last() {
        for (circuit, values, expected) in [
            (
                "R0-(R1,C1)-(R2,C2)-(R3,C3)",
                vec![5.0, 10.0, 1.0, 20.0, 1e-5, 30.0, 1e-3],
                vec![5.0, 20.0, 1e-5, 30.0, 1e-3, 10.0, 1.0],
            ),
            (
                "R0-(R1,CPE1)-(R2,CPE2)",
                vec![5.0, 10.0, 1e-2, 0.8, 20.0, 1e-5, 0.9],
                vec![5.0, 20.0, 1e-5, 0.9, 10.0, 1e-2, 0.8],
            ),
            ("K1-K2", vec![1.0, 2.0, 3.0, 0.1], vec![3.0, 0.1, 1.0, 2.0]),
            (
                "Zarc1-Zarc2",
                vec![1.0, 2.0, 0.8, 3.0, 0.1, 0.9],
                vec![3.0, 0.1, 0.9, 1.0, 2.0, 0.8],
            ),
        ] {
            assert_eq!(sorted(circuit, &values, &[]), expected, "{circuit}");
            assert_eq!(sorted(circuit, &expected, &[]), expected, "{circuit}");
        }
    }

    #[test]
    fn cpe_arcs_sort_by_time_constant_not_by_rq() {
        // tau = 1e-4 for the first and 1e-3 for the second, but R*Q is larger for the first
        let values = [1.0, 1e-2, 0.5, 1.0, 1e-3, 1.0];
        assert_eq!(sorted("(R1,CPE1)-(R2,CPE2)", &values, &[]), values);
    }

    #[test]
    fn values_follow_the_way_each_arc_is_written() {
        assert_eq!(
            sorted(
                "(R1,CPE1)-(CPE2,R2)",
                &[10.0, 1e-2, 0.8, 1e-5, 0.9, 20.0],
                &[]
            ),
            vec![20.0, 1e-5, 0.9, 1e-2, 0.8, 10.0]
        );
    }

    #[test]
    fn arcs_inside_a_branch_are_sorted() {
        assert_eq!(
            sorted(
                "(C0,R0-(R1,C1)-(R2,C2))",
                &[1e-6, 5.0, 10.0, 1.0, 20.0, 1e-3],
                &[]
            ),
            vec![1e-6, 5.0, 20.0, 1e-3, 10.0, 1.0]
        );
    }

    #[test]
    fn arcs_that_are_not_interchangeable_keep_their_order() {
        for (circuit, values) in [
            (
                "(R1,CPE1)-(R2-W2,CPE2)",
                vec![10.0, 1.0, 0.8, 20.0, 3.0, 1e-6, 0.9],
            ),
            ("(R1,C1)-(R2,CPE2)", vec![10.0, 1.0, 20.0, 1e-6, 0.9]),
            ("(C1,R1-(R2,C2))", vec![1.0, 10.0, 20.0, 1e-6]),
        ] {
            assert_eq!(sorted(circuit, &values, &[]), values, "{circuit}");
        }
    }

    #[test]
    fn arcs_with_a_fixed_parameter_stay_in_place() {
        let values = [1.0, 3.0, 1.0, 2.0, 1.0, 1.0];
        assert_eq!(
            sorted("(R1,C1)-(R2,C2)-(R3,C3)", &values, &[2]),
            vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0]
        );
    }
}
