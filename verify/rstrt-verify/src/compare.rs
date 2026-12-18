//! Comparing actual TensorRT outputs against ONNX Runtime groundtruth.

use crate::dataset::Case;

const CHANNEL_CLASS: usize = 0;
const CHANNEL_CONF: usize = 1;
const CHANNEL_MARGIN: usize = 2;

const EXPECTED_CHANNELS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompareConfig {
    pub atol: f32,
    pub margin_eps: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViolationKind {
    LengthMismatch,
    NonFinite,
    InvalidClass,
    ConfidenceDiff,
    HighMarginMismatch,
}

impl ViolationKind {
    pub fn label(self) -> &'static str {
        match self {
            ViolationKind::LengthMismatch => "length_mismatch",
            ViolationKind::NonFinite => "non_finite",
            ViolationKind::InvalidClass => "invalid_class",
            ViolationKind::ConfidenceDiff => "confidence_diff",
            ViolationKind::HighMarginMismatch => "high_margin_mismatch",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ViolationDetail {
    pub case_id: u32,
    pub b: usize,
    pub t: usize,
    pub channel: usize,
    pub expected: f32,
    pub actual: f32,
    pub margin: Option<f32>,
    pub kind: ViolationKind,
}

#[derive(Debug, Clone, Default)]
pub struct CaseStats {
    pub max_abs_conf_diff: f32,
    pub positions: usize,
    pub argmax_mismatches: usize,
    pub near_tie_allowed: usize,
    pub mismatch_margin_min: Option<f32>,
    pub mismatch_margin_max: Option<f32>,
    pub violations: usize,
    pub conf_violations: usize,
    pub invalid_values: usize,
    pub details: Vec<ViolationDetail>,
}

impl CaseStats {
    fn push(&mut self, detail: ViolationDetail) {
        self.violations += 1;
        match detail.kind {
            ViolationKind::ConfidenceDiff => self.conf_violations += 1,
            ViolationKind::LengthMismatch
            | ViolationKind::NonFinite
            | ViolationKind::InvalidClass => self.invalid_values += 1,
            ViolationKind::HighMarginMismatch => {}
        }
        self.details.push(detail);
    }

    pub fn merge(&mut self, other: &CaseStats) {
        self.max_abs_conf_diff = self.max_abs_conf_diff.max(other.max_abs_conf_diff);
        self.positions += other.positions;
        self.argmax_mismatches += other.argmax_mismatches;
        self.near_tie_allowed += other.near_tie_allowed;
        self.mismatch_margin_min = min_opt(self.mismatch_margin_min, other.mismatch_margin_min);
        self.mismatch_margin_max = max_opt(self.mismatch_margin_max, other.mismatch_margin_max);
        self.violations += other.violations;
        self.conf_violations += other.conf_violations;
        self.invalid_values += other.invalid_values;
        self.details.extend(other.details.iter().cloned());
    }
}

#[derive(Debug, Clone, Default)]
pub struct CrossThreadStats {
    pub max_abs_conf_diff: f32,
    pub positions: usize,
    pub class_mismatches: usize,
    pub near_tie_allowed: usize,
    pub high_margin_mismatches: usize,
    pub violations: usize,
    pub details: Vec<ViolationDetail>,
}

pub fn compare_case(case: &Case, actual_probs: &[f32], cfg: &CompareConfig) -> CaseStats {
    compare_probs(case, &case.ref_probs, actual_probs, cfg)
}

/// Compare thread 0's output (`base_probs`) against another thread's output
/// (`other_probs`) for one case. Near-tie classification uses the dataset's
/// `ref_margin`.
pub fn compare_cross_thread(
    case: &Case,
    base_probs: &[f32],
    other_probs: &[f32],
    cfg: &CompareConfig,
) -> CrossThreadStats {
    let stats = compare_probs(case, base_probs, other_probs, cfg);
    CrossThreadStats {
        max_abs_conf_diff: stats.max_abs_conf_diff,
        positions: stats.positions,
        class_mismatches: stats.argmax_mismatches,
        near_tie_allowed: stats.near_tie_allowed,
        high_margin_mismatches: stats.argmax_mismatches - stats.near_tie_allowed,
        violations: stats.violations,
        details: stats.details,
    }
}

fn valid_class(value: f32) -> bool {
    value.is_finite() && value == value.trunc() && (0.0..=4.0).contains(&value)
}

fn compare_probs(
    case: &Case,
    expected_probs: &[f32],
    actual_probs: &[f32],
    cfg: &CompareConfig,
) -> CaseStats {
    let mut stats = CaseStats::default();

    let b_dim = case.lengths.len();
    let t_dim = if b_dim == 0 {
        0
    } else {
        case.ref_margin.len() / b_dim
    };
    let bt = b_dim.checked_mul(t_dim);
    let needed = bt.and_then(|n| n.checked_mul(EXPECTED_CHANNELS));
    let shape_ok = b_dim > 0
        && t_dim > 0
        && case.ref_margin.len() % b_dim == 0
        && bt == Some(case.ref_margin.len())
        && needed.is_some_and(|n| {
            n == case.ref_probs.len() && n == expected_probs.len() && n == actual_probs.len()
        });
    if !shape_ok {
        stats.push(ViolationDetail {
            case_id: case.id,
            b: 0,
            t: 0,
            channel: 0,
            expected: needed.unwrap_or(0) as f32,
            actual: actual_probs.len() as f32,
            margin: None,
            kind: ViolationKind::LengthMismatch,
        });
        return stats;
    }
    stats.positions = bt.unwrap_or(0);

    for b in 0..b_dim {
        for t in 0..t_dim {
            let pos = b * t_dim + t;
            let base = pos * EXPECTED_CHANNELS;

            let ref_class = expected_probs[base];
            let ref_conf = expected_probs[base + 1];
            let act_class = actual_probs[base];
            let act_conf = actual_probs[base + 1];
            let margin = case.ref_margin[pos];

            let ref_class_valid = if !ref_class.is_finite() {
                stats.push(ViolationDetail {
                    case_id: case.id,
                    b,
                    t,
                    channel: CHANNEL_CLASS,
                    expected: ref_class,
                    actual: act_class,
                    margin: Some(margin),
                    kind: ViolationKind::NonFinite,
                });
                false
            } else if !valid_class(ref_class) {
                stats.push(ViolationDetail {
                    case_id: case.id,
                    b,
                    t,
                    channel: CHANNEL_CLASS,
                    expected: ref_class,
                    actual: act_class,
                    margin: Some(margin),
                    kind: ViolationKind::InvalidClass,
                });
                false
            } else {
                true
            };

            let ref_conf_valid = if !ref_conf.is_finite() {
                stats.push(ViolationDetail {
                    case_id: case.id,
                    b,
                    t,
                    channel: CHANNEL_CONF,
                    expected: ref_conf,
                    actual: act_conf,
                    margin: Some(margin),
                    kind: ViolationKind::NonFinite,
                });
                false
            } else {
                true
            };

            let margin_valid = margin.is_finite();
            if !margin_valid {
                stats.push(ViolationDetail {
                    case_id: case.id,
                    b,
                    t,
                    channel: CHANNEL_MARGIN,
                    expected: margin,
                    actual: margin,
                    margin: None,
                    kind: ViolationKind::NonFinite,
                });
            }

            let act_class_valid = if !act_class.is_finite() {
                stats.push(ViolationDetail {
                    case_id: case.id,
                    b,
                    t,
                    channel: CHANNEL_CLASS,
                    expected: ref_class,
                    actual: act_class,
                    margin: Some(margin),
                    kind: ViolationKind::NonFinite,
                });
                false
            } else if !valid_class(act_class) {
                stats.push(ViolationDetail {
                    case_id: case.id,
                    b,
                    t,
                    channel: CHANNEL_CLASS,
                    expected: ref_class,
                    actual: act_class,
                    margin: Some(margin),
                    kind: ViolationKind::InvalidClass,
                });
                false
            } else {
                true
            };

            if !act_conf.is_finite() {
                stats.push(ViolationDetail {
                    case_id: case.id,
                    b,
                    t,
                    channel: CHANNEL_CONF,
                    expected: ref_conf,
                    actual: act_conf,
                    margin: Some(margin),
                    kind: ViolationKind::NonFinite,
                });
            } else if ref_conf_valid {
                let diff = (act_conf - ref_conf).abs();
                if diff.is_finite() && diff > stats.max_abs_conf_diff {
                    stats.max_abs_conf_diff = diff;
                }
                if diff > cfg.atol {
                    stats.push(ViolationDetail {
                        case_id: case.id,
                        b,
                        t,
                        channel: CHANNEL_CONF,
                        expected: ref_conf,
                        actual: act_conf,
                        margin: Some(margin),
                        kind: ViolationKind::ConfidenceDiff,
                    });
                }
            }

            if ref_class_valid && act_class_valid && act_class != ref_class {
                stats.argmax_mismatches += 1;
                if margin_valid {
                    stats.mismatch_margin_min = min_opt(stats.mismatch_margin_min, Some(margin));
                    stats.mismatch_margin_max = max_opt(stats.mismatch_margin_max, Some(margin));
                }
                if margin_valid && margin < cfg.margin_eps {
                    stats.near_tie_allowed += 1;
                } else {
                    stats.push(ViolationDetail {
                        case_id: case.id,
                        b,
                        t,
                        channel: CHANNEL_CLASS,
                        expected: ref_class,
                        actual: act_class,
                        margin: Some(margin),
                        kind: ViolationKind::HighMarginMismatch,
                    });
                }
            }
        }
    }

    stats
}

fn min_opt(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x <= y { x } else { y }),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn max_opt(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x >= y { x } else { y }),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_case(b: usize, t: usize) -> Case {
        let mut ref_probs = Vec::with_capacity(b * t * 2);
        for _ in 0..b * t {
            ref_probs.push(0.0);
            ref_probs.push(0.5);
        }
        Case {
            id: 3,
            lengths: vec![t as i64; b],
            feature: Vec::new(),
            ref_probs,
            ref_margin: vec![0.1; b * t],
        }
    }

    fn cfg(atol: f32, margin_eps: f32) -> CompareConfig {
        CompareConfig { atol, margin_eps }
    }

    fn pos(b: usize, t: usize, t_dim: usize) -> usize {
        (b * t_dim + t) * 2
    }

    #[test]
    fn exact_match_passes() {
        let case = make_case(2, 3);
        let stats = compare_case(&case, &case.ref_probs, &cfg(0.25, 0.2));
        assert_eq!(stats.max_abs_conf_diff, 0.0);
        assert_eq!(stats.positions, 6);
        assert_eq!(stats.argmax_mismatches, 0);
        assert_eq!(stats.near_tie_allowed, 0);
        assert_eq!(stats.mismatch_margin_min, None);
        assert_eq!(stats.mismatch_margin_max, None);
        assert_eq!(stats.violations, 0);
        assert_eq!(stats.conf_violations, 0);
        assert_eq!(stats.invalid_values, 0);
        assert!(stats.details.is_empty());
    }

    #[test]
    fn confidence_equal_to_atol_passes() {
        let case = make_case(1, 1);
        let mut actual = case.ref_probs.clone();
        actual[1] = 0.75; // |0.75 - 0.5| == 0.25 == atol
        let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
        assert_eq!(stats.max_abs_conf_diff, 0.25);
        assert_eq!(stats.violations, 0);
        assert!(stats.details.is_empty());
    }

    #[test]
    fn confidence_over_atol_is_violation() {
        let case = make_case(1, 2);
        let mut actual = case.ref_probs.clone();
        let p = pos(0, 1, 2);
        actual[p + 1] = 0.8; // diff 0.3 > atol 0.25
        let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
        assert!((stats.max_abs_conf_diff - 0.3).abs() < 1e-6);
        assert_eq!(stats.argmax_mismatches, 0);
        assert_eq!(stats.violations, 1);
        assert_eq!(stats.conf_violations, 1);
        assert_eq!(stats.invalid_values, 0);
        assert_eq!(stats.details.len(), 1);
        let d = &stats.details[0];
        assert_eq!(d.case_id, 3);
        assert_eq!((d.b, d.t, d.channel), (0, 1, 1));
        assert_eq!(d.kind, ViolationKind::ConfidenceDiff);
        assert_eq!(d.expected, 0.5);
        assert_eq!(d.actual, 0.8);
        assert_eq!(d.margin, Some(0.1));
    }

    #[test]
    fn high_margin_class_mismatch_is_violation() {
        let mut case = make_case(1, 1);
        case.ref_margin[0] = 0.5;
        let mut actual = case.ref_probs.clone();
        actual[0] = 1.0;
        let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
        assert_eq!(stats.argmax_mismatches, 1);
        assert_eq!(stats.near_tie_allowed, 0);
        assert_eq!(stats.mismatch_margin_min, Some(0.5));
        assert_eq!(stats.mismatch_margin_max, Some(0.5));
        assert_eq!(stats.violations, 1);
        assert_eq!(stats.conf_violations, 0);
        assert_eq!(stats.invalid_values, 0);
        assert_eq!(stats.details.len(), 1);
        let d = &stats.details[0];
        assert_eq!(d.kind, ViolationKind::HighMarginMismatch);
        assert_eq!(d.channel, 0);
        assert_eq!(d.expected, 0.0);
        assert_eq!(d.actual, 1.0);
        assert_eq!(d.margin, Some(0.5));
    }

    #[test]
    fn near_tie_class_mismatch_is_allowed() {
        let mut case = make_case(1, 1);
        case.ref_margin[0] = 0.1;
        let mut actual = case.ref_probs.clone();
        actual[0] = 1.0;
        let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
        assert_eq!(stats.argmax_mismatches, 1);
        assert_eq!(stats.near_tie_allowed, 1);
        assert_eq!(stats.mismatch_margin_min, Some(0.1));
        assert_eq!(stats.mismatch_margin_max, Some(0.1));
        assert_eq!(stats.violations, 0);
        assert!(stats.details.is_empty());
    }

    #[test]
    fn margin_epsilon_boundary_is_violation() {
        let mut case = make_case(1, 1);
        case.ref_margin[0] = 0.2;
        let mut actual = case.ref_probs.clone();
        actual[0] = 4.0;
        let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
        assert_eq!(stats.argmax_mismatches, 1);
        assert_eq!(stats.near_tie_allowed, 0);
        assert_eq!(stats.violations, 1);
        assert_eq!(stats.details.len(), 1);
        assert_eq!(stats.details[0].kind, ViolationKind::HighMarginMismatch);
    }

    #[test]
    fn all_mismatches_aggregate_margin_including_near_ties() {
        let mut case = make_case(1, 4);
        case.ref_margin = vec![0.5, 0.1, 0.05, 0.3];
        let mut actual = case.ref_probs.clone();
        for t in 0..4 {
            actual[pos(0, t, 4)] = 1.0;
        }
        let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
        assert_eq!(stats.argmax_mismatches, 4);
        assert_eq!(stats.near_tie_allowed, 2);
        assert_eq!(stats.mismatch_margin_min, Some(0.05));
        assert_eq!(stats.mismatch_margin_max, Some(0.5));
        assert_eq!(stats.violations, 2);
        assert_eq!(stats.details.len(), 2);
        assert!(
            stats
                .details
                .iter()
                .all(|d| d.kind == ViolationKind::HighMarginMismatch)
        );
        let margins: Vec<f32> = stats.details.iter().map(|d| d.margin.unwrap()).collect();
        assert_eq!(margins, vec![0.5, 0.3]);
    }

    #[test]
    fn nonfinite_actual_values_are_violations_and_do_not_poison_max() {
        let case = make_case(1, 3);
        let mut actual = case.ref_probs.clone();
        actual[pos(0, 0, 3) + 1] = f32::NAN;
        actual[pos(0, 1, 3) + 1] = f32::INFINITY;
        actual[pos(0, 2, 3)] = f32::NEG_INFINITY;
        let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
        assert_eq!(stats.max_abs_conf_diff, 0.0);
        assert_eq!(stats.argmax_mismatches, 0);
        assert_eq!(stats.violations, 3);
        assert_eq!(stats.conf_violations, 0);
        assert_eq!(stats.invalid_values, 3);
        assert_eq!(stats.details.len(), 3);
        assert!(
            stats
                .details
                .iter()
                .all(|d| d.kind == ViolationKind::NonFinite)
        );
        assert_eq!(
            (
                stats.details[0].b,
                stats.details[0].t,
                stats.details[0].channel
            ),
            (0, 0, 1)
        );
        assert_eq!(
            (
                stats.details[1].b,
                stats.details[1].t,
                stats.details[1].channel
            ),
            (0, 1, 1)
        );
        assert_eq!(
            (
                stats.details[2].b,
                stats.details[2].t,
                stats.details[2].channel
            ),
            (0, 2, 0)
        );
    }

    #[test]
    fn nonfinite_ref_values_are_violations() {
        let mut case = make_case(1, 2);
        let actual = case.ref_probs.clone();
        case.ref_probs[pos(0, 0, 2)] = f32::NAN;
        case.ref_probs[pos(0, 1, 2) + 1] = f32::INFINITY;
        let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
        assert_eq!(stats.violations, 2);
        assert_eq!(stats.invalid_values, 2);
        assert_eq!(stats.argmax_mismatches, 0);
        assert_eq!(stats.max_abs_conf_diff, 0.0);
        assert!(
            stats
                .details
                .iter()
                .all(|d| d.kind == ViolationKind::NonFinite)
        );
    }

    #[test]
    fn finite_overflowing_confidence_diff_is_violation_without_poisoning_max() {
        let mut case = make_case(1, 1);
        case.ref_probs[1] = f32::MAX;
        let mut actual = case.ref_probs.clone();
        actual[1] = -f32::MAX;
        let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
        assert_eq!(stats.max_abs_conf_diff, 0.0);
        assert_eq!(stats.violations, 1);
        assert_eq!(stats.conf_violations, 1);
        assert_eq!(stats.details[0].kind, ViolationKind::ConfidenceDiff);
    }

    #[test]
    fn invalid_class_values_are_violations() {
        for bad in [2.5f32, 5.0, -1.0] {
            let case = make_case(1, 1);
            let mut actual = case.ref_probs.clone();
            actual[0] = bad;
            let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
            assert_eq!(stats.argmax_mismatches, 0, "bad={bad}");
            assert_eq!(stats.violations, 1, "bad={bad}");
            assert_eq!(stats.invalid_values, 1, "bad={bad}");
            assert_eq!(stats.details[0].kind, ViolationKind::InvalidClass);
            assert_eq!(stats.details[0].channel, 0);
        }

        // Invalid reference class is also flagged.
        let mut case = make_case(1, 1);
        case.ref_probs[0] = 1.5;
        let mut actual = case.ref_probs.clone();
        actual[0] = 1.0;
        let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
        assert_eq!(stats.violations, 1);
        assert_eq!(stats.details[0].kind, ViolationKind::InvalidClass);
    }

    #[test]
    fn wrong_actual_length_is_single_violation_without_panic() {
        let case = make_case(2, 3);
        for actual in [
            case.ref_probs[..case.ref_probs.len() - 1].to_vec(),
            {
                let mut v = case.ref_probs.clone();
                v.push(0.0);
                v
            },
            Vec::new(),
        ] {
            let stats = compare_case(&case, &actual, &cfg(0.25, 0.2));
            assert_eq!(stats.violations, 1);
            assert_eq!(stats.invalid_values, 1);
            assert_eq!(stats.max_abs_conf_diff, 0.0);
            assert_eq!(stats.argmax_mismatches, 0);
            assert_eq!(stats.details.len(), 1);
            assert_eq!(stats.details[0].kind, ViolationKind::LengthMismatch);
        }
    }

    #[test]
    fn merge_accumulates_counts_and_bounds() {
        let mut a_case = make_case(1, 2);
        a_case.ref_margin = vec![0.5, 0.1];
        let mut a_actual = a_case.ref_probs.clone();
        a_actual[pos(0, 0, 2)] = 1.0; // high-margin mismatch, margin 0.5
        a_actual[pos(0, 1, 2) + 1] = 0.9; // conf diff 0.4
        let a = compare_case(&a_case, &a_actual, &cfg(0.25, 0.2));

        let mut b_case = make_case(1, 1);
        b_case.id = 9;
        b_case.ref_margin = vec![0.03];
        let mut b_actual = b_case.ref_probs.clone();
        b_actual[0] = 2.0; // near-tie
        b_actual[1] = 0.55; // diff 0.05
        let b = compare_case(&b_case, &b_actual, &cfg(0.25, 0.2));

        let mut total = CaseStats::default();
        total.merge(&a);
        total.merge(&b);

        assert!((total.max_abs_conf_diff - 0.4).abs() < 1e-6);
        assert_eq!(total.positions, 3);
        assert_eq!(total.argmax_mismatches, 2);
        assert_eq!(total.near_tie_allowed, 1);
        assert_eq!(total.mismatch_margin_min, Some(0.03));
        assert_eq!(total.mismatch_margin_max, Some(0.5));
        assert_eq!(total.violations, 2);
        assert_eq!(total.conf_violations, 1);
        assert_eq!(total.invalid_values, 0);
        assert_eq!(total.details.len(), 2);
    }

    #[test]
    fn cross_thread_exact_match_is_clean() {
        let case = make_case(2, 2);
        let stats = compare_cross_thread(&case, &case.ref_probs, &case.ref_probs, &cfg(0.25, 0.2));
        assert_eq!(stats.max_abs_conf_diff, 0.0);
        assert_eq!(stats.class_mismatches, 0);
        assert_eq!(stats.near_tie_allowed, 0);
        assert_eq!(stats.high_margin_mismatches, 0);
        assert_eq!(stats.violations, 0);
        assert!(stats.details.is_empty());
    }

    #[test]
    fn cross_thread_near_tie_vs_high_margin_and_confidence() {
        let mut case = make_case(1, 3);
        case.ref_margin = vec![0.1, 0.5, 0.2];
        let base = case.ref_probs.clone();
        let mut other = base.clone();
        other[pos(0, 0, 3)] = 1.0; // near-tie allowed
        other[pos(0, 1, 3)] = 1.0; // high-margin violation
        other[pos(0, 2, 3) + 1] = 0.9; // conf diff 0.4 > atol; margin 0.2 class still match
        let stats = compare_cross_thread(&case, &base, &other, &cfg(0.25, 0.2));
        assert!((stats.max_abs_conf_diff - 0.4).abs() < 1e-6);
        assert_eq!(stats.class_mismatches, 2);
        assert_eq!(stats.near_tie_allowed, 1);
        assert_eq!(stats.high_margin_mismatches, 1);
        assert_eq!(stats.violations, 2);
        assert_eq!(stats.details.len(), 2);
        assert!(
            stats
                .details
                .iter()
                .any(|d| d.kind == ViolationKind::HighMarginMismatch)
        );
        assert!(
            stats
                .details
                .iter()
                .any(|d| d.kind == ViolationKind::ConfidenceDiff)
        );
    }

    #[test]
    fn malformed_shapes_are_length_violations() {
        let mut case = make_case(2, 0);
        case.ref_margin = vec![0.1; 3];
        case.ref_probs.clear();
        let stats = compare_case(&case, &[], &cfg(0.25, 0.2));
        assert_eq!(stats.violations, 1);
        assert_eq!(stats.details[0].kind, ViolationKind::LengthMismatch);

        let case = make_case(0, 0);
        let stats = compare_case(&case, &[], &cfg(0.25, 0.2));
        assert_eq!(stats.violations, 1);
        assert_eq!(stats.details[0].kind, ViolationKind::LengthMismatch);
    }

    #[test]
    fn cross_thread_nonfinite_is_violation() {
        let case = make_case(1, 2);
        let base = case.ref_probs.clone();
        let mut other = base.clone();
        other[pos(0, 0, 2) + 1] = f32::NAN;
        let stats = compare_cross_thread(&case, &base, &other, &cfg(0.25, 0.2));
        assert_eq!(stats.max_abs_conf_diff, 0.0);
        assert_eq!(stats.violations, 1);
        assert_eq!(stats.details[0].kind, ViolationKind::NonFinite);
    }
}
