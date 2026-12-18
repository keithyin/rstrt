//! Thin wrapper around `rstrt::TrtInfer` for a single verification case.

use rstrt::TrtInfer;

const B: usize = 128;
const T: usize = 200;
const F: usize = 61;
const C: usize = 2;

const FEATURE_LEN: usize = B * T * F;
const PROBS_LEN: usize = B * T * C;

/// One TensorRT engine with its pinned/device buffers allocated.
///
/// Holds only `TrtInfer`, which is `Send` but not `Sync`, so a `Runner` can be
/// moved to a worker thread but never shared between threads.
pub struct Runner {
    infer: TrtInfer,
}

impl Runner {
    /// Load the plan and allocate buffers for `feature`, `length`, and `probs`.
    pub fn new(plan_path: &str) -> Result<Self, String> {
        let mut infer =
            TrtInfer::new(plan_path).map_err(|e| format!("load plan '{plan_path}': {e}"))?;

        let feature_shape = [B as i64, T as i64, F as i64];
        infer
            .allocate_memory_for("feature", &feature_shape)
            .map_err(|e| format!("allocate 'feature' {feature_shape:?}: {e}"))?;

        let length_shape = [B as i64];
        infer
            .allocate_memory_for("length", &length_shape)
            .map_err(|e| format!("allocate 'length' {length_shape:?}: {e}"))?;

        let probs_shape = [(B * T) as i64, C as i64];
        infer
            .allocate_memory_for("probs", &probs_shape)
            .map_err(|e| format!("allocate 'probs' {probs_shape:?}: {e}"))?;

        Ok(Self { infer })
    }

    /// Validate shapes, write inputs into the pinned buffers, run inference,
    /// and return `probs` as an owned `Vec<f32>` of length `B*T*2`.
    pub fn infer_case(&mut self, feature: &[f32], lengths: &[i64]) -> Result<Vec<f32>, String> {
        validate_inputs(feature, lengths)?;

        {
            let mut dst = self
                .infer
                .pinned_view_mut::<f32>("feature")
                .map_err(|e| format!("get pinned 'feature': {e}"))?;
            let dst = dst
                .as_slice_mut()
                .ok_or_else(|| "pinned 'feature' buffer is not contiguous".to_string())?;
            if dst.len() != FEATURE_LEN {
                return Err(format!(
                    "pinned 'feature' buffer length {} != expected {FEATURE_LEN}",
                    dst.len()
                ));
            }
            dst.copy_from_slice(feature);
        }

        {
            let mut dst = self
                .infer
                .pinned_view_mut::<i64>("length")
                .map_err(|e| format!("get pinned 'length': {e}"))?;
            let dst = dst
                .as_slice_mut()
                .ok_or_else(|| "pinned 'length' buffer is not contiguous".to_string())?;
            if dst.len() != B {
                return Err(format!(
                    "pinned 'length' buffer length {} != expected {B}",
                    dst.len()
                ));
            }
            dst.copy_from_slice(lengths);
        }

        self.infer.infer().map_err(|e| format!("infer: {e}"))?;

        let src = self
            .infer
            .pinned_view::<f32>("probs")
            .map_err(|e| format!("get pinned 'probs': {e}"))?;
        let src = src
            .as_slice()
            .ok_or_else(|| "pinned 'probs' buffer is not contiguous".to_string())?;
        if src.len() != PROBS_LEN {
            return Err(format!(
                "pinned 'probs' buffer length {} != expected {PROBS_LEN}",
                src.len()
            ));
        }
        Ok(src.to_vec())
    }
}

fn validate_inputs(feature: &[f32], lengths: &[i64]) -> Result<(), String> {
    if feature.len() != FEATURE_LEN {
        return Err(format!(
            "feature length {} != expected B*T*F = {FEATURE_LEN}",
            feature.len()
        ));
    }
    if lengths.len() != B {
        return Err(format!(
            "lengths length {} != expected B = {B}",
            lengths.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn _assert_send<T: Send>() {}

    #[test]
    fn runner_is_send() {
        _assert_send::<Runner>();
    }

    #[test]
    fn validate_accepts_expected_shapes() {
        validate_inputs(&vec![0.0; FEATURE_LEN], &vec![T as i64; B]).unwrap();
    }

    #[test]
    fn validate_rejects_bad_feature_len() {
        let err = validate_inputs(&vec![0.0; FEATURE_LEN - 1], &vec![T as i64; B]).unwrap_err();
        assert!(err.contains("feature length"), "err={err}");
        let err = validate_inputs(&vec![0.0; FEATURE_LEN + 1], &vec![T as i64; B]).unwrap_err();
        assert!(err.contains("feature length"), "err={err}");
    }

    #[test]
    fn validate_rejects_bad_lengths_len() {
        let err = validate_inputs(&vec![0.0; FEATURE_LEN], &vec![T as i64; B - 1]).unwrap_err();
        assert!(err.contains("lengths length"), "err={err}");
        let err = validate_inputs(&vec![0.0; FEATURE_LEN], &vec![T as i64; B + 1]).unwrap_err();
        assert!(err.contains("lengths length"), "err={err}");
    }
}
