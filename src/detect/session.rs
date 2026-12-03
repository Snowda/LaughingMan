//! The SCRFD ONNX session (feature `detect`). Load once. Then, per frame, preprocess → run → give the
//! nine stride outputs to [`scrfd::assemble`]. The user supplies the weights. YuNet (MIT) also fits.

use std::path::Path;
use std::sync::Mutex;

use crate::error::Context as _;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::detect::scrfd::{
    self, INPUT_SIZE, NMS_THRESHOLD, SCORE_THRESHOLD, STRIDES, StrideOutputs,
};
use crate::detect::{Detection, Detector, FaceProvider};

// SCRFD emits three heads (scores, bbox_preds, kps_preds), each with one tensor per stride, in that order.
const OUTPUT_HEADS: usize = 3;
const NUM_OUTPUTS: usize = OUTPUT_HEADS * STRIDES.len();
const _: () = assert!(NUM_OUTPUTS == 9, "SCRFD *_kps models emit nine output tensors");

// ort allows one environment per process. A second `build` fails after the first drops, so leak it.
static ENVIRONMENT: Mutex<Option<&'static Environment>> = Mutex::new(None);

/// Returns the shared ONNX Runtime environment. The first call makes it.
fn environment() -> crate::error::Result<&'static Environment> {
    let mut slot: std::sync::MutexGuard<'_, Option<&Environment>> = ENVIRONMENT
        .lock()
        .map_err(|_| crate::error::Error::msg("ONNX Runtime environment lock poisoned"))?;
    if let Some(env) = *slot {
        return Ok(env);
    }
    let env: Environment = ort::init()
        .build()
        .context("creating the ONNX Runtime environment")?;
    let env: &'static Environment = Box::leak(Box::new(env));
    *slot = Some(env);
    Ok(env)
}

/// A SCRFD face detector backed by an ONNX Runtime session.
pub struct ScrfdDetector {
    session: Session,
    score_threshold: f32,
    nms_threshold: f32,
}

impl ScrfdDetector {
    /// Loads a SCRFD `*_kps` ONNX model from `model_path`.
    pub fn from_file(model_path: &Path) -> crate::error::Result<Self> {
        let session: Session = Session::builder(environment()?)
            .context("creating the ONNX session builder")?
            .commit_from_file(model_path)
            .with_context(|| format!("loading SCRFD model {}", model_path.display()))?;
        Ok(Self {
            session,
            score_threshold: SCORE_THRESHOLD,
            nms_threshold: NMS_THRESHOLD,
        })
    }

    /// Overrides the detection confidence threshold (default [`SCORE_THRESHOLD`]).
    #[must_use]
    pub const fn with_score_threshold(mut self, threshold: f32) -> Self {
        self.score_threshold = threshold;
        self
    }
}

impl Detector for ScrfdDetector {
    fn detect(&mut self, rgb: &[u8], width: u32, height: u32) -> crate::error::Result<Vec<Detection>> {
        let scale: f32 = scrfd::letterbox_scale(width, height, INPUT_SIZE);
        let input: Vec<f32> = scrfd::preprocess(rgb, width, height, INPUT_SIZE);
        let dim: i64 = i64::try_from(INPUT_SIZE).context("SCRFD input size exceeds i64")?;
        let tensor: Tensor<f32> = Tensor::from_array((vec![1_i64, 3, dim, dim], input))
            .context("building the input tensor")?;

        let outputs: ort::session::SessionOutputs<'_> = self
            .session
            .run(ort::inputs![tensor])
            .context("running SCRFD inference")?;

        // ort panics on an out-of-range output index, so a model with too few heads must error first.
        if outputs.len() < NUM_OUTPUTS {
            return Err(crate::error::Error::msg(format!(
                "model has {} outputs but SCRFD `*_kps` needs {NUM_OUTPUTS} (scores, bbox, kps per stride)",
                outputs.len()
            )));
        }
        // Decode borrows each output tensor in place. `outputs` lives until `assemble` returns.
        let mut heads: [&[f32]; NUM_OUTPUTS] = [&[]; NUM_OUTPUTS];
        for (i, head) in heads.iter_mut().enumerate() {
            let (_shape, data) = outputs[i]
                .try_extract_tensor::<f32>()
                .with_context(|| format!("extracting output tensor {i}"))?;
            *head = data;
        }

        // For a square 640 input, each stride's feature map is 640/stride square, 2 anchors/cell.
        let n: usize = STRIDES.len();
        let per_stride: [StrideOutputs; STRIDES.len()] = std::array::from_fn(|i| {
            let feat: usize = INPUT_SIZE / STRIDES[i];
            (heads[i], heads[i + n], heads[i + 2 * n], feat, feat)
        });

        scrfd::assemble(&per_stride, scale, self.score_threshold, self.nms_threshold)
    }
}

impl FaceProvider for ScrfdDetector {
    fn detect_frame(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        _elapsed_secs: f32,
    ) -> crate::error::Result<Vec<Detection>> {
        self.detect(rgb, width, height)
    }
}

#[cfg(test)]
mod tests {
    use super::environment;
    use ort::AsPointer as _;

    #[test]
    fn environment_is_built_once_and_shared() {
        let first: Result<*const ort::sys::OrtEnv, crate::error::Error> = environment().map(|e| e.ptr());
        let second: Result<*const ort::sys::OrtEnv, crate::error::Error> = environment().map(|e| e.ptr());
        assert!(first.is_ok(), "first call builds the environment: {first:?}");
        assert!(second.is_ok(), "second call reuses it instead of a second build: {second:?}");
        assert_eq!(first.ok(), second.ok(), "both calls return the same OrtEnv");
    }
}
