//! Thin wrapper around `tract` (pure-Rust ONNX inference): loads a model once and runs it for
//! any input shape. Plans are cached per concrete shape, because tract optimizes for fixed shapes.

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tract_onnx::prelude::*;

type Plan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

pub struct Net {
    path: PathBuf,
    plans: Mutex<Vec<(Vec<usize>, Arc<Plan>)>>,
    /// custom metadata of the ONNX file (RapidOCR keeps its character list there)
    pub meta: HashMap<String, String>,
}

static NETS: Lazy<Mutex<HashMap<PathBuf, Arc<Net>>>> = Lazy::new(|| Mutex::new(HashMap::new()));

impl Net {
    pub fn open(path: &Path) -> Result<Arc<Net>, String> {
        if let Some(n) = NETS.lock().get(path) {
            return Ok(n.clone());
        }
        let proto = tract_onnx::onnx().proto_model_for_path(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let meta = proto.metadata_props.iter().map(|p| (p.key.clone(), p.value.clone())).collect();
        let net = Arc::new(Net { path: path.to_path_buf(), plans: Mutex::new(Vec::new()), meta });
        NETS.lock().insert(path.to_path_buf(), net.clone());
        Ok(net)
    }

    fn plan_for(&self, shape: &[usize]) -> Result<Arc<Plan>, String> {
        {
            let plans = self.plans.lock();
            if let Some((_, p)) = plans.iter().find(|(s, _)| s.as_slice() == shape) {
                return Ok(p.clone());
            }
        }
        let model = tract_onnx::onnx()
            .model_for_path(&self.path)
            .and_then(|m| m.with_input_fact(0, f32::fact(shape).into()))
            .and_then(|m| m.into_optimized())
            .and_then(|m| m.into_runnable())
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        let model: Arc<Plan> = Arc::new(model);
        let mut plans = self.plans.lock();
        if plans.len() >= 16 {
            plans.remove(0);
        }
        plans.push((shape.to_vec(), model.clone()));
        Ok(model)
    }

    /// Run with several inputs of any element type (image + mask models). Plans are cached per input signature.
    pub fn run_tensors(&self, inputs: Vec<Tensor>) -> Result<Vec<(Vec<usize>, Vec<f32>)>, String> {
        let sig: Vec<usize> = inputs
            .iter()
            .flat_map(|t| std::iter::once(if t.datum_type() == u8::datum_type() { 1usize } else { 0 }).chain(t.shape().iter().copied()))
            .collect();
        let plan = {
            let cached = self.plans.lock().iter().find(|(s, _)| *s == sig).map(|(_, p)| p.clone());
            match cached {
                Some(p) => p,
                None => {
                    let mut m = tract_onnx::onnx().model_for_path(&self.path).map_err(|e| e.to_string())?;
                    for (i, t) in inputs.iter().enumerate() {
                        m = m
                            .with_input_fact(i, InferenceFact::dt_shape(t.datum_type(), t.shape()))
                            .map_err(|e| e.to_string())?;
                    }
                    let plan = m.into_optimized().and_then(|m| m.into_runnable()).map_err(|e| format!("{}: {e}", self.path.display()))?;
                    let plan: Arc<Plan> = Arc::new(plan);
                    let mut plans = self.plans.lock();
                    if plans.len() >= 16 {
                        plans.remove(0);
                    }
                    plans.push((sig, plan.clone()));
                    plan
                }
            }
        };
        let outs = plan
            .run(inputs.into_iter().map(|t| t.into()).collect())
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        let mut res = Vec::new();
        for o in outs.iter() {
            let t = o.cast_to::<f32>().map_err(|e| e.to_string())?;
            let view = t.to_array_view::<f32>().map_err(|e| e.to_string())?;
            res.push((view.shape().to_vec(), view.iter().copied().collect()));
        }
        Ok(res)
    }

    /// Run with a single f32 input; returns every output as (shape, data).
    pub fn run(&self, shape: &[usize], data: Vec<f32>) -> Result<Vec<(Vec<usize>, Vec<f32>)>, String> {
        let plan = self.plan_for(shape)?;
        let input = Tensor::from_shape(shape, &data).map_err(|e| e.to_string())?;
        let outs = plan.run(tvec!(input.into())).map_err(|e| format!("{}: {e}", self.path.display()))?;
        let mut res = Vec::new();
        for o in outs.iter() {
            let view = o.to_array_view::<f32>().map_err(|e| e.to_string())?;
            res.push((view.shape().to_vec(), view.iter().copied().collect()));
        }
        Ok(res)
    }
}

pub fn clear_nets() {
    NETS.lock().clear();
}
