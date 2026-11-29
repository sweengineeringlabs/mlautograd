pub(crate) mod egress;
pub(crate) mod ingress;

pub use crate::api::error::{MlError, MlResult};
pub use crate::api::types::tensor::Tensor;
pub use crate::api::types::tensor_id::TensorId;
pub use crate::api::traits::backward_op::BackwardOp;
pub use crate::api::types::tape_entry::TapeEntry;
pub use crate::api::gradient::types::buffer_pool::BufferPool as pool;
pub use crate::saf::*;

pub fn unbroadcast(t: &Tensor, shape: &[usize]) -> Tensor {
    t.unbroadcast_to(shape)
}

pub mod tape {
    pub use crate::api::gradient::types::tape_context::TapeContext;
    use crate::api::types::tape_entry::TapeEntry;
    use crate::api::types::tensor::Tensor;

    #[inline]
    pub fn record_op(entry: TapeEntry) {
        TapeContext::record_op(entry);
    }
    #[inline]
    pub fn backward(loss: &Tensor) {
        TapeContext::backward(loss);
    }
    #[inline]
    pub fn grad(tensor: &Tensor) -> Option<Tensor> {
        TapeContext::grad(tensor)
    }
    #[inline]
    pub fn set_grad(tensor: &Tensor, grad: Tensor) {
        TapeContext::set_grad(tensor, grad);
    }
    #[inline]
    pub fn no_grad<F, R>(f: F) -> R
    where
        F: FnOnce() -> R,
    {
        TapeContext::no_grad(f)
    }
    #[inline]
    pub fn clear_tape() {
        TapeContext::clear_tape();
    }
    #[inline]
    pub fn is_recording() -> bool {
        TapeContext::is_recording()
    }
}

pub mod gradient {
    pub mod add {
        use crate::api::types::tensor::Tensor;
        pub fn unbroadcast(t: &Tensor, shape: &[usize]) -> Tensor {
            t.unbroadcast_to(shape)
        }
    }
    pub mod sigmoid {
        pub use crate::api::gradient::types::sigmoid_backward::SigmoidBackward;
    }
    pub mod tanh {
        pub use crate::api::gradient::types::tanh_backward::TanhBackward;
    }
}
