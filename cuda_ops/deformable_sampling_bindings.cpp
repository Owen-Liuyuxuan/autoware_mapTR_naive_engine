/**
 * PyBind11 bindings for fused deformable sampling CUDA kernels
 */

#include <torch/extension.h>
#include <vector>

// Forward declarations
torch::Tensor fused_deformable_sampling_cuda(
    torch::Tensor value,
    torch::Tensor sampling_locations,
    torch::Tensor attention_weights,
    torch::Tensor valid_mask,
    bool use_texture,
    int aggregation_mode  // NEW: 0=sum, 1=mean
);

std::vector<torch::Tensor> fused_deformable_sampling_backward_cuda(
    torch::Tensor grad_output,
    torch::Tensor value,
    torch::Tensor sampling_locations,
    torch::Tensor attention_weights,
    torch::Tensor valid_mask
);

// CPU fallback (not implemented - will use PyTorch reference)
torch::Tensor fused_deformable_sampling_cpu(
    torch::Tensor value,
    torch::Tensor sampling_locations,
    torch::Tensor attention_weights,
    torch::Tensor valid_mask,
    bool use_texture,
    int aggregation_mode
) {
    AT_ERROR("Fused deformable sampling CPU version not implemented. Use PyTorch reference implementation.");
}

// Dispatch function
torch::Tensor fused_deformable_sampling(
    torch::Tensor value,
    torch::Tensor sampling_locations,
    torch::Tensor attention_weights,
    torch::Tensor valid_mask,
    bool use_texture,
    int aggregation_mode = 0  // Default to sum for backward compatibility
) {
    if (value.is_cuda()) {
        return fused_deformable_sampling_cuda(
            value, sampling_locations, attention_weights, valid_mask, use_texture, aggregation_mode
        );
    } else {
        return fused_deformable_sampling_cpu(
            value, sampling_locations, attention_weights, valid_mask, use_texture, aggregation_mode
        );
    }
}

std::vector<torch::Tensor> fused_deformable_sampling_backward(
    torch::Tensor grad_output,
    torch::Tensor value,
    torch::Tensor sampling_locations,
    torch::Tensor attention_weights,
    torch::Tensor valid_mask
) {
    if (value.is_cuda()) {
        return fused_deformable_sampling_backward_cuda(
            grad_output, value, sampling_locations, attention_weights, valid_mask
        );
    } else {
        AT_ERROR("Fused deformable sampling backward CPU version not implemented.");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_deformable_sampling", &fused_deformable_sampling, 
          "Fused deformable sampling forward (CUDA)",
          py::arg("value"),
          py::arg("sampling_locations"),
          py::arg("attention_weights"),
          py::arg("valid_mask"),
          py::arg("use_texture") = false,
          py::arg("aggregation_mode") = 0);  // NEW: 0=sum, 1=mean
    
    m.def("fused_deformable_sampling_backward", &fused_deformable_sampling_backward,
          "Fused deformable sampling backward (CUDA)",
          py::arg("grad_output"),
          py::arg("value"),
          py::arg("sampling_locations"),
          py::arg("attention_weights"),
          py::arg("valid_mask"));
}

