/*
 * PyTorch C++ Extension Binding for Fused Deformable Sampling
 */

#include <torch/extension.h>

// Forward declaration of CUDA function
torch::Tensor fused_deformable_sampling_cuda(
    torch::Tensor value,
    torch::Tensor sampling_locations,
    torch::Tensor attention_weights,
    bool use_texture
);

/**
 * Main interface function
 */
torch::Tensor fused_deformable_sampling(
    torch::Tensor value,
    torch::Tensor sampling_locations,
    torch::Tensor attention_weights,
    bool use_texture
) {
    // Input validation
    TORCH_CHECK(value.dim() == 5, "value must be 5D [B, N_cam, C, H, W]");
    TORCH_CHECK(sampling_locations.dim() == 7,
                "sampling_locations must be 7D [B, N_query, num_heads, N_cam, N_ref, K, 2]");
    TORCH_CHECK(attention_weights.dim() == 6,
                "attention_weights must be 6D [B, N_query, num_heads, N_cam, N_ref, K]");
    
    TORCH_CHECK(value.is_cuda(), "value must be on CUDA");
    TORCH_CHECK(sampling_locations.is_cuda(), "sampling_locations must be on CUDA");
    TORCH_CHECK(attention_weights.is_cuda(), "attention_weights must be on CUDA");
    
    TORCH_CHECK(value.is_contiguous(), "value must be contiguous");
    TORCH_CHECK(sampling_locations.is_contiguous(), "sampling_locations must be contiguous");
    TORCH_CHECK(attention_weights.is_contiguous(), "attention_weights must be contiguous");
    
    // Check dimensions match
    const auto B = value.size(0);
    const auto N_cam = value.size(1);
    const auto C = value.size(2);
    
    TORCH_CHECK(sampling_locations.size(0) == B, "Batch size mismatch");
    TORCH_CHECK(attention_weights.size(0) == B, "Batch size mismatch");
    TORCH_CHECK(sampling_locations.size(3) == N_cam, "Number of cameras mismatch");
    TORCH_CHECK(attention_weights.size(3) == N_cam, "Number of cameras mismatch");
    
    return fused_deformable_sampling_cuda(
        value,
        sampling_locations,
        attention_weights,
        use_texture
    );
}

// Python binding
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "fused_deformable_sampling",
        &fused_deformable_sampling,
        "Fused deformable attention sampling (CUDA optimized)",
        py::arg("value"),
        py::arg("sampling_locations"),
        py::arg("attention_weights"),
        py::arg("use_texture") = false
    );
}

