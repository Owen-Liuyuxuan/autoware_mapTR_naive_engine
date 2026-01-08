/*
 * PyTorch C++ Extension Binding for Fused Pillar Projection
 */

#include <torch/extension.h>

// Forward declaration of CUDA function
torch::Tensor fused_pillar_projection_cuda(
    torch::Tensor bev_coords,
    torch::Tensor camera_intrinsics,
    torch::Tensor camera_extrinsics,
    torch::Tensor ref_heights,
    int H_img,
    int W_img
);

/**
 * CPU fallback implementation (for testing/debugging)
 */
torch::Tensor fused_pillar_projection_cpu(
    torch::Tensor bev_coords,
    torch::Tensor camera_intrinsics,
    torch::Tensor camera_extrinsics,
    torch::Tensor ref_heights,
    int H_img,
    int W_img
) {
    // For now, just raise an error - CPU version not optimized
    AT_ERROR("fused_pillar_projection CPU version not implemented. Use CUDA.");
}

/**
 * Main interface function - dispatches to CUDA or CPU
 */
torch::Tensor fused_pillar_projection(
    torch::Tensor bev_coords,
    torch::Tensor camera_intrinsics,
    torch::Tensor camera_extrinsics,
    torch::Tensor ref_heights,
    int H_img,
    int W_img
) {
    // Input validation
    TORCH_CHECK(bev_coords.dim() == 3, "bev_coords must be 3D [B, N_query, 2]");
    TORCH_CHECK(camera_intrinsics.dim() == 4, "camera_intrinsics must be 4D [B, N_cam, 3, 3]");
    TORCH_CHECK(camera_extrinsics.dim() == 4, "camera_extrinsics must be 4D [B, N_cam, 4, 4]");
    TORCH_CHECK(ref_heights.dim() == 1, "ref_heights must be 1D [N_ref]");
    
    TORCH_CHECK(bev_coords.size(2) == 2, "bev_coords last dimension must be 2");
    TORCH_CHECK(camera_intrinsics.size(2) == 3 && camera_intrinsics.size(3) == 3,
                "camera_intrinsics must be [*, *, 3, 3]");
    TORCH_CHECK(camera_extrinsics.size(2) == 4 && camera_extrinsics.size(3) == 4,
                "camera_extrinsics must be [*, *, 4, 4]");
    
    // Check batch dimensions match
    TORCH_CHECK(bev_coords.size(0) == camera_intrinsics.size(0),
                "Batch size mismatch between bev_coords and camera_intrinsics");
    TORCH_CHECK(bev_coords.size(0) == camera_extrinsics.size(0),
                "Batch size mismatch between bev_coords and camera_extrinsics");
    TORCH_CHECK(camera_intrinsics.size(1) == camera_extrinsics.size(1),
                "Number of cameras mismatch between intrinsics and extrinsics");
    
    // Dispatch to CUDA or CPU
    if (bev_coords.is_cuda()) {
        return fused_pillar_projection_cuda(
            bev_coords,
            camera_intrinsics,
            camera_extrinsics,
            ref_heights,
            H_img,
            W_img
        );
    } else {
        return fused_pillar_projection_cpu(
            bev_coords,
            camera_intrinsics,
            camera_extrinsics,
            ref_heights,
            H_img,
            W_img
        );
    }
}

// Python binding
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "fused_pillar_projection",
        &fused_pillar_projection,
        "Fused multi-camera pillar projection (CUDA optimized)",
        py::arg("bev_coords"),
        py::arg("camera_intrinsics"),
        py::arg("camera_extrinsics"),
        py::arg("ref_heights"),
        py::arg("H_img"),
        py::arg("W_img")
    );
}

