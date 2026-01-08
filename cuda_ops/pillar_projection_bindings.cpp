/**
 * PyBind11 bindings for pillar projection CUDA kernels
 */

#include <torch/extension.h>

// Forward declaration
torch::Tensor fused_pillar_projection_cuda(
    torch::Tensor bev_coords,        // [B, N_query, 2]
    torch::Tensor camera_intrinsics, // [B, N_cam, 3, 3]
    torch::Tensor camera_extrinsics, // [B, N_cam, 4, 4]
    torch::Tensor ref_heights,       // [N_ref]
    int H_img,
    int W_img
);

// Dispatch function
torch::Tensor fused_pillar_projection(
    torch::Tensor bev_coords,
    torch::Tensor camera_intrinsics,
    torch::Tensor camera_extrinsics,
    torch::Tensor ref_heights,
    int H_img,
    int W_img
) {
    if (bev_coords.is_cuda()) {
        return fused_pillar_projection_cuda(
            bev_coords, camera_intrinsics, camera_extrinsics,
            ref_heights, H_img, W_img
        );
    } else {
        AT_ERROR("Pillar projection CPU version not implemented. Use PyTorch fallback.");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_pillar_projection", &fused_pillar_projection,
          "Fused pillar projection forward (CUDA)",
          py::arg("bev_coords"),
          py::arg("camera_intrinsics"),
          py::arg("camera_extrinsics"),
          py::arg("ref_heights"),
          py::arg("H_img"),
          py::arg("W_img"));
}

