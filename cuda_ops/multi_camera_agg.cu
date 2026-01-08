/*
 * Multi-Camera Aggregation Kernel (Placeholder)
 *
 * This operation is now fused into the deformable_sampling kernel
 * This file is kept for potential future standalone optimization
 */

#include <torch/extension.h>

// Placeholder - functionality is in deformable_sampling.cu
torch::Tensor fused_multi_camera_aggregation_cuda(
    torch::Tensor sampled_features,
    torch::Tensor attention_weights
) {
    AT_ERROR("Multi-camera aggregation is fused into deformable_sampling kernel. "
             "Use fused_deformable_sampling instead.");
}

