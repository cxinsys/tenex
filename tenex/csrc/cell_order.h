#pragma once

#include "native_pipeline.h"
#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <cmath>
#include <cstring>
#include <numeric>

// CPU-only wheels and the native CUDA pipeline share the same ordering rules.
namespace tenex_order {

inline int trajectory_type(const at::Tensor& tensor, bool allow_bool, const char* name) {
    switch (tensor.scalar_type()) {
    case at::kBool:
        if (allow_bool) return tenex_native::kTrajectoryBool;
        break;
    case at::kFloat:
        return tenex_native::kTrajectoryFloat32;
    case at::kDouble:
        return tenex_native::kTrajectoryFloat64;
    default:
        break;
    }
    throw std::invalid_argument(
        std::string(name) + (allow_bool ? " must be boolean, float32 or float64"
                                        : " must be float32 or float64"));
}

// Checks one trajectory vector (one entry per cell, any stride) and records it.
inline void trajectory_vector(
    const c10::optional<at::Tensor>& vector,
    const at::Device& device,
    int64_t n_cells,
    bool selector,
    tenex_native::TrajectoryInput& trajectory) {
    if (!vector.has_value()) return;
    const at::Tensor& tensor = *vector;
    const char* name = selector ? "selector" : "pseudotime";
    if (tensor.device() != device) {
        throw std::invalid_argument(
            std::string(name) + " must be on the device of the other inputs (" +
            device.str() + "), found " + tensor.device().str());
    }
    if (tensor.dim() != 1 || tensor.size(0) != n_cells) {
        throw std::invalid_argument(
            std::string(name) + " must be a vector with one entry per cell");
    }
    const int type = trajectory_type(tensor, selector, name);
    if (selector) {
        trajectory.selector = tensor.data_ptr();
        trajectory.selector_type = type;
        trajectory.selector_stride = tensor.stride(0);
    } else {
        trajectory.pseudotime = tensor.data_ptr();
        trajectory.pseudotime_type = type;
        trajectory.pseudotime_stride = tensor.stride(0);
    }
}

inline uint32_t host_order_key(float value) {
    if (std::isnan(value)) return 0xFFFFFFFFu;
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

// CPU twin of tenex_native::order_cells (same selection rule and order).
inline at::Tensor order_cells_cpu(
    const at::Tensor& pseudotime,
    const c10::optional<at::Tensor>& selector) {
    if (!pseudotime.device().is_cpu() || pseudotime.dim() != 1) {
        throw std::invalid_argument("pseudotime must be a CPU vector with one entry per cell");
    }
    const int64_t n_cells = pseudotime.size(0);
    tenex_native::TrajectoryInput trajectory;
    trajectory_vector(pseudotime, pseudotime.device(), n_cells, false, trajectory);
    trajectory_vector(selector, pseudotime.device(), n_cells, true, trajectory);
    std::vector<int64_t> cells;
    std::vector<uint32_t> keys;
    cells.reserve(static_cast<size_t>(n_cells));
    keys.reserve(static_cast<size_t>(n_cells));
    for (int64_t cell = 0; cell < n_cells; ++cell) {
        if (trajectory.selector != nullptr) {
            const int64_t offset = cell * trajectory.selector_stride;
            bool selected = false;
            if (trajectory.selector_type == tenex_native::kTrajectoryBool) {
                selected = static_cast<const bool*>(trajectory.selector)[offset];
            } else if (trajectory.selector_type == tenex_native::kTrajectoryFloat32) {
                selected = static_cast<const float*>(trajectory.selector)[offset] > 0.0f;
            } else {
                selected = static_cast<const double*>(trajectory.selector)[offset] > 0.0;
            }
            if (!selected) continue;
        }
        const int64_t offset = cell * trajectory.pseudotime_stride;
        const float value = trajectory.pseudotime_type == tenex_native::kTrajectoryFloat64
            ? static_cast<float>(static_cast<const double*>(trajectory.pseudotime)[offset])
            : static_cast<const float*>(trajectory.pseudotime)[offset];
        cells.push_back(cell);
        keys.push_back(host_order_key(value));
    }
    std::vector<int64_t> positions(cells.size());
    std::iota(positions.begin(), positions.end(), int64_t{0});
    std::stable_sort(positions.begin(), positions.end(),
                     [&keys](int64_t left, int64_t right) {
                         return keys[left] < keys[right];
                     });
    at::Tensor order = at::empty(
        {static_cast<int64_t>(cells.size())}, at::TensorOptions().dtype(at::kLong));
    int64_t* output = order.data_ptr<int64_t>();
    for (size_t index = 0; index < positions.size(); ++index) {
        output[index] = cells[static_cast<size_t>(positions[index])];
    }
    return order;
}

}  // namespace tenex_order
