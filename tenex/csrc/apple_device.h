#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace apple_te {
uint64_t physical_memory_budget();
bool metal_available();
bool neural_engine_available();
struct Buffer {
    const void *data;
    size_t bytes;
    std::shared_ptr<void> metal = {};
};
// CPU producers fill this Metal allocation directly before submission.
Buffer shared_words(size_t words, const std::function<void(uint32_t *)> &fill);
using Reader = std::function<void(const void *, int64_t, int64_t)>;
void dispatch(const std::string &root, const std::string &name, unsigned bins, unsigned rows, unsigned group,
              unsigned n, unsigned length, unsigned lag, const std::vector<Buffer> &inputs, unsigned stride,
              unsigned start, unsigned count, const Reader &consume,
              std::shared_ptr<float> *dense_result = nullptr);
using Product = std::function<void(int, int, int, int, const int32_t *, const int32_t *, const int32_t *)>;
void coreml(const std::string &root, const uint8_t *x, int n, int time, int lag, int targets,
            const Product &consume, bool shared_inputs = false);

// A single compute_impl invocation owns the immutable source and this workspace.
struct MomentPlan {
    // Writable until the first product. Null when the source spans GPU tiles.
    struct Views {
        double *source = nullptr;
        double *future = nullptr;
        double *past = nullptr;
        double *last_product = nullptr;
        double *past_products = nullptr;
    };
    std::function<Views(int, int, int, int, bool)> prepare;
    std::function<void(const double *, const double *, double *, int, int, int, int)> run;
};
MomentPlan make_moment_plan(const std::string &root, uint64_t room);
void moments_gpu(const std::string &root, const double *a, const double *b, double *out, int rows, int cols,
                 int samples, bool mean = true, int cells = 1, size_t row_stride = 0, size_t col_stride = 1,
                 const Buffer *activity = nullptr, unsigned live = 0);

// Row-major matrices A and B. Return A B^T, optionally divided by the sample count.
void grouped_cross(const std::string &root, const std::vector<std::string> &devices,
                   const double *a, const double *b, double *out, int rows, int cols, int samples, bool mean, int cells = 1);
} // namespace apple_te
