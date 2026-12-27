#pragma once
// Apple CPU bindings need the tensor factories and Python type casters.
// Avoid parsing the C++ neural network frontend in each translation unit.
#if defined(__APPLE__) && defined(__aarch64__)
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#else
#include <torch/extension.h>
#endif
