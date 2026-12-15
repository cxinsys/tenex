// The native DGESDD (tnx_ob034::dgesdd, JOBZ = 'S') against DGESDD of the conda-forge OpenBLAS
// 0.3.34 of the Slingshot reference (libopenblasp-r0.3.34.so, loaded here privately with one
// thread), bit for bit.
//
// usage: dgesdd_native_test <isa> <library> <m> <n> [<m> <n> ...]
//
// <isa>: the instruction set of the native kernels (scalar, avx2 or avx512; the test hook ob033_isa, set before the
// first use; an unsupported one is refused, not replaced).
//
// Output: "library <path> core <OpenBLAS core>" (exit code 3 when the core is not SkylakeX or
// Cooperlake), then one line for each shape, "shape <m> <n>
// info <native> <library> s <mismatches> u <mismatches> vt <mismatches>", then "TOTAL
// <mismatches> mismatches". The matrix of a shape is a fixed pseudo-random one with entries of
// several magnitudes.
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "openblas_native/include/openblas034_native.h"
#include "test_hooks.h"

namespace {

using Svd = void (*)(const char*, const int*, const int*, double*, const int*, double*, double*,
                     const int*, double*, const int*, double*, const int*, int*, int*, std::size_t);

std::vector<double> matrix(int rows, int columns) {
    std::vector<double> values(static_cast<std::size_t>(rows) * columns);
    std::uint64_t state = UINT64_C(0x9e3779b97f4a7c15) ^ (static_cast<std::uint64_t>(rows) << 32) ^
                          static_cast<std::uint64_t>(columns);
    for (std::size_t index = 0; index < values.size(); ++index) {
        state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        const double unit = static_cast<double>(static_cast<std::int64_t>(state >> 11)) * 0x1p-52 - 1.0;
        const double scale = (index % 7 == 0) ? 1e3 : (index % 5 == 0 ? 1e-3 : 1.0);
        values[index] = unit * scale;
    }
    return values;
}

long mismatches(const std::vector<double>& a, const std::vector<double>& b) {
    long count = 0;
    for (std::size_t index = 0; index < a.size(); ++index)
        if (std::memcmp(&a[index], &b[index], sizeof(double)) != 0) ++count;
    return count;
}

int run(Svd svd, int m, int n, std::vector<double>& s, std::vector<double>& u, std::vector<double>& vt) {
    const int minimum = m < n ? m : n;
    std::vector<double> a = matrix(m, n);
    s.assign(minimum, 0.0);
    u.assign(static_cast<std::size_t>(m) * minimum, 0.0);
    vt.assign(static_cast<std::size_t>(minimum) * n, 0.0);
    std::vector<int> iwork(8 * static_cast<std::size_t>(minimum));
    const char job = 'S';
    double query = 0.0;
    int lwork = -1, info = 0;
    svd(&job, &m, &n, a.data(), &m, s.data(), u.data(), &m, vt.data(), &minimum, &query, &lwork,
        iwork.data(), &info, 1);
    if (info != 0) return info;
    lwork = static_cast<int>(query);
    std::vector<double> work(static_cast<std::size_t>(lwork), 0.0);
    svd(&job, &m, &n, a.data(), &m, s.data(), u.data(), &m, vt.data(), &minimum, work.data(), &lwork,
        iwork.data(), &info, 1);
    return info;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc % 2 != 1) return 2;
    tenex_hooks::set("ob033_isa", argv[1]);
    --argc;
    ++argv;
    void* handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
    if (!handle) {
        std::printf("error %s\n", dlerror());
        return 2;
    }
    auto set_threads = reinterpret_cast<void (*)(int)>(dlsym(handle, "openblas_set_num_threads"));
    auto core = reinterpret_cast<const char* (*)()>(dlsym(handle, "openblas_get_corename"));
    const Svd reference = reinterpret_cast<Svd>(dlsym(handle, "dgesdd_"));
    if (!set_threads || !reference) return 2;
    set_threads(1);
    const char* name = core ? core() : "unknown";
    std::printf("library %s core %s\n", argv[1], name);
    // (the reference order is that of the SkylakeX kernels; with others there is nothing to compare)
    if (std::strcmp(name, "Cooperlake") != 0 && std::strcmp(name, "SkylakeX") != 0) return 3;
    long total = 0;
    for (int arg = 2; arg + 1 < argc; arg += 2) {
        const int m = std::atoi(argv[arg]), n = std::atoi(argv[arg + 1]);
        std::vector<double> s1, u1, v1, s2, u2, v2;
        const int info1 = run(&tnx_ob034::dgesdd, m, n, s1, u1, v1);
        const int info2 = run(reference, m, n, s2, u2, v2);
        const long ms = mismatches(s1, s2), mu = mismatches(u1, u2), mv = mismatches(v1, v2);
        total += ms + mu + mv + (info1 != info2);
        std::printf("shape %d %d info %d %d s %ld u %ld vt %ld\n", m, n, info1, info2, ms, mu, mv);
        std::fflush(stdout);
    }
    std::printf("TOTAL %ld mismatches\n", total);
    return 0;
}
