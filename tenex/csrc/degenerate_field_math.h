// The arithmetic of the field F_(p^2) = F_p[w] / (w^2 - nu) of the pooled group of the exact filter (degenerate_field.h
// on the CPU, degenerate_field.cuh on a GPU): the same integer operations on the host and the device.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define DF_HD __host__ __device__
#else
#define DF_HD
#endif

namespace degenerate_field {

struct Element {
    int64_t a, b;
};

DF_HD inline int64_t reduce(int64_t v, int64_t p) {
    const int64_t r = v % p;
    return r < 0 ? r + p : r;
}

DF_HD inline Element mul(Element x, Element y, int64_t p, int64_t nu) {
    // residues below p < 2^20: every product below 2^40, nu b d below 2^60
    return {reduce(x.a * y.a + nu * (x.b * y.b % p), p), reduce(x.a * y.b + x.b * y.a, p)};
}

DF_HD inline Element sub(Element x, Element y, int64_t p) {
    return {reduce(x.a - y.a, p), reduce(x.b - y.b, p)};
}

DF_HD inline bool zero(Element x) {
    return x.a == 0 && x.b == 0;
}

DF_HD inline int64_t power(int64_t x, int64_t e, int64_t p) {
    int64_t out = 1, base = reduce(x, p);
    while (e) {
        if (e & 1) out = out * base % p;
        base = base * base % p;
        e >>= 1;
    }
    return out;
}

// (a + b w)^-1 = (a - b w) / (a^2 - nu b^2): the norm is not 0 for a nonzero element (nu is a nonresidue)
DF_HD inline Element inverse(Element x, int64_t p, int64_t nu) {
    const int64_t norm = reduce(x.a * x.a - nu * (x.b * x.b % p), p);
    const int64_t inv = power(norm, p - 2, p);
    return {x.a * inv % p, reduce(-x.b * inv, p)};
}

// The determinant of an l x l matrix (row major) by Gaussian elimination in F_(p^2), in place: 0 or not 0 only.
DF_HD inline bool singular(Element* M, int l, int64_t p, int64_t nu) {
    for (int k = 0; k < l; ++k) {
        int pick = -1;
        for (int r = k; r < l; ++r)
            if (!zero(M[r * l + k])) {
                pick = r;
                break;
            }
        if (pick < 0) return true;
        if (pick != k)
            for (int j = 0; j < l; ++j) {
                const Element t = M[k * l + j];
                M[k * l + j] = M[pick * l + j];
                M[pick * l + j] = t;
            }
        const Element inv = inverse(M[k * l + k], p, nu);
        for (int r = k + 1; r < l; ++r) {
            if (zero(M[r * l + k])) continue;
            const Element f = mul(M[r * l + k], inv, p, nu);
            for (int j = k; j < l; ++j) M[r * l + j] = sub(M[r * l + j], mul(f, M[k * l + j], p, nu), p);
        }
    }
    return false;
}

// M[a][b] = sum over c of u[a, c] y[b, c] in F_(p^2) (l x l): four sums of m products below 2^40 each (m < 2^20),
// below 2^60, reduced once.
DF_HD inline void pair_matrix(const int64_t* ua, const int64_t* ub, const int64_t* ya, const int64_t* yb, int l,
                              int64_t m, int64_t p, int64_t nu, Element* M) {
    for (int a = 0; a < l; ++a)
        for (int b = 0; b < l; ++b) {
            int64_t aa = 0, bb = 0, ab = 0, ba = 0;
            for (int64_t c = 0; c < m; ++c) {
                aa += ua[a * m + c] * ya[b * m + c];
                bb += ub[a * m + c] * yb[b * m + c];
                ab += ua[a * m + c] * yb[b * m + c];
                ba += ub[a * m + c] * ya[b * m + c];
            }
            M[a * l + b] = {reduce(aa % p + nu * (bb % p), p), reduce(ab % p + ba % p, p)};
        }
}


// The left null space of W (m x q, row major, the parts a and b) in F_(p^2) when W has rank q: l = m - q rows u with
// u W = 0, from the reduced row echelon form of W^T (q x m): a free column fc gives u[fc] = 1 and u[pivot of row r] =
// -A[r, fc]. Returns false (u untouched) when the rank is below q. work: 2 q m elements.
DF_HD inline bool left_null(const int64_t* wa, const int64_t* wb, int64_t m, int64_t q, int64_t p, int64_t nu,
                            Element* A, int64_t* pivot, int64_t* ua, int64_t* ub) {
    for (int64_t r = 0; r < q; ++r)
        for (int64_t c = 0; c < m; ++c) A[r * m + c] = {reduce(wa[c * q + r], p), reduce(wb[c * q + r], p)};
    int64_t rank = 0;
    for (int64_t j = 0; j < m && rank < q; ++j) {
        int64_t pick = -1;
        for (int64_t r = rank; r < q; ++r)
            if (!zero(A[r * m + j])) {
                pick = r;
                break;
            }
        if (pick < 0) continue;
        if (pick != rank)
            for (int64_t c = 0; c < m; ++c) {
                const Element t = A[rank * m + c];
                A[rank * m + c] = A[pick * m + c];
                A[pick * m + c] = t;
            }
        const Element inv = inverse(A[rank * m + j], p, nu);
        for (int64_t c = 0; c < m; ++c) A[rank * m + c] = mul(A[rank * m + c], inv, p, nu);
        for (int64_t r = 0; r < q; ++r) {
            if (r == rank || zero(A[r * m + j])) continue;
            const Element f = A[r * m + j];
            for (int64_t c = 0; c < m; ++c) A[r * m + c] = sub(A[r * m + c], mul(f, A[rank * m + c], p, nu), p);
        }
        pivot[rank++] = j;
    }
    if (rank < q) return false;
    const int64_t l = m - q;
    int64_t a = 0, r = 0;
    for (int64_t fc = 0; fc < m && a < l; ++fc) {
        if (r < q && pivot[r] == fc) {
            ++r;
            continue;
        }
        for (int64_t c = 0; c < m; ++c) ua[a * m + c] = ub[a * m + c] = 0;
        ua[a * m + fc] = 1;
        for (int64_t k = 0; k < q; ++k) {
            const Element v = A[k * m + fc];
            ua[a * m + pivot[k]] = reduce(-v.a, p);
            ub[a * m + pivot[k]] = reduce(-v.b, p);
        }
        ++a;
    }
    return true;
}

}  // namespace degenerate_field
