/* Native symmetric Ritz ordering/shift selection. ARNAUD dsgets/dsortr
 * operation order, re-expressed with zero-indexed native CPU/CUDA buffers.
 * See NOTICE.txt. No external library is linked into this implementation.
 */
#pragma once
#include "projected.h"

namespace tnx_dpt_dense {
DPT_HD inline bool out_of_order(int which, double left, double right) {
    switch (which) {
        case 0: return fabs(left) > fabs(right);
        case 1: return fabs(left) < fabs(right);
        case 6: return left > right;
        case 7: return left < right;
        default: return false;
    }
}

DPT_HD inline void shell_pairs(int which, int count, double *key, double *value) {
    for (int gap = count / 2; gap > 0; gap /= 2) {
        for (int current = gap; current < count; ++current) {
            for (int left = current - gap; left >= 0 && out_of_order(which, key[left], key[left+gap]); left -= gap) {
                double saved = key[left]; key[left] = key[left+gap]; key[left+gap] = saved;
                saved = value[left]; value[left] = value[left+gap]; value[left+gap] = saved;
            }
        }
    }
}

DPT_HD inline int select_shifts(int which, int exact_shifts, int kept, int removed,
                                double *ritz, double *bounds, double *shifts) {
    if ((which != 0 && which != 1 && which != 6 && which != 7 && which != 8) ||
        (exact_shifts != 0 && exact_shifts != 1) || kept < 1 || removed < 0 || kept > INT_MAX-removed) return -1;
    if (!ritz || !bounds || (removed && !shifts)) return -2;
    for (int i = 0; i < kept+removed; ++i)
        if (!std::isfinite(ritz[i]) || !std::isfinite(bounds[i])) return -3;
    if (which == 8) {
        shell_pairs(6, kept+removed, ritz, bounds);
        const int lower_half = kept/2;
        const int count = lower_half < removed ? lower_half : removed;
        const int offset = lower_half > removed ? lower_half : removed;
        for (int i = 0; i < count; ++i) {
            double saved = ritz[i]; ritz[i] = ritz[offset+i]; ritz[offset+i] = saved;
            saved = bounds[i]; bounds[i] = bounds[offset+i]; bounds[offset+i] = saved;
        }
    } else {
        shell_pairs(which, kept+removed, ritz, bounds);
    }
    if (exact_shifts && removed) {
        shell_pairs(1, removed, bounds, ritz);
        for (int i = 0; i < removed; ++i) shifts[i] = ritz[i];
    }
    return 0;
}
}  // namespace tnx_dpt_dense
