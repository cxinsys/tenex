# scikit-learn compatibility code

TENEX contains native compatibility code for selected behavior
of scikit-learn 1.9.1: the ArgKmin heap replay and chunking in
`pseudotime.cpp` and `pseudotime_cuda.cu`, and the related heap, sorting, and
distance primitives in `pseudotime_common.h` (including the reduced distance
of the scikit-learn trees); the pair values of the exact k-nearest-neighbor
search with the K panels of the scikit-learn dgemm in `knn_cpu/`
(`knn_block.h`, `knn_block_impl.h`, `knn_block.cpp`, `knn_block_scalar.cpp`,
`knn_block_avx2.cpp`, `knn_block_avx512.cpp`); and the k-means discretizer
(`KMeans(n_clusters, random_state=0).fit` of one gene: the k-means++
initialization and the Lloyd iterations of `lloyd_iter_chunked_dense`) in
`native_pipeline_cuda.cu` (`native_kmeans_kernel`), `kmeans_cpu.h` and
`te_cpu.cpp` (`kmeans_labels`).

The reference source is the official scikit-learn 1.9.1 PyPI source archive:

- URL: https://files.pythonhosted.org/packages/d2/eb/eaf5e07fcc0da7149b0e084f24e54edd7441b9a89ce7e034032ae97fe3a0/scikit_learn-1.9.1.tar.gz
- SHA-256: `629cada3e33e2b9bf376cdc7614a47a4140b8aedc1d836579e359736fbd82977`
- Upstream license SHA-256: `50d6a9d340f19ab355609917993114daf5f47e3161067bcf34955bbd05cd9cb0`

This code is derived from the upstream files below. The upstream files and
their SHA-256 values are:

- `sklearn/neighbors/_binary_tree.pxi.tp`: `dc33fc91ded56153c7011fdbf48860b47f704768a40ec03e37c89fb507c06a5c`
- `sklearn/utils/_heap.pyx`: `cab5f256304f96b9c14d28313332b107f998a93dc37a19ae2617e1380ff10d5c`
- `sklearn/utils/_sorting.pyx`: `2954f215b5795a3bd51a7906f5cd28c04325ec3e631dbbba8a4258be0a422b28`

The bundled compatibility implementation is modified for TENEX and does not
create a scikit-learn runtime dependency. The upstream BSD-3-Clause license is
retained verbatim in `LICENSE`.
