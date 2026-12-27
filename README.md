<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cxinsys/tenex/main/tenex/assets/tenex_logo_darkmode.png" />
    <img alt="TENEX" src="https://raw.githubusercontent.com/cxinsys/tenex/main/tenex/assets/tenex_logo_lightmode.png" width="260" />
  </picture>
</p>

**TENEX** computes transfer entropy (TE) on NVIDIA and Apple GPUs to infer gene regulatory
networks from single-cell RNA-seq data.

[Installation](https://github.com/cxinsys/tenex/blob/v0.2.1dev/INSTALL.md) ·
[Documentation](https://cxinsys.github.io/tenex/) ·
[Apache-2.0](https://github.com/cxinsys/tenex/blob/v0.2.1dev/LICENSE) ·
[Third-party notices](https://github.com/cxinsys/tenex/blob/v0.2.1dev/THIRD_PARTY_NOTICES)

## Estimators

| Method | Estimator | Python class |
| --- | --- | --- |
| HTE | Pairwise histogram TE | [`HistogramTE`](https://cxinsys.github.io/tenex/api/#tenexhistogramte) |
| GTE | Pairwise Gaussian TE | [`GaussianTE`](https://cxinsys.github.io/tenex/api/#tenexgaussiante) |
| mHTE | Multivariate histogram TE | [`MultivariateHistogramTE`](https://cxinsys.github.io/tenex/api/#tenexmultivariatehistogramte) |
| mGTE | Multivariate Gaussian TE | [`MultivariateGaussianTE`](https://cxinsys.github.io/tenex/api/#tenexmultivariategaussiante) |

All four estimators run on the CPU or one or more NVIDIA GPUs.

Use **HTE** or **GTE** for cells ordered by pseudotime. **mHTE** and **mGTE**
require repeated measurements of each cell, with counts arranged as
`(cells, time, genes)`.

## Apple Silicon

[Build the Apple wheel and run an example](https://github.com/cxinsys/tenex/blob/v0.2.1dev/docs/apple-silicon.md) with the
standard TENEX API. Choose a [CPU thread budget](https://github.com/cxinsys/tenex/blob/v0.2.1dev/docs/cpu-threads.md) or
[compare CPU, Metal and Core ML](https://github.com/cxinsys/tenex/blob/v0.2.1dev/docs/apple-devices.md) on your data.

## Quick start

After installing the CUDA wheel, start Python in the
[mESC data directory](https://github.com/cxinsys/tenex/tree/v0.2.1dev/data/mesc).

**Order cells by pseudotime**

```python
import tenex as tnx

data = tnx.load_scrna("expression.csv", "pseudotime.txt", "branch.txt")
```

**Compute transfer entropy on the GPU**

```python
scores = tnx.HistogramTE(tau=1)(data, device="cuda")
```

**Select edges from the scores**

```python
result = tnx.FDR()(scores)
print(result.grn.to_edge_list()[:5])
```

**Or infer the network in one call**

```python
result = tnx.infer_network(data, device="cuda")
```
