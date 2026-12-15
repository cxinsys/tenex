# FastTENET

Upstream: https://github.com/cxinsys/fasttenet, commit `12b0903ec80793ea6af478828ebbf9d27e199666`.

License: BSD-3-Clause (Copyright (c) 2024, Complex Intelligent Systems Lab.).

Files in this directory:

- `LICENSE`: verbatim copy of `LICENSE` of the repository at the commit above (SHA256 `31da1ce05d08412ba7a06be397d10200f439ca82cd57656be969b4c9e6c2ee1a`)
- `README.md`: this file

Upstream source files followed (SHA256):

- `fasttenet/utils/fileio.py` `271a4dca9538f59c2bad554755f60346a406289aede9d0ed319973bd6a4ed9d6`
- `fasttenet/utils/utils.py` `b7646d169da695fb98d58de58692139e13313272123c4c1f2c72e293581bbecc`
- `fasttenet/fasttenet.py` `6ccda5a2586160c6ed4a0c34607345e1cd89cd08958e94a253cccf2eb6444d96`
- `fasttenet/inference/inference.py` `63011cd6e0e936dba850c4940ea34c4ad56b68ec3397671f18038d78eb35ea9b`

TENEX files that follow the code of this project:

- `tenex/utils.py`: `load_exp_data`, `load_time_data` and `get_device_list` (`fasttenet/utils/fileio.py`, `fasttenet/utils/utils.py`)
- `tenex/preprocess.py`: `align_data`, the cells of one branch in the order of their pseudotime (`fasttenet/utils/utils.py`)
- `tenex/transferentropy.py`: the indices of the sources from their names (`np.intersect1d` in `fasttenet/fasttenet.py`)
- `tenex/inference/netweaver.py`: the name of the `NetWeaver` class and its `fdr` default of 0.01 (`fasttenet/inference/inference.py`)

The discretizers that FastTENET calls come from MATE (`tenex/csrc/third_party/mate`). No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. The notice is entry 13 of `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).
