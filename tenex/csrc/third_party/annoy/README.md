# Spotify Annoy 1.17.3

This directory contains the two header files of Annoy that the native Monocle 3
compatibility path compiles (`trajectory/monocle3_graph/annoy_knn.cpp`) and the
Annoy license. They are copies of the files of the official Annoy 1.17.3
release; `kissrandom.h` and `LICENSE` are unmodified. `annoylib.h` has two
comments shortened, and on Windows (MSVC and MinGW) its memory-mapped index
paths (`on_disk_build`, `load` and the remap of an on-disk build) are compiled
out and refuse, so that it needs no `mman.h`; its other code is unchanged.
TENEX builds its indexes in memory only.

Upstream project: https://github.com/spotify/annoy

Release: tag `v1.17.3` (annotated tag object
`aa303a297a455ce22af1be5270a4a7baee861ddf`, commit
`75429e5dc930754698f1d37c44ea189a7521c7a3`, "Version 1.17.3", 2023-06-14).

Release source archive: https://github.com/spotify/annoy/archive/refs/tags/v1.17.3.tar.gz
(SHA256 `c121d38cacd98f5103b24ca4e94ca097f18179eed3037e9eb93ad70ec1e6356e`;
the commit id recorded in the archive is the tag commit above).

Files (path in the release, SHA256):

- `annoylib.h` from `src/annoylib.h`,
  SHA256 `9b787062093bb5cd276a803935e70814bffd88665c02eaa353ceef3c47d046ad`
  (the copy here, with the changes above: SHA256 `cd8071abb98efc6e338322bb2da6d4066bbc0e25a3bd582b75f522b2ff74f53d`)
- `kissrandom.h` from `src/kissrandom.h`,
  SHA256 `45dcfd94a43bdad3c4ed7a3a5d210b99db8377d429c61becc08fc93a6e08cf15`
- `LICENSE` from `LICENSE`,
  SHA256 `57d48dc5d1db768bf5606301138a9d5d6216afff57c51f9e672b4750106804b2`

The release declares the random number generators of `kissrandom.h` in
namespace `Annoy`, so the wrapper names the generator `Annoy::Kiss64Random`.

TENEX files that compile or adapt Annoy code (each modified file states its
changes, Apache License 2.0 section 4(b)):

- `tenex/csrc/trajectory/monocle3_graph/annoy_knn.cpp`: compiles the headers
  above; modified query code (`QueryIndex::query`, adapted from
  `AnnoyIndex::_get_all_nns`)
- `tenex/csrc/trajectory/monocle3_graph/annoy_build.cpp`, `annoy_build.h`:
  modified build code (`AnnoyIndex::build`, `thread_build`, `_make_tree`,
  `two_means` and `Kiss64Random`, adapted for 32-bit ids, binary32 values, the
  Euclidean metric and two dimensions)
- `tenex/csrc/monocle3_cuda.cu` (`annoy_search_kernel`,
  `annoy_search_warp_kernel`): modified query code for the GPU
- `tenex/csrc/trajectory/monocle3_cells/angular_index.cpp`: compiles the
  headers above with the angular metric
- `tenex/csrc/monocle3_cells_cuda.cu` (`angular_index_kernel`): modified query
  code for the GPU and the angular metric

The list and the changes are also in entry 14 of `THIRD_PARTY_NOTICES`.

Annoy is licensed under the Apache License, Version 2.0 (`LICENSE`). The
release contains no NOTICE file.
