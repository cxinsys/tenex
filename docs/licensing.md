# Licensing

You can use, modify and distribute the original TENEX code and documentation
in commercial products and services under the
[Apache License, Version 2.0](https://github.com/cxinsys/tenex/blob/v0.2.1dev/LICENSE).
No license fee or separate agreement with the TENEX author is required.
Check the license included with your copy. In particular, the
[previously published wheels](https://github.com/cxinsys/tenex/blob/v0.2.1/LICENSE)
in the installation examples retain their original non-commercial terms.
You can build a wheel from this Apache-licensed source tree.

## Redistributing TENEX

When shipping TENEX or a modified version, include the Apache license,
retain the applicable copyright and attribution notices, and mark files
you changed. The distribution includes
[NOTICE](https://github.com/cxinsys/tenex/blob/v0.2.1dev/NOTICE) and
[THIRD_PARTY_NOTICES](https://github.com/cxinsys/tenex/blob/v0.2.1dev/THIRD_PARTY_NOTICES).
Keep both with the software. See
[section 4 of Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
for the redistribution conditions.

## Third-party components

Third-party files and portions of code retain their own licenses.
The installed `tenex/THIRD_PARTY_NOTICES` lists their sources, changes
and license texts. The package metadata lists multiple licenses because
the distribution includes code from several projects.

| Component | Terms | Location in the installed package |
| --- | --- | --- |
| Eigen | MPL-2.0 and the permissive notices listed in entry 23 | `tenex/csrc/third_party/eigen/` |
| Spectra | MPL-2.0, including the modified `ArnoldiOp.h` | `tenex/csrc/third_party/spectra/` |
| Annoy | Apache-2.0, with changes described in entry 14 | `tenex/csrc/third_party/annoy/` |

If you redistribute binaries containing MPL-covered code, make the
corresponding source files, including your changes to them, available
under MPL-2.0 and tell recipients where to find them. TENEX ships those
headers in the directories above. Keep them accessible if you repackage
the wheel. Independent files that only use these headers can keep their
own license. See [MPL-2.0, sections 3.1 through 3.4](https://www.mozilla.org/en-US/MPL/2.0/#responsibilities).

## Example data

The software license does not grant rights to third-party datasets.
The wheel and Python source distribution exclude the benchmark data.
For the repository examples, check the
[data sources and reuse terms](https://github.com/cxinsys/tenex/blob/v0.2.1dev/data/README.md#data-reuse)
or use your own data.
