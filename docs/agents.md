# Automate a TENEX analysis { #tenex-for-ai-coding-agents }

When you write a script or use a coding assistant, specify the input
layout, cell order, estimator, device, and output format. An explicit
contract makes it easier to check that a generated script answers your
question.

<a id="1-what-tenex-is"></a>

## Start with a reproducible request

A request for a first analysis might read as follows.

> Load the four mESC files from `data/mesc` with `tenex.load_scrna`.
> Keep branch 1 and use the supplied transcription factors as sources.
> Compute histogram transfer entropy at lag 1 on the CPU. Save the ten
> highest scoring pairs before DPI trimming as a TSV with named columns.
> Print the number of retained sources and the input shape.

The [mESC walkthrough](mesc.md) implements this request. For your own
analysis, replace the paths and explicitly describe any preprocessing.

<a id="3-installation-and-environment"></a><a id="9-common-pitfalls"></a>

## Check a generated script

1. Check that the interpreter imports `tenex` from the environment where
   you installed `tnx`. Identify the build with [troubleshooting](troubleshooting.md).
2. Inspect the array shape and [axis conventions](inputs.md) before fitting.
   Preserve the mapping between cell identifiers and the ordering vector.
3. Verify direction with the [three-variable example](quickstart.md). Its
   strongest pair is A → B.
4. Compare the number of edges before and after trimming. Keep the
   unmodified scores if you need to try several selectors.
5. Record the input version, source list, estimator settings, cell order,
   and device alongside the [exported file](results.md).

<a id="2-repository-layout"></a><a id="4-public-api-top-level-tenex-structured-submodules"></a><a id="5-how-it-works-3-stage-pipeline"></a><a id="6-notation-used-across-code-docs-and-the-paper"></a>
<a id="7-build-test-and-develop"></a><a id="adding-a-kernel"></a><a id="adding-an-inference-selector-or-transform"></a><a id="8-invariants-and-guardrails-important-for-ai-edits"></a><a id="10-references"></a>

## Find implementation details

For changes to TENEX itself, see the
[repository guide for coding agents](https://github.com/cxinsys/tenex/blob/v0.2.1dev/AGENTS.md).
It covers the [repository layout](https://github.com/cxinsys/tenex/blob/v0.2.1dev/AGENTS.md#2-repository-layout),
[notation](https://github.com/cxinsys/tenex/blob/v0.2.1dev/AGENTS.md#6-notation-used-across-code-docs-and-the-paper),
and [adding kernels or selectors](https://github.com/cxinsys/tenex/blob/v0.2.1dev/AGENTS.md#7-build-test-and-develop).

The [API reference](api.md) lists supported calls. Check the
[release notes](https://github.com/cxinsys/tenex/blob/v0.2.1dev/CHANGELOG.md)
before relying on a feature from a development checkout.
