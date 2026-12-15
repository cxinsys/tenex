"""The registry of the stages of the launch reserve that the extensions of the package share in one process
(tenex/csrc/kernel_stack_stage.h StageRegistry): for each CUDA device and kernel group, the stages of every thread of
every extension that count the group there, and the stack frame of its kernels. An extension puts the registry here
when it loads, or takes the one that another extension put here (kernel_stack_bindings.h join_stage_registry), so
that the plans of one extension count the groups that the stages of another launch on the same device: their launches
raise the stack limit of that device too. ``registries`` maps the name of the layout of a registry to its capsule;
the registry lives for the process."""
registries = {}
