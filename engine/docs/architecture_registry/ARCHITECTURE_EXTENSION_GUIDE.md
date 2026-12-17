# Adding an architecture extension

Architecture descriptors and validation are under `core/architecture`. Static extensions use `IArchitectureExtension`; dynamic libraries and arbitrary plugin loading are not supported.

## Steps

1. Add a strongly typed `ModelArchitecture` value and a descriptor with exact GGUF identifiers, family, known execution requirements, metadata schema, variants, limitations, and evidence.
2. Implement `IArchitectureExtension::validate_metadata()` and `validate_tensors()` using the existing `MetadataMap` and `TensorDescriptor` views. Return `NotImplemented` for tensor structures that are not actually known.
3. Register the extension with an unfrozen `ArchitectureRegistry` using `register_extension()`. Registration rejects duplicate architecture values, identifiers, and invalid `NativeValidated` descriptors. Freeze the registry before inference.
4. Add registry, detection, validation, operator, and rejection tests.
5. Promote to `NativePartial` only when a real native implementation exists. Promote to `NativeValidated` only after real-checkpoint inference and numerical validation, with checkpoint and test evidence in the descriptor.
6. Regenerate `compatibility.json` with `BhramaEngine.exe --dump-compatibility-json` and update the architecture and testing guides.

## Runtime boundary

The current native runtime is a monolithic `TransformerEngine` specialized for dense Qwen layouts. It does not expose an `IModelRuntime` factory. This phase therefore adds a static descriptor and validation extension interface, but does not pretend an extension can execute a model by itself. A later runtime modularization should introduce a shared runtime contract and connect descriptor-selected factories without adding architecture-specific branches to unrelated inference code.

Do not add an architecture identifier to the native allow-list unless its complete execution path exists. Do not use metadata recognition, or synthetic tensors as native validation evidence.
