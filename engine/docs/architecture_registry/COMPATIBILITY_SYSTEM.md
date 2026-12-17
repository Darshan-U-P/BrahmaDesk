# Native route selection

The [registry](ARCHITECTURE_REGISTRY.md) describes recognized families. ArchitectureDetector retains the original identifier for diagnostics. make_compatibility_report checks detection errors, metadata, tensor layout, status and the required CPU operators. Only a complete validated result selects Native. Failure selects None for both modes. Inspection prints the reasons without starting inference. The loader separately validates the mapped payload before executing. CUDA offload uses the same eligibility decision.
