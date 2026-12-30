def register():
    from vllm import ModelRegistry
    for name in ("PerfLoopV2Dense", "PerfLoopV2Hybrid"):
        if name not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(name, f"loop_v2_vllm:{name}")
