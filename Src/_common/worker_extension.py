"""Named, read-only inspection RPC; no callable/pickle serialization needed."""

class OuroInspection:
    def inspect_ouro_model(self):
        model = self.model_runner.get_model()
        return {
            'exit_norms': len({n.weight.data_ptr() for n in [*getattr(model.model,"loop_norms",()),model.model.norm]}),
            'model_class': type(model).__module__ + '.' + type(model).__name__,
            'total_ut_steps': model.model.total_ut_steps,
            'physical_layers': len(model.model.layers),
            'kv_attention_slots_per_layer': len(model.model.layers[0].self_attn.attn),
        }
