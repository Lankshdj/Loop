"""Local workaround for mid-epoch resume in this suite's Transformers Trainer."""
import inspect
from itertools import islice
from textwrap import dedent
from types import MethodType


def fix_resumed_epoch(trainer):
    original = trainer._inner_training_loop.__func__
    source = dedent(inspect.getsource(original))
    changes = {
        # Iterate the loader whose sampler already received set_epoch(epoch).
        # Accelerate's reconstructed SkipBatchSampler can reset the sampler epoch.
        'skip_first_batches(epoch_dataloader, steps_trained_in_current_epoch)':
            'islice(epoch_dataloader, steps_trained_in_current_epoch, None)',
        'total_updates = steps_in_epoch // args.gradient_accumulation_steps':
            'total_updates = (steps_in_epoch - steps_skipped) // args.gradient_accumulation_steps',
        'or (step + 1) == steps_in_epoch':
            'or (step + 1 + steps_skipped) == steps_in_epoch',
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise RuntimeError('Unexpected Transformers resume implementation: '+old)
        source = source.replace(old, new)
    scope = dict(original.__globals__, islice=islice)
    exec(compile(source, '<suite Trainer: resumed epoch>', 'exec'),scope)
    trainer._inner_training_loop = MethodType(scope[original.__name__],trainer)
