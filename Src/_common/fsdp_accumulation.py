"""Apply sync_each_batch to Transformers Trainer's explicit no_sync call on FSDP1."""
from contextlib import nullcontext
from torch.distributed.fsdp import FullyShardedDataParallel


def keep_gradients_sharded(accelerator, *, sync_each_batch):
    if sync_each_batch is not True:
        raise ValueError('This mode requires sync_each_batch=True')
    counts = {'accumulation_microbatches_with_sharded_reduction': 0}

    def no_sync(model):
        # Each backward reduces and shards its own gradients. Trainer still takes
        # one optimizer step only after the whole accumulation group is complete.
        if not isinstance(model, FullyShardedDataParallel):
            raise TypeError(f'Expected the FSDP1-wrapped training model, got {type(model)}')
        counts['accumulation_microbatches_with_sharded_reduction'] += 1
        return nullcontext()

    accelerator.no_sync = no_sync
    return counts
