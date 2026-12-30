"""Build memory-mapped .ids and .index.npy buffers from Data/801/ink/{train,validation}.arrow."""
import argparse
import os
from pathlib import Path

import numpy as np
import pyarrow as pa

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("LOOP_ROOT", REPO_ROOT)).resolve()


def build_index(data_dir: Path):
    for split in ("train", "validation"):
        index = []
        offset = 0
        with (
            pa.memory_map(str(data_dir / (split + ".arrow")), "r") as mmap,
            (data_dir / (split + ".ids.tmp")).open("wb") as out,
        ):
            reader = pa.ipc.open_file(mmap)
            for i in range(reader.num_record_batches):
                batch = reader.get_batch(i)
                lengths = batch.column(2).to_numpy()
                prompts = batch.column(1).to_numpy()
                arr = batch.column(0).flatten().to_numpy()
                assert arr.dtype == np.int32 and len(arr) == sum(lengths)
                arr.tofile(out)
                for n, p in zip(lengths, prompts):
                    index.append((offset, int(n), int(p)))
                    offset += int(n)
        (data_dir / (split + ".ids.tmp")).replace(data_dir / (split + ".ids"))
        np.save(data_dir / (split + ".index.npy"), np.array(index, dtype=np.int64))
        print("inkling", split, len(index), offset, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ASSETS / "Data/801/ink")
    args = ap.parse_args()
    build_index(args.data_dir)


if __name__ == "__main__":
    main()
