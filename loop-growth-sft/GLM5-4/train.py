"""Train a GLM5-4 model with the shared Ouro 801 recipe."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from sft801.train import main
    sys.argv[1:] = ["--variant","glm54",*sys.argv[1:]]
    main()
