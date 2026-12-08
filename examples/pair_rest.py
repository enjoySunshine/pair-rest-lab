import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor

def fmt(v):
    fv = float(v)
    if fv != fv:
        return "nan"
    if fv == 0.0:
        return "0.000000"
    return f"{fv:.6f}"

def show(tag, a, b):
    x = Tensor([a])
    y = Tensor([b])
    r = x.fmod(y)
    print(tag, "y", fmt(r.item()), "dtype", r.dtype, "n", 1)

if __name__ == "__main__":
    show("odd", 5.0, 3.0)
    show("tie", 6.0, 4.0)
    show("neg", -5.0, 3.0)
    show("half", 1.0, 2.0)
    show("even", 4.0, 2.0)
    show("zero", 0.0, 5.0)
