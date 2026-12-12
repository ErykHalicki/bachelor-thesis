"""CSVs for the report's figures (measured values, tokens per second)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "projects/paper-figures"))
import figdata

here = Path(__file__).parent / "data"
a100_len = [1.024, 4.096, 8.192, 16.384, 32.768, 65.536]
a100_train = [1412.0, 3087.3, 3400.9, 3048.4, 2301.1, 1767.3]
a100_fwd = [4286.1, 9024.6, 9680.1, 9015.2, 7241.6, 7923.7]
pc = {"len": [1.024, 4.096, 8.192, 16.384, 24.576], "train": [234.6, 465.5, 511.1, 534.6, 492.5],
      "fwd": [594.4, 1859.0, 2238.3, 1410.7, 1307.6]}
figdata.curve(here / "a100_train.csv", a100_len, [a100_train])
figdata.curve(here / "a100_fwd.csv", a100_len, [a100_fwd])
figdata.curve(here / "pc_train.csv", pc["len"], [pc["train"]])
figdata.curve(here / "pc_fwd.csv", pc["len"], [pc["fwd"]])
