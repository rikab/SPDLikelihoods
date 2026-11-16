# Getting More Power from Bump Hunts for Free with Weights

Code for *Getting More Power from Bump Hunts for Free with Weights* by Rikab Gambhir, Radha Mastandrea, and Jesse Thaler (arXiv link coming soon). Instead of cutting on a signal-vs-background discriminant, we use it as an event weight, which boosts significances considerably.

![LHCO median significance](thumbnail.png)

## Installation

```bash
pip install git+https://github.com/rikab/SPDLikelihoods
```

or `pip install -e .` from a clone. The core needs only numpy and scipy; `pip install -e ".[bdt,lhco]"` adds what `run_toys.py` and `run_lhco.py` need.

## Usage

The main workhorse is `calc_test_statistic` in `spdlikelihoods/stats.py`. It takes the events, per-event weights (`None` for the unweighted test), and the binning, and returns a test statistic with a dictionary of fit results:

```python
import numpy as np
from spdlikelihoods import calc_test_statistic

# mock data (mass m , feature x) 
background = np.random.uniform(-1, 1, (10000, 2))
signal = np.random.normal([0, 1], 0.05, (300, 2))
data = np.concatenate([background, signal])

# 50 mass bins with SR in middle
bins = np.linspace(-1, 1, 51)
bin_info = {"bins": bins, 
            "bin_centers": (bins[1:] + bins[:-1]) / 2, 
            "middle_bin_indices": np.arange(20, 30), 
            "middle_bin_edges": bins[20:31]}

# mock weights growing with x
weights = np.exp(1 * data[:, 1])

# Poisson, cut, and weighted tests
poisson = calc_test_statistic(data, None, bin_info, null_x0=(200, 0), N_lambda=5)[1]

mask = data[:,1] > 0.5
cut = calc_test_statistic(data[mask], None, bin_info, null_x0=(200 * np.mean(mask), 0), N_lambda=5)[1]

weighted = calc_test_statistic(data, weights, bin_info, null_x0=(200 * np.mean(weights), 1), N_lambda=5)[1]

print(poisson["t"], cut["t"], weighted["t"])
```

## Citation

```bibtex
@article{Gambhir:2026,
    author = "Gambhir, Rikab and Mastandrea, Radha and Thaler, Jesse",
    title = "{Getting More Power from Bump Hunts for Free with Weights}",
    eprint = "XXXX.XXXXX",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    year = "2026"
}
```
