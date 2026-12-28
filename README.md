# Implied Volatility Surface Reconstruction

Fills in missing implied volatility (IV) values for NIFTY 50 options. Built for the Finance Club, IIT Roorkee, Open Projects 2026.

## How it works

Each timestamp is handled on its own, and calls and puts are handled separately:

1. Convert each strike `K` to log-moneyness, `ln(K / S)`, where `S` is the price of the underlying.
2. Fit a linear spline through the IVs known at that timestamp.
3. Read the missing IVs from the spline. Beyond the known strikes, continue the slope of the last segment.
4. Limit the results to between 0.01 and 6.0, to avoid impossible values at the edges.

Only data from the same timestamp is used, so there is no look-ahead bias.

## Files

| File | What it is |
|---|---|
| `final_detailed_notebook.ipynb` | The full method, with explanations |
| `submission_log_moneyness_extrapolate.csv` | The predictions submitted to the competition |

## Run it

The competition dataset isn't included. Save it as `dataset.csv` next to the notebook, then:

```bash
pip install pandas numpy scipy jupyter
jupyter notebook final_detailed_notebook.ipynb
```

## Built with

Python, Pandas, NumPy, SciPy
