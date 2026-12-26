# RBMO microgrid dispatch: code and data

Code and data for the manuscript *"An Intelligent Hybrid Optimization-Control Framework for Efficient Renewable Energy Management in AC Microgrids"* (under review, Scientific Reports).

The code implements a 24-hour economic-dispatch problem for an AC microgrid (PV, wind, battery, grid, hourly tariffs), the Red-Billed Blue Magpie Optimizer (RBMO), three baseline algorithms (PSO, GA, SSA) and a dynamic-programming reference optimum. Every number, figure and table in Section 4 of the manuscript is produced by these scripts.

## Files

| File | Purpose |
|---|---|
| `rbmo_microgrid.py` | Microgrid model, generation of all input profiles, RBMO, PSO, GA, SSA, and the experiment driver (30 seeded runs, population-size sensitivity, Mann-Whitney tests). Writes `results.json` and `hist_rbmo.npy`. |
| `dp.py` | Dynamic-programming reference optimum of the same problem (about -287.35 euro-cents). |
| `gen.py` | Generates Figures 5-16 (`figs/`) and `stats.json` (best-run time series) from the results. |
| `results.json` | All numerical results: per-run costs and times, sensitivity runs, comparison statistics, p-values. |
| `stats.json` | Time series and summary values of the best RBMO run (Figures 8-14, Table 3). |
| `hist_rbmo.npy` | Best-so-far cost history of the 30 RBMO runs (Figure 16). |
| `figs/` | The figures of the manuscript. |

## Requirements

Python 3.12 (tested) with `numpy`, `scipy`, `matplotlib` and `pillow` (`pip install -r requirements.txt`). No special hardware is needed.

## Reproduce

```bash
python rbmo_microgrid.py   # about 1-2 minutes on one CPU core; writes results.json and hist_rbmo.npy
python dp.py               # prints the reference optimum
python gen.py              # writes figs/ and stats.json
```

Random seeds are fixed (seeds 1-30 for the runs, seed 2026 for the wind profile), so the costs in `results.json` are reproduced exactly with the same NumPy version. Computation times depend on the machine.

## Main settings

24-hour horizon, 1-hour step, 24 decision variables (hourly battery power, kW); population 30, 200 iterations (6,000 evaluations per run) for all algorithms; 30 independent runs per algorithm; constraint handling by hour-by-hour SoC repair plus a penalty of 1e4 on residual terminal-SoC mismatch and grid-limit violation. Full parameter lists are in Tables 2, 3a and 4a of the manuscript.

## Headline results (30 runs, net daily operating cost, euro-cents; negative = net revenue)

| Method | Mean +/- SD | Best | Worst |
|---|---|---|---|
| RBMO | -285.26 +/- 1.07 | -286.58 | -282.29 |
| PSO | -285.55 +/- 3.78 | -287.52 | -267.08 |
| GA | -286.98 +/- 0.56 | -287.51 | -286.37 |
| SSA | -286.08 +/- 1.56 | -287.52 | -279.11 |

No battery dispatch: -246.88. Dynamic-programming reference: -287.35.

## Important notes

- All input profiles (PV, wind, load, tariffs) are **constructed by the code** to match the power and price ranges in the manuscript; they are not measurements of a real site. No external or third-party data are used.
- The study evaluates the RBMO scheduling layer only. The PHNN component described in the manuscript is not implemented or evaluated here.
- Parts of the code and text were drafted with the help of generative AI (Claude, Anthropic); the authors reviewed and verified the code and results.

## License

MIT (see `LICENSE`).
