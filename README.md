# ThermoOptima

[Open the interactive dashboard](https://thermooptima-lakshya.vercel.app/)

How much fresh steam can a three-stage evaporator save by reusing heat from its outgoing product? ThermoOptima models the concentration of 1,000 kg/h of sodium hydroxide solution from 32% to 48% by mass.

## Try it

Open **Optimiser**, leave the feed at 60°C and final pressure at 8 kPa, and select **Optimise steam**. Change the preheater area limit and run again.

| Simulated design | Fresh steam | Reduction |
| --- | ---: | ---: |
| Flash recovery alone | 234.91 kg/h | Baseline |
| Two preheaters, 4 m² limit | 169.22 kg/h | 27.96% |
| Two preheaters, 6 m² limit | 163.58 kg/h | 30.36% |

The solver scales the two preheaters together within the available area and tuned design limits. The cost calculator estimates annual savings and payback using editable prices.

## Engineering and machine learning

- [Python API](api/engine.py) solves mass and energy balances with SciPy and IAPWS steam properties.
- [Dashboard](index.html) shows an animated flow diagram, design comparisons, costs and a separate linear regression estimate.
- [Research](research/README.md) includes notebooks, simulated data, design studies and model evaluation. The regression achieved a mean absolute error of 2.61 kg/h on 123 held-out simulations with the original evaporator area split.

These are simulation results. Factory performance and savings require independent validation. The application does not control equipment.

## Run locally

With Python 3.12 and the Vercel CLI installed, run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
vercel dev
```

Open the URL printed by the CLI. Check the solver at `/api/engine?mode=health`. The frontend and API share one origin.

Team Lakshya · ChemSolveX
