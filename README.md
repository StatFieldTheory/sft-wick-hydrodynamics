# Three-time density correlations with sft-wick

Swapping the two time intervals leaves the three-point density correlation unchanged in thermal equilibrium. For the two skewed initial states, the order matters.

This example reconstructs the black theory curves in Figs. 2–3 of [Lira-Solanilla et al.](https://arxiv.org/abs/2612.39659v1) **with a separate fit for each panel**. [sft-wick](https://github.com/StatFieldTheory/sft-wick) counts the Wick contractions. [hydro.py](hydro.py) integrates the four surviving terms.

![Thermal and skewed three-time correlations with residuals from the published curves](figures/three_time.png)

## Run it

Use Python 3.10+ in a fresh environment. From the project directory, run

```sh
python -m pip install -r requirements.txt
sft-wick run triad.yaml
python run.py
```

- [triad.yaml](triad.yaml) evaluates one illustrative Fourier triangle. Expect `-0.109728`.
- [run.py](run.py) reads [config.yaml](config.yaml) and writes [the curves](figures/three_time.pdf), [Fig. 1 slope guides](figures/decay.pdf) and [numerical checks](figures/summary.csv) to `figures/`.

## What the fit tells us

The authors measured transport coefficients from two-point data. Those inputs were unavailable, so we fit 10 points on each theory curve and checked the other 29. They agree within one image pixel. This checks the shape only. We did not independently verify the amplitudes or rerun the simulations.

**Can one set of coefficients describe both dipole panels?** At $t_1/t_2=0.5$, the Fig. 2a fit gives $\bar t^{1/2}c_3=0.01431$ for Fig. 2b. The published curve reads about 0.00178. The [comparison](figures/transfer.pdf) depends on the assumed spin and normalization.

To try measured coefficients, copy `config.yaml` to `my.yaml`, set `transport: supplied` and fill in `D` and `d_log_D` for each family. Then run `python run.py --config my.yaml --out supplied`.

[Derivation and tests](METHODS.md) · [Data sources](data/README.md) · [sft-wick paper](https://arxiv.org/abs/2606.19480)
