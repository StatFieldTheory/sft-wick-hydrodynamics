# Reading the published figures

Both tables come from the PNGs in the [arXiv v1 source archive](https://arxiv.org/src/2612.39659v1) for [Lira-Solanilla et al.](https://arxiv.org/abs/2612.39659v1). They contain approximate plot readings. The original simulation data and uncertainties are unavailable here.

## Figures 2 and 3

[black_lines.csv](black_lines.csv) records 39 points per black theory curve, including the axis multipliers. To regenerate it from the project root, run

```sh
python digitize.py /path/to/2612.39659v1.tar.gz
```

[digitize.py](../digitize.py) verifies the PNG hashes, maps ticks to values and takes a three-column median at $r=0.01+0.0245j$ for $j=1,\ldots,39$. Where the green curve obscures one edge, the script estimates the center using the black line's width of about seven pixels. One vertical pixel represents roughly $3.27\times10^{-5}$ (2a), $1.51\times10^{-5}$ (2b) or $2.29\times10^{-4}$ (3).

## Figure 1

[fig1_pixels.csv](fig1_pixels.csv) records marker centers read manually from the top left of `cn_asymm.png` (1527 × 1699). Blank cells mark obscured points.

Source PNG SHA256 `4ed9a652facdaac5a423caf1d4373865151dbccd2170af116e9fc59359b2bdfb`.

| Quantity | Axis conversion |
|---|---|
| Time | $\log_{10}t=(x-189.5)/294.3$ |
| Dipole | $\log_{10}\lvert c_k\rvert=-1-(y_k-84.5)/147.8$ |
| Quadrupole | $\log_{10}\lvert c_k\rvert=-1-(y_k-909.5)/164$ |

The [dashed guides](../figures/decay.pdf) use the exponents in Eq. (9). Each vertical offset matches the mean log amplitude after removing the predicted slope at $t\ge10^3$.
