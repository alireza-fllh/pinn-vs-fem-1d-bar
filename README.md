# Physics-informed vs data-driven surrogates for a 1D elastic bar

Three neural surrogates of the bar's displacement $u(x, P)$ under a tip load $P$ are compared against a finite-element reference:

- **PINN (physics only):** trained on the governing equation and boundary conditions, without any data;
- **hybrid PINN (data + physics):** the same network and loss, plus a data term;
- **BB (data only):** a black-box MLP fitted to noisy samples of FEM solutions.

The labelled data covers tip loads $P \in [0.2, 1]$, and the physics is enforced on $P \in [0.2, 1.4]$.

**Inside the data range:** at the reference setting (40 load cases, 40 samples each, noise $\sigma = 0.02$), both physics-informed models are 4–12× more accurate than the black box. On noise-free data, all three are comparable.

**At $P = 1.2$, beyond the data:** the black box's error rises to $6 \times 10^{-2}$. The physics-informed models stay at $2 \times 10^{-3}$, because the equations need no labels and can be enforced where no data exists.

Adding data to the PINN (hybrid) gives about the same accuracy as physics alone.

<p align="center">
  <img src="banners/hero_full.png" width="640" alt="Hero figure: predictions at P = 0.6 and P = 1.2 against FEM, error during training, and the sweep summary">
  <img src="banners/anim_joint_extrap.gif" width="420" alt="Training animation at P = 1.2: predictions of the three models (top) and their error against FEM (bottom)">
</p>

All figures and numbers here come from `make reproduce` (5 seeds, about 30 min on a CPU). The package versions and commit are recorded in [banners/environment.txt](banners/environment.txt).

---

## Problem

A straight bar of length $L$, axial displacement $u(x)$, Young's modulus $E(x)$, cross-section $A(x)$ and distributed axial load $f(x)$ (force per unit length):

$$-\frac{d}{dx}\left(E A \frac{du}{dx}\right) = f, \qquad x \in (0, L).$$

Boundary conditions are written in terms of the axial force $N = EA\,u'$ (positive in tension), with the same convention at both ends $x_b \in \{0, L\}$:

| Type | Condition | Example |
|---|---|---|
| Dirichlet | $u(x_b) = u_0$ | clamped end: $u(0) = 0$ |
| Neumann | $N(x_b) = P$ | tip load $P > 0$ pulling the right end in $+x$ |
| Robin | $\alpha\, u(x_b) + \beta\, N(x_b) = g$ | wall spring of stiffness $k$: $\alpha = +k$ at $x = L$, $\alpha = -k$ at $x = 0$ ($\beta = 1$, $g = 0$) |

Cases (all with $L = 1$, defined in [src/core/physics.py](src/core/physics.py)):

| Case | $E(x)$ | $A(x)$ | $f(x)$ | Boundary conditions in the examples |
|---|---|---|---|---|
| `tip_load` | 1 | 1 | 0 | $u(0) = 0$, $N(1) = P$ |
| `body_force` | 1 | 1 | 1 | $u(0) = 0$, $N(1) = P$ |
| `hetero` | 1 for $x < 0.5$, 3 for $x \ge 0.5$ | $1 + x/2$ | $2 \sin 2\pi x$ | $u(0) = 0$, $10\,u(1) + N(1) = 0$ (Robin) |

## Methods

**FEM reference** ([fem.py](src/core/fem.py)):
- linear elements, with $E$, $A$ and $f$ evaluated at element midpoints;
- a node is placed on every material interface;
- tests verify exact solutions and second-order convergence, including on `hetero`;
- a bar without any displacement restraint (a rigid-body mode) is rejected.

**Surrogates of $u(x, P)$** ([pinn.py](src/core/pinn.py), [blackbox.py](src/core/blackbox.py)):

| | PINN (physics only) | hybrid PINN | BB (data only) |
|---|---|---|---|
| Network | tanh MLP, 2 × 32 | tanh MLP, 2 × 32 | ReLU MLP, 4 × 64 |
| Loss | $\mathcal{L}_\mathrm{PDE} + w_\mathrm{BC}\mathcal{L}_\mathrm{BC}$ | $\mathcal{L}_\mathrm{PDE} + w_\mathrm{BC}\mathcal{L}_\mathrm{BC} + w_\mathrm{data}\mathcal{L}_\mathrm{data}$ | $\mathcal{L}_\mathrm{data}$ |
| Weights | $w_\mathrm{BC} = 1$ | $w_\mathrm{BC} = w_\mathrm{data} = 1$ | – |
| Training | Adam, lr $10^{-3}$, 5000 full-batch steps (~21 s) | same (~23 s) | Adam, lr $10^{-3}$, 1000 epochs of mini-batches of 256 (~7 s) |

Each loss term is a mean squared residual:
- $\mathcal{L}_\mathrm{PDE}$: the residual $-(EAu')' - f$ on 200 uniform points in $x$ times 11 tip loads in $[0.2, 1.4]$;
- $\mathcal{L}_\mathrm{BC}$: both boundary conditions at the same 11 loads;
- $\mathcal{L}_\mathrm{data}$: the misfit to the noisy samples.

The PINN inputs are scaled to $[-1, 1]$, and its output by an estimate of the displacement magnitude. The black box takes $(x, P)$ as they are, both already $O(1)$.

The budgets were checked over 3 seeds:
- the PINN errors still fall between 3000 and 5000 steps;
- the black box reaches its noise floor after about 200 epochs and stays flat up to 2000.

**Data** ([data_gen.py](src/experiments/data_gen.py)):
- 40 load cases with $P \sim \mathcal{U}(0.2, 1.0)$;
- $M$ points per case, drawn from FEM nodes (200 elements);
- Gaussian label noise of standard deviation $\sigma$, absolute: $u \le 1$ for $P \le 1$ in `tip_load`.

**Interfaces** (`hetero`): $u'$ jumps where $EA$ does. A smooth network cannot represent that jump, and fitted this way it converges to a wrong solution (relative error about 1.5). The interface-aware PINN therefore:
- gets $|x - 0.5|$ as an extra input, so its derivative can jump;
- penalises the jump of the axial force, $\mathcal{L}_{[[N]]}$, with the boundary weight.

This example uses $w_\mathrm{BC} = 100$ and 5000 steps.

**Error metric:** relative $L^2$ error against FEM, $\lVert u - u_\mathrm{FEM}\rVert_2 / \lVert u_\mathrm{FEM}\rVert_2$. It is computed with the trapezoid rule on the prediction grid.

## Results

**Sweep** ([sweep_metrics.py](src/experiments/sweep_metrics.py), `tip_load`, 5 seeds). The table shows the median relative $L^2$ error, with min–max over seeds in brackets, at $M = 40$, $\sigma = 0.02$:

| $P$ | PINN (physics only) | hybrid PINN | BB (data only) |
|---|---|---|---|
| 0.3 | 5.8e-3 [1.1e-3, 1.3e-2] | 2.2e-3 [5.9e-4, 1.8e-2] | 2.7e-2 [2.2e-2, 4.4e-2] |
| 0.6 | 3.6e-3 [2.4e-3, 7.3e-3] | 3.0e-3 [1.6e-3, 6.7e-3] | 1.7e-2 [8.5e-3, 2.5e-2] |
| 0.9 | 8.3e-4 [5.3e-4, 4.0e-3] | 2.3e-3 [9.9e-4, 5.7e-3] | 1.0e-2 [7.3e-3, 2.2e-2] |
| 1.2 (beyond the data) | 2.3e-3 [9.9e-4, 3.6e-3] | 2.4e-3 [5.2e-4, 5.2e-3] | 5.8e-2 [4.0e-2, 8.1e-2] |

<p align="center">
  <img src="banners/sweep.png" width="900" alt="Sweep: error vs samples per load case M and vs label noise sigma, for each evaluation load P">
</p>

- **Noise:** the black box's error grows with $\sigma$; at $P = 0.6$ it goes from 3.8e-3 at $\sigma = 0$ to 4.8e-2 at $\sigma = 0.1$. Across these noise levels ($M = 40$) the hybrid stays below 8e-3; the physics-only PINN uses no data.
- **Amount of data:** from $M = 5$ to 80, the black box improves by at most about 3× at $\sigma = 0.02$, because it is limited by the noise. The hybrid is already within the PINN's seed spread at $M = 10$.
- **Beyond the data:** without noise the black box matches the PINNs inside the data range, but at $P = 1.2$ its error is still 4.5e-2. Its failure there is extrapolation, not noise.
- **What $P = 1.2$ means for the PINNs:** it lies outside the data range but inside the physics range. The physics-informed models are not extrapolating the equations; they enforce them where there are no labels. That is the advantage the comparison shows.

**Examples** (seed 0, the final model after training; [examples/](examples/)):

| Example | PINN | hybrid PINN | BB |
|---|---|---|---|
| `tip_load_inrange.yaml`, $P = 0.6$ | 6.2e-3 | 6.3e-3 | 1.5e-2 |
| `tip_load_extrapolate.yaml`, $P = 1.2$ | 3.6e-3 | 2.4e-3 | 4.9e-2 |
| `body_force.yaml`, $P = 0.6$ | 4.0e-3 | 1.5e-3 | 1.0e-2 |
| `hetero_robin.yaml` (interface-aware PINN, Robin end) | 4.0e-3 | – | – |

## Limitations

- **The model is known exactly.** For a linear 1D bar with known loads, FEM is faster and more accurate than any of these networks. The study compares *surrogate types*; it is not a case for replacing FEM.
- **One parameter.** The surrogates are parametrised by the tip load only. `hetero` has a Robin end and is solved for one configuration, not as a surrogate.
- **Scaling.** All benchmarks use $L = 1$ and $O(1)$ coefficients. The loss terms are not nondimensionalised, so other scales may need a different $w_\mathrm{BC}$. At $L = 2$, the single-configuration PINN only marginally reached 1 % error.
- **Training noise.** With a constant learning rate, the PINN errors show spikes after about 3000 steps (the training panels above). The final model is reported; no checkpoint is chosen using the FEM reference.
- **Spread.** The spread over seeds is large: min and max differ by up to 30×. Hence median and range rather than mean ± std, and 5 seeds is a small sample.
- **Epochs differ.** A BB epoch is one pass over 1600 samples (7 mini-batch steps); a PINN epoch is one full-batch step. Compare cost by the training times in the table above.

## Usage

```bash
conda env create -f env.yml && conda activate py310-torch   # or: pip install -e ".[dev]"

make inrange          # tip load P = 0.6: FEM, PINN, hybrid PINN, BB and hero figure (~1 min)
make extrap           # the same at P = 1.2, beyond the data range
make example CFG=examples/hetero_robin.yaml
make sweep            # 5-seed sweep and sweep.png (~25 min)
make reproduce        # all examples + sweep + every figure in banners/ (~30 min)
make test             # fast tests (CI); make test-all also trains networks
```

Each example is a YAML file in [examples/](examples/), with these sections:
- `fem`: case and boundary conditions;
- `pinn`: settings for the physics-only PINN;
- `hybrid`: data weight;
- `dataset`: data generation;
- `bb`: black-box settings;
- `hero`: figure options.

Unknown keys are rejected. A test checks that every example uses the sweep's settings. Useful runner flags: `--dry-run`, plus `--only` and `--skip` (e.g. `--only hero` re-plots existing outputs):

```bash
python -m src.experiments.run_from_config --cfg examples/tip_load_inrange.yaml --dry-run
```

Outputs of an example go to its `outdir`, e.g. `data/outputs/examples/tip_inrange/`:
- `fem_<case>.csv`: reference $(x, u)$;
- `pinn_<case>_trainlog.npz`, `hybrid_<case>_trainlog.npz`, `bb_trainlog.npz`: loss terms, weights, data range and prediction snapshots;
- `bb_model.pt`;
- `hero.png` and `hero.svg`.

The sweep writes `data/outputs/sweep/metrics.csv`, together with its settings in `metrics.json`. Figures for other runs:
- `make hero RUNS="<dir> [<dir>]" CASE=<case> [METRICS=<metrics.csv>]`;
- `make anim RUN=<dir> CASE=<case>`.

## Repository layout

    .
    ├── assets/figstyle.mplstyle    # shared Matplotlib style
    ├── banners/                    # README figures and environment.txt (make reproduce)
    ├── examples/                   # YAML configs: tip load in range / beyond, body force, hetero + Robin
    ├── src/
    │   ├── core/
    │   │   ├── physics.py          # benchmark cases: E(x), A(x), f(x), interfaces
    │   │   ├── utils.py            # BCSpec (boundary conditions), relative L2 error
    │   │   ├── fem.py              # FEM reference solver
    │   │   ├── pinn.py             # residuals and PINN trainer (single, parametric, hybrid)
    │   │   └── blackbox.py         # data-only MLP: training, checkpoints
    │   ├── training/
    │   │   ├── cli.py              # shared boundary-condition arguments
    │   │   ├── run_fem.py          # CLI: FEM solution to CSV
    │   │   ├── run_pinn.py         # CLI: train a PINN / hybrid PINN, write its log
    │   │   └── train_blackbox.py   # CLI: train the black box, write its log
    │   ├── experiments/
    │   │   ├── data_gen.py         # noisy datasets from FEM solutions
    │   │   ├── run_from_config.py  # run an example YAML stage by stage
    │   │   └── sweep_metrics.py    # data-efficiency and noise sweep
    │   └── visualization/
    │       ├── style.py            # model labels and colours
    │       ├── hero_figure.py      # predictions, error during training, sweep summary
    │       ├── plot_metrics.py     # sweep figure
    │       └── animate_joint.py    # training animation (GIF)
    ├── tests/                      # pytest; slow training tests behind --runslow
    ├── Makefile
    ├── env.yml
    └── pyproject.toml

## License

[MIT](LICENSE)
