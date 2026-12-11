<h1 align="center">Linear Regression — Closed Form & Gradient Descent</h1>
<p align="center"><strong>Modeling historical frozen-day trends through least squares, automatic differentiation and Hessian-guided optimization.</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&amp;logoColor=white" />
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-Linear%20Algebra-013243?logo=numpy&amp;logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-Autograd-EE4C2C?logo=pytorch&amp;logoColor=white" />
  <img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-Visualization-315E98" />
</p>

## Overview

This project implements univariate linear regression using two complementary methods: an analytical ordinary least-squares solution and iterative full-batch gradient descent. Rather than calling a high-level regression estimator, the implementation constructs the design matrix, solves the normal equations with NumPy, and uses PyTorch automatic differentiation to optimize mean squared error.

The primary dataset contains annual frozen-day counts from 1855 through 2023. The project explores trend estimation, feature normalization, loss convergence, extrapolation and the limitations of a linear model for long-range environmental predictions.

## Results

![Regression fit and gradient descent convergence calculated from the repository dataset](docs/regression-analysis.svg)

*New documentation visualization derived from the checked-in CSV and independently reproduced optimization algorithm. The orange point is a model extrapolation for 2024, not an observed value. The loss axis is logarithmic.*

| Statistic | Historical frozen-day dataset |
| --- | ---: |
| Annual observations | 169 |
| Observation period | 1855–2023 |
| Mean frozen days | 101.58 |
| Observed minimum / maximum | 21 / 161 |
| Fitted slope | −0.202971 days/year |
| Fitted change per decade | −2.0297 days |
| In-sample MSE | 300.194209 days² |
| In-sample RMSE | 17.3261 days |
| In-sample R² | 0.246205 |
| Model estimate for 2024 | 84.3273 days |

The model estimates a declining historical trend, but explains only about 24.6% of the observed variance. Substantial year-to-year variation remains. These are descriptive, in-sample statistics, not evidence of causal relationships or validated future forecasting accuracy.

## Data

| File | Observations | Year range | Purpose |
| --- | ---: | --- | --- |
| [ice_data.csv](hw5/ice_data.csv) | 169 | 1855–2023 | Historical regression analysis |
| [toy.csv](hw5/toy.csv) | 3 | 1800–1802 | Small test dataset |

Both files use the `year,days` CSV schema. The loader also accepts `x,y` headers or falls back to the first two columns. The repository does not establish the geographic origin or original source of the historical series, so no unverified lake or climate-data attribution is assumed here.

### Original project plots

<p align="center">
  <img src="./hw5/data_plot.jpg" alt="Original checked-in data plot" width="47%" />
  <img src="./hw5/loss_plot.jpg" alt="Original checked-in loss plot" width="47%" />
</p>

The source generates a raw line plot of the input observations and a loss-versus-iteration plot. The original JPEGs are preserved; their exact generating run is not recorded. The new SVG above uses the current historical CSV and independently reproduced numerical results.

## Regression pipeline

```mermaid
flowchart TD
    A["CSV observations"] --> B["Load x and y"]
    B --> C["Min-max normalization"]
    C --> D["Design matrix: normalized x and intercept"]
    D --> E["Ordinary least squares"]
    D --> F["Initialize PyTorch weights to zero"]
    F --> G["Calculate Hessian and learning rate"]
    G --> H["200 gradient updates"]
    H --> I["Loss history and optimized weights"]
    E --> J["Closed-form weights"]
    I --> K["Compare convergence"]
    J --> K
    J --> L["Predict 2024 and interpret slope"]
    J --> M["Calculate zero-crossing extrapolation"]
```

Source: [hw5.py](hw5/hw5.py).

## Mathematical implementation

### 1. Feature normalization

The input year is scaled using the minimum and maximum years in the supplied dataset:

```math
\tilde{x}_i=\frac{x_i-x_{\min}}{x_{\max}-x_{\min}}
```

A column of ones is appended to represent the intercept. The resulting design matrix has shape n × 2:

```math
X=\begin{bmatrix}
\tilde{x}_1&1\\
\vdots&\vdots\\
\tilde{x}_n&1
\end{bmatrix},
\qquad
\theta=\begin{bmatrix}w\\b\end{bmatrix}
```

The fitted model predicts frozen days as a linear function of the normalized year:

```math
\hat y_i=w\tilde x_i+b
```

The historical dataset maps 1855 to zero and 2023 to one. Normalization reduces the scale difference between the original year values and the intercept column.

### 2. Ordinary least squares

The objective is mean squared error:

```math
J(\theta)=\frac{1}{n}\lVert X\theta-y\rVert_2^2
```

Differentiating and setting the gradient to zero gives the normal equations and, when the matrix is invertible, the closed-form estimator:

```math
X^TX\theta=X^Ty,
\qquad
\theta^*=(X^TX)^{-1}X^Ty
```

The implementation explicitly forms and inverts the 2 × 2 Gram matrix using NumPy. For the historical dataset the reproduced weights are:

| Coefficient | Value |
| --- | ---: |
| Normalized slope w | −34.099130 |
| Intercept b | 118.629447 |

In original year units, an equivalent, more interpretable expression is:

```math
\hat y=118.629447-0.202971(x-1855)
```

The normalized slope describes the fitted change across the full 168-year interval; it is not the change per individual year.

### 3. Full-batch gradient descent with PyTorch

The iterative method initializes a two-element weight tensor to zero, enables gradients, and uses 64-bit floating-point tensors. Each iteration calculates predictions and MSE over the **entire dataset**, backpropagates the loss and manually updates the weights inside `torch.no_grad()`. Gradients are cleared after each step.

```math
\nabla J(\theta)=\frac{2}{n}X^T(X\theta-y)
```

```math
\theta_{k+1}=\theta_k-\eta\nabla J(\theta_k)
```

Unlike mini-batch or stochastic gradient descent, this implementation uses the same full dataset on every iteration. It does not use a PyTorch optimizer object, momentum or a learning-rate scheduler.

### 4. Hessian-guided learning rate

The Hessian of the quadratic loss is constant:

```math
H=\frac{2}{n}X^TX
```

The implementation obtains the largest eigenvalue using `np.linalg.eigvalsh()`. For this positive-definite quadratic, the largest eigenvalue L is the gradient's Lipschitz constant. The learning rate is selected as:

```math
\eta=\frac{0.9}{L},
\qquad L=\lambda_{\max}(H)
```

For the historical dataset, L = 2.535625808 and the learning rate is 0.354941962. The step size is below 1/L and is a conservative choice for decreasing this smooth quadratic objective. This is a data-dependent constant step, not an iterative hyperparameter search.

```mermaid
flowchart LR
    A["Zero weights"] --> B["Forward prediction"]
    B --> C["Mean squared error"]
    C --> D["Autograd backward"]
    D --> E["Apply Hessian-scaled step"]
    E --> F["Clear gradients"]
    F --> B
    C --> G["Record pre-update loss"]
```

## Numerical verification

The following values were calculated by independently reproducing the normal equations, Hessian eigenvalue and full-batch gradient updates on both checked-in CSVs. The original Python script was inspected but not executed for this documentation.

| Result | Historical dataset | Toy dataset |
| --- | ---: | ---: |
| Closed-form normalized slope | −34.099130 | −21.000000 |
| Closed-form intercept | 118.629447 | 135.166667 |
| Learning rate | 0.354941962 | 0.349600051 |
| Gradient descent slope after 200 updates | −34.094355 | −21.000000 |
| Gradient descent intercept after 200 updates | 118.626889 | 135.166666 |
| Closed-form MSE | 300.194209 | 460.055556 |
| Gradient descent MSE after 200 updates | 300.194210 | 460.055556 |

The two methods converge to nearly the same fit. For the historical dataset, the final gradient-descent objective exceeds the closed-form objective by approximately 0.00000195 days².

### Historical dataset convergence

| Iteration (before update) | MSE (days²) |
| ---: | ---: |
| 0 | 10,716.715976 |
| 1 | 846.738859 |
| 10 | 487.479854 |
| 20 | 371.379823 |
| 50 | 304.103117 |
| 100 | 300.225218 |
| 150 | 300.194455 |
| 199 | 300.194211 |

The loss decreases by approximately 97.20% relative to the zero-weight initialization. The code records losses before each update; the final stored loss at iteration 199 is distinct from the objective after the 200th update. This reduction measures optimization of training error, not a percentage improvement in forecast accuracy.

### Fit diagnostics

The RMSE and R² reported above are additional independently calculated diagnostics, not metrics printed by the original script:

```math
\operatorname{RMSE}=\sqrt{J(\theta)}
\qquad
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
```

These diagnostics use the same observations used to estimate the model. No separate test set or time-series holdout is implemented.

## Prediction and interpretation

The source uses the closed-form coefficients to extrapolate the number of frozen days for 2024, producing approximately 84.33 days from the historical dataset.

It also solves the fitted equation for the point where predicted frozen days reach zero:

```math
x^*=x_{\min}-\frac{b}{w}(x_{\max}-x_{\min})
```

The reproduced mathematical zero crossing is approximately year 2439.46. **This is a mathematical extrapolation, not a scientific prediction of when ice will disappear.** The linear relationship is estimated from a finite historical sample, does not enforce physically meaningful bounds and does not model other environmental variables.

The script applies these prediction questions to any input file, including the toy dataset, where extrapolating to 2024 is particularly inappropriate.

## Computational complexity

For n observations and p design-matrix columns (here p = 2):

| Operation | General dense cost |
| --- | --- |
| Construct XᵀX | O(np²) |
| Construct Xᵀy | O(np) |
| Matrix inversion / Hessian eigendecomposition | O(p³) |
| One full-batch gradient step | O(np) |
| T gradient steps | O(Tnp) |
| Stored loss history | O(T) |

The matrix approach is inexpensive for this two-parameter regression. In higher-dimensional problems, explicitly inverting the normal equations can worsen numerical conditioning. A least-squares solver based on QR or SVD, or solving the linear system directly, would be a more robust general approach.

## Run locally

Requirements: Python 3, NumPy, PyTorch and Matplotlib.

```bash
git clone https://github.com/sagoyal22/Machine-Learning-Linear-Regression.git
cd Machine-Learning-Linear-Regression/hw5
python -m pip install numpy torch matplotlib
python hw5.py ice_data.csv
```

To test the smaller dataset:

```bash
python hw5.py toy.csv
```

The script prints the normalized design matrix, closed-form weights, intermediate gradient-descent weights, learning rate, 2024 prediction, slope interpretation and zero-crossing calculation. It saves `data_plot.jpg` and `loss_plot.jpg` in the current working directory, overwriting existing files with those names.

## Repository structure

```text
Machine-Learning-Linear-Regression/
├── hw5/
│   ├── hw5.py                   Regression and optimization implementation
│   ├── ice_data.csv              Historical frozen-day observations
│   ├── toy.csv                   Small validation dataset
│   ├── data_plot.jpg             Original observation visualization
│   └── loss_plot.jpg             Original gradient descent loss plot
├── docs/
│   └── regression-analysis.svg   Reproduced regression and convergence figure
└── README.md
```

## Limitations and future work

- No validation split, rolling-origin evaluation or out-of-sample forecast benchmark is implemented.
- The loader assumes multiple valid numeric rows and a nonconstant x feature; singular matrices, constant features and malformed data need explicit handling.
- Zero-crossing calculation needs a guard for zero slope.
- The fitted model does not constrain predictions to nonnegative values or account for nonlinear environmental factors.
- Confidence intervals, residual diagnostics, autocorrelation checks and time-series baselines would strengthen statistical analysis.
- No claim about coursework grades, dataset provenance or causal climate effects is made without supporting evidence.

## Skills demonstrated

Linear algebra · Ordinary least squares · Convex optimization · Gradient descent · Hessian eigenvalue analysis · PyTorch automatic differentiation · NumPy · Statistical evaluation · Data visualization

Developed by [Saniya Goyal](https://github.com/sagoyal22).
