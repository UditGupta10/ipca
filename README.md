# Instrumented Principal Components Analysis
[![Build Status](https://travis-ci.org/bkelly-lab/ipca.svg?branch=master)](https://travis-ci.org/bkelly-lab/ipca)

This is a Python implementation of the Instrumtented Principal Components Analysis framework by Kelly, Pruitt, Su (2017).


## Usage

The following example uses the Grunfeld dataset provided by statsmodels.

The `fit` method accepts:

- `X`: A matrix of characteristics, with one row per entity-time pair.
- `y`: A dependent variable containing one value per row of `X`.

For pandas inputs, `X` and `y` should share a two-level MultiIndex
representing entity and time, respectively.

For NumPy inputs, supply a separate two-column `indices` array
containing entity and time identifiers.

```python
import numpy as np
from statsmodels.datasets import grunfeld
data = grunfeld.load_pandas().data
data.year = data.year.astype(np.int64)

# Establish unique IDs to conform with package
N = len(np.unique(data.firm))
ID = dict(zip(np.unique(data.firm).tolist(),np.arange(1,N+1)))
data.firm = data.firm.apply(lambda x: ID[x])

# use multi-index for panel groups
data = data.set_index(['firm', 'year'])
y = data['invest']
X = data.drop('invest', axis=1)

# Call ipca
from ipca import InstrumentedPCA
regr = InstrumentedPCA(n_factors=1, intercept=False)
regr = regr.fit(X=X, y=y)
Gamma, Factors = regr.get_factors(label_ind=True)
```

## Regularization

IPCA uses unregularized estimation by default (`alpha=0`).

Regularization is enabled by setting `alpha` to a positive value.
The `l1_ratio` parameter determines the type of penalty:

- `l1_ratio=1.0`: Lasso (L1)
- `l1_ratio=0.0`: Ridge-type (L2)
- `0 < l1_ratio < 1`: Elastic Net

Regularized estimation automatically uses panel data.

### Intercept handling

Use `intercept=True` in the `InstrumentedPCA` constructor to include
a constant factor with characteristic-dependent loadings.

Regularized estimation does not support a separate Elastic Net scalar
intercept. Passing `fit_intercept=True` to `fit` raises a `ValueError`
when regularization is enabled.

Bootstrap inference is currently unsupported for regularized models.

## Installing

The latest release can be installed using pip

```bash
pip install ipca
```

The master branch can be installed by cloning the repo and running setup

```bash
git clone https://github.com/bkelly-lab/ipca.git
cd ipca
python setup.py install
```

## Documenation
The lastest documenation is published [HERE](https://bkelly-lab.github.io/ipca/).

### Running

With the exception of Python 3.6+, which is a hard requirement, the
others are the version that are being used in the test environment.  It
is possible that older versions work.

* **Python 3.7+**:
* NumPy (1.19+)
* SciPy (1.6+)
* Numba (0.53+)
* progressbar (2.5+)
* joblib (1.0.1+)

### Testing

* pandas (1.2.3+)
* scikit-learn (0.24+)
* pytest (4.3+)
* statsmodels (0.11+)

Run the complete test suite from the repository root:

```bash
python -m pytest -q
```

## Acknowledgements
The implementation is inspired by the MATLAB code for IPCA made available on [Seth Pruitt's](https://sethpruitt.net/research/) website.

## References

1. Kelly, Pruitt, Su (2017). "Instrumented Principal Components Analysis" [SSRN](https://ssrn.com/abstract=2983919)

-----

The package is still in the development phase, hence please share your comments and suggestions with us.

Contributions welcome!

\- **Matthias Buechner, Leland Bybee**
