# Targeting and augmentation with truncated inverse probability weights

# What is This Repository?

This repository contains code to reproduce the results in the “Illustrations” section of "[**Targeting and augmentation with truncated inverse probability weights**](https://doi.org/10.5281/zenodo.25833052)".

## Setup

Install Git, Python 3.13 and Poetry, then run the following commands once for either language.

```sh
# clone the repository
git clone git@github.com:shutech2001/targeting-truncation-bias.git

# move directory
cd targeting-truncation-bias

# build the environment with poetry
poetry install

# activate virtual environment
eval $(poetry env activate)

# [Option] to activate the interpreter, select the following output as the interpreter
poetry env info --path
```

## Python

Run the Python script to save the CSV files in `results/`.

```sh
poetry run python illustrations.py
```

## R

The R script uses NumPy 2.4.2 from the Poetry environment to reproduce the Python random draws.
Install the R packages once, then run the script to save the CSV files in `results_r/`.

```sh
Rscript -e "install.packages(c('reticulate', 'matrixStats'), repos = 'https://cloud.r-project.org')"
Rscript illustrations.r
```

## Output

| CSV file | Paper table | Row order | Columns |
| --- | --- | --- | --- |
| `table1.csv` | 1 | Separate, then symmetric truncation | Bias and RMSE for $\gamma = -2$, then for $\gamma = 2$ |
| `table2.csv` | 2 | $\gamma = 3$, then $\gamma = 5$ | $\gamma$, empirical SD, usual and corrected mean SE, usual and corrected coverage |
| `tableS1.csv` | S.1 | Separate, then symmetric truncation, each with $\gamma = -2$ and $\gamma = 2$ | $\gamma$, $100B$, $100S$, change in bias for weighted intercept and clever covariate |
| `tableS2.csv` | S.2 | Full sample, fold-specific, then pooled for each $n$ | $n$, empirical SD, usual and corrected mean SE, usual and corrected coverage |
| `tableS3.csv` | S.3 | Main then smaller threshold, each with known then histogram-estimated probabilities | $n$, bias, SD, mean SE, RMSE, coverage, largest update |

In Tables 1, 2 and S.3, each group of three rows lists augmentation, weighted intercept and clever covariate in that order.
Bias, SD, SE and RMSE are in percentage points, and coverage is a percentage.
The largest update is on the probability scale and is blank for augmentation.

## Citation
```bibtex
@misc{tamano2026targeting,
    author={Tamano, Shu},
    title={Targeting and augmentation with truncated inverse probability weights},
    year={2026},
    month=dec,
    publisher={Zenodo},
    note={Preprint},
    doi={10.5281/zenodo.25833052},
    url={https://zenodo.org/records/25833052},
}
```

## Contact

If you have any question, please feel free to contact: tamano-shu212@g.ecc.u-tokyo.ac.jp
