# %%

import polars as pl
import csa
import os

NOTEBOOK_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(NOTEBOOK_DIR)
DATA_DIR = f'{PROJECT_ROOT}/data'
# %%

lf = pl.scan_csv(f'{DATA_DIR}/testing/sim_ub_large.csv')
lf.head().collect()

# %%
data = lf.collect()

# %%


res_ub = csa.estimate(
    data=data,
    group="g",
    time="t",
    outcome="y",
    unit="id",
    covariates=["X"],
    balanced=False,
    control="notyet",
    verbose=False,
    method="dr",
)

# %%
print(res_ub.estimates)
# %%
data.select(pl.col("g").unique())
# %%
ddd_data = pl.read_csv(f'{DATA_DIR}/testing/triplediff_data.csv', separator=' ', truncate_ragged_lines=True)
ddd_data
# %%
