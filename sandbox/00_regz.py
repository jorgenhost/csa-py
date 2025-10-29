# %%

import polars as pl 
import csa
from csa.csa_ import DidParams, Periods

from typing import Any, Literal, overload, TypeAlias, Union
from collections import OrderedDict
import os

FILE_LOCATION = os.path.dirname(__file__) 
PROJECT_ROOT = os.path.dirname(FILE_LOCATION)
DATA_DIR = f'{PROJECT_ROOT}/data'


# %%
lf = pl.scan_csv(f'{DATA_DIR}/testing/sim_ub_large.csv')


def units_map(data: pl.LazyFrame, i_col: str) -> dict[Any, int]:
    units = data.select(pl.col(i_col).unique()).with_row_index(name="id_int").collect()
    mapping = dict(zip(units[i_col], units["id_int"]))
    return mapping
    


# %%
data = lf
group = 'g'
time = 't'
outcome = 'y'
unit = 'id'
n = data.select(pl.col(unit).n_unique()).collect().item()
balanced = False
control = 'notyet'
method = 'dr'
verbose = False
dp = DidParams(
    data = lf,
    g_col = group,
    t_col = time,
    y_col = outcome,
    i_col = unit,
    covariates=['X'],
    n = data.select(pl.col(unit).n_unique()).collect().item(),
    balanced=balanced, 
    data_orig = data.select(group, time, outcome, unit).clone(),
    control = control,
    method=method,
    verbose = verbose,
    units_map=units_map(data, unit)
)

def get_gts_map(gr: pl.LazyFrame, tr: pl.LazyFrame, dp: DidParams):
    """Constructs map of each group g to relevant time periods t."""
    
    mask_gr = gr.select(dp.g_col).collect().to_series()
    mask_tr = tr.select(dp.t_col).collect().to_series()
    gp = (
        dp.data.filter(
            pl.col(dp.g_col).is_in(mask_gr),
            pl.col(dp.t_col).is_in(mask_tr),
        )
        .group_by(dp.g_col)
        .agg(pl.col(dp.t_col).unique())
        .sort(dp.g_col)
    )
    # gts_map = OrderedDict(
    #     {g: sorted(ts.to_list()) for g, ts in zip(gp[dp.g_col], gp[dp.t_col])}
    # )
    return gp

# %%
def prep_periods(dp: DidParams):
    gs = dp.data.select(dp.g_col).unique()
    ts = dp.data.select(dp.t_col).unique()
    t_min = ts.min().collect().item()
    t_max = ts.max().collect().item()

    # Relevant groups:  treated at some data that is not the first period
    gr = gs.filter(pl.col(dp.g_col)>0, pl.col(dp.g_col)>t_min)
    tr = ts.filter(pl.col(dp.t_col)>t_min)
    g_max = gr.max().collect().item()
    any_never_treated = gs.select(dp.g_col == 0).collect().to_series().any()
    if dp.control == "never" and not any_never_treated:
        raise ValueError(
            "No never-treated group found in data; "
            "set control='notyet' to allow for never-treated groups. "
            "We assume `g_col` equals 0 for the never-treated group"
        )
    if dp.control == "notyet" and not any_never_treated:
        # Don't compute ATT(g, t) for last treated group (is control group)
        # Also drop time periods with t >= max(G) as we have no c-group there
        gr = gr.filter(pl.col(dp.g_col)<g_max)
        tr = tr.filter(pl.col(dp.t_col)<t_max)

    gts_map = get_gts_map(gr, tr, dp)
    gts = gts_map.with_columns(
        pl.col(dp.t_col).list.sort().alias(dp.t_col)
    )
    return Periods(
        gs = gs,
        ts = ts,
        t_min = t_min,
        t_max = t_max,
        gr = gr,
        tr = tr,
        gts = gts,
        gts_map = gts_map,
        g_max = g_max,
        any_never_treated=any_never_treated
    )


def prep_data(dp: DidParams, p: Periods):
    # map units to integers for easy indexing
    dp.data = dp.data.with_columns(
        pl.col(dp.i_col).replace_strict(dp.units_map).alias(dp.i_col)
    )
    if dp.control == "notyet":
        if not p.any_never_treated:
            # filter out periods with t >= max(G) if no never-treated group
            dp.data = dp.data.filter(pl.col(dp.t_col).lt(p.g_max))
        dp.data = dp.data.with_columns(
            # groups with G larger than max(t) are considered never-treated.
            pl.when(pl.col(dp.g_col) > p.t_max)
            .then(pl.lit(0))
            .otherwise(pl.col(dp.g_col))
            .alias(dp.g_col)
        )
    # Sort once here; e.g. `get_base` assumes sorted data.
    dp.data = dp.data.sort(dp.i_col, dp.t_col)
    return dp

p = prep_periods(dp)

prep_periods(dp)
# prep_data(dp, p)
# %%

df = pl.read_csv(f'{DATA_DIR}/testing/sim_ub_large.csv')
df

# %%

gs = df.select(pl.col(""))

# %%
res = csa.estimate(
    data=df,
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

# Estimates are NaN when no valid control group exist for the effect
print(res.estimates)
# %%
csa.agg_te(res, method="dynamic").summary(); print("\n***")
csa.agg_te(res, method="group").summary(); print("\n***")
csa.agg_te(res, method="calendar").summary()
# %%
g = 4
t = 5
print(att := res.atts[(g, t)]) # Inspect ATT(g, t)
# %%
res.atts
# %%
import typing

# lil' typing hack
att = typing.cast(csa.ATT, att)
controls = csa.get_controls(att, res)
# unit id and group for each control
print(controls.head())
# %%
