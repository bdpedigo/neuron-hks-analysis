"""The tables of the full-run census scripts (`scripts/census/outputs.py`,
`inhibitory_targeting.py`, `whole_dataset.py`).

The full-run tables are `proofread_pre_synapses` and `post_aggregation` (TASK-18).
Until they exist, the scripts run with `--scratch`, and each function here then
gives a test-cohort stand-in. A scratch run writes to `figures/census/_scratch/` and
writes no glued values. Its figures only show that the code runs: they are not
results.
"""

from pathlib import Path

import pandas as pd
import polars as pl
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import QuantileTransformer

from .io import FIG_PATH
from .products import Tables
from .utils import save_variables


def out_path(scratch: bool) -> Path:
    if scratch:
        return FIG_PATH / "census" / "_scratch"
    return FIG_PATH / "census"


def glue(scratch: bool, **kwargs) -> None:
    """`save_variables`, except in a scratch run."""
    if not scratch:
        save_variables(**kwargs)


def pre_synapses(scratch: bool) -> pl.LazyFrame:
    """The synapses from the proofread cells onto every target. The scratch stand-in
    holds only the targets that are column cells."""
    if not scratch:
        return Tables["proofread_pre_synapses"].lazy()
    proofread_ids = (
        Tables["cell_selection"]
        .lazy()
        .filter(pl.col("is_proofread"))
        .select("pt_root_id")
    )
    return (
        Tables["column_post_synapses"]
        .lazy()
        .join(
            proofread_ids, left_on="pre_pt_root_id", right_on="pt_root_id", how="semi"
        )
    )


def spine_flags(prefix: str) -> list[pl.Expr]:
    """The filter flags of a spine, from its columns with `prefix`: `unitary`,
    `n_inputs_class` (the number of presynaptic roots, with 3 for 3 or more) and
    `is_multi`. They are null for a synapse on no structure."""
    return [
        (pl.col(f"{prefix}unitary_pred_label") == "unitary").alias("unitary"),
        pl.col(f"{prefix}n_pre_root_ids").clip(upper_bound=3).alias("n_inputs_class"),
        pl.col(f"{prefix}is_multi").alias("is_multi"),
    ]


def post_cells(scratch: bool) -> pl.DataFrame:
    """One row per neuron with a known synapse (spine, shaft or soma), with its
    `post_*` aggregation, the columns of `cell_info` and `is_column`. These are the
    neurons of every whole-dataset count. The scratch stand-in holds only the column
    cells."""
    has_known = pl.col("post_total_known_synapses") > 0
    if scratch:
        return (
            Tables["proofread_cell_info"]
            .lazy()
            .filter(pl.col("is_column"), has_known)
            .collect()
        )
    flags = Tables["cell_selection"].lazy().select("pt_root_id", "is_column")
    return (
        Tables["post_aggregation"]
        .lazy()
        .rename({"post_pt_root_id": "pt_root_id"})
        .filter(has_known)
        .join(Tables["cell_info"].lazy(), on="pt_root_id", how="inner")
        .join(flags, on="pt_root_id", how="left")
        .with_columns(pl.col("is_column").fill_null(False))
        .collect()
    )


# The input features of the LDA check of the broad type (S-figure).
LDA_FEATURES = [
    "post_p_spine_synapse",
    "post_p_shaft_synapse",
    "post_p_soma_synapse",
    "post_mean_spine_inputs",
    "post_p_spine_site_is_multi",
    "post_p_spine_synapse_is_multi",
    "nuc_volume",
]


def lda_broad_type(cells: pd.DataFrame) -> pd.Series:
    """The broad type that an LDA on `LDA_FEATURES` predicts for each row of `cells`
    (`post_cells` as pandas), and null for a row with a null feature.

    A quantile transform to a normal, fit on every row with all the features, comes
    first. The LDA trains on the column cells with a curated excitatory or inhibitory
    `broad_type`.
    """
    X = cells[LDA_FEATURES]
    mask = X.notna().all(axis=1)
    train = cells[
        mask & cells["is_column"] & cells["broad_type"].isin(["excitatory", "inhibitory"])
    ]
    # NOTE: `subsample` defaults to 10,000 and there are about 75,000 cells, so an
    # unseeded transformer draws a different sample every run. That moves the LDA
    # boundary, which flips a few borderline cells in the `broad_type_lda_prediction`
    # filters, which moves the S6 Pearson values in the second decimal. Pin the seed so
    # a re-run reproduces the published numbers.
    transformer = QuantileTransformer(output_distribution="normal", random_state=0)
    transformer.fit(X[mask])
    lda = LinearDiscriminantAnalysis()
    lda.fit(transformer.transform(train[LDA_FEATURES]), train["broad_type"].astype(str))
    prediction = pd.Series(index=cells.index, dtype=object)
    prediction[mask] = lda.predict(transformer.transform(X[mask]))
    return prediction
