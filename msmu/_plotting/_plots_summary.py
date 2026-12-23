"""Summary plot facades for identification and intersection visualizations."""

from typing import Any

import mudata as md
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .._utils._mudata import get_mudata
from ._decoy import add_decoy_bar_segments, resolve_decoy_data
from ._pdata import PlotData
from ._ptypes import PlotBar
from ._template import DEFAULT_TEMPLATE
from ._utils import PlotContext, finalize_figure


def _build_upset_figure(
    data: tuple[pd.DataFrame, pd.Series],
    **layout_kwargs: Any,
) -> go.Figure:
    """Build an Upset figure from combination and item counts."""
    combination_counts, item_counts = data

    fig = make_subplots(
        rows=2,
        cols=2,
        row_heights=[0.2, 0.8],
        column_widths=[0.2, 0.8],
        shared_xaxes=True,
        shared_yaxes=True,
        vertical_spacing=0,
        horizontal_spacing=0,
    )

    fig.add_trace(
        go.Bar(
            x=combination_counts["combination"].tolist(),
            y=combination_counts["count"].tolist(),
            text=combination_counts["count"].tolist(),
            textposition="auto",
            texttemplate="%{text:,d}",
            name="combination",
            showlegend=False,
            hovertemplate="Sets: %{x}<br>Count: %{y:,d}<extra></extra>",
            marker=dict(color="#1f77b4"),
        ),
        row=1,
        col=2,
    )

    set_names = item_counts.index.tolist()
    for _, row in combination_counts.iterrows():
        combination = row["combination"]
        for position, set_name in enumerate(set_names):
            fig.add_trace(
                go.Scatter(
                    x=[str(combination)],
                    y=[set_name],
                    mode="markers",
                    marker=dict(
                        color="#444444" if str(combination)[position] == "1" else "white",
                        size=10,
                        line=dict(color="#111111", width=2),
                    ),
                    showlegend=False,
                    hovertemplate="Sample: %{y}<extra></extra>",
                ),
                row=2,
                col=2,
            )

    fig.add_trace(
        go.Bar(
            x=item_counts.values.tolist(),
            y=set_names,
            text=item_counts.values.tolist(),
            textposition="auto",
            texttemplate="%{text:,d}",
            orientation="h",
            showlegend=False,
            hovertemplate="Sample: %{y}<br>Count: %{x:,d}<extra></extra>",
            marker=dict(color="#1f77b4"),
        ),
        row=2,
        col=1,
    )

    fig.update_xaxes(autorange="reversed", tickformat=",d", row=2, col=1)
    fig.update_xaxes(ticklen=0, showticklabels=False, row=1, col=2)
    fig.update_xaxes(ticklen=0, showticklabels=False, row=2, col=2)

    fig.update_yaxes(
        autorange="reversed",
        showticklabels=False,
        ticklen=0,
        side="right",
        row=2,
        col=1,
    )
    fig.update_yaxes(side="right", tickformat=",d", showticklabels=True, row=1, col=2)
    fig.update_yaxes(side="right", showticklabels=True, row=2, col=2)

    fig.update_layout(**layout_kwargs)
    return fig


def plot_id(
    mdata: md.MuData,
    modality: str,
    *,
    layer: str | None = None,
    groupby: str | None = None,
    colorby: str | None = None,
    template: str = DEFAULT_TEMPLATE,
    obs_column: str | None = None,
    include_decoy: bool = False,
    **kwargs: str,
) -> go.Figure:
    """Plot the number of identified features per group.

    Parameters:
        mdata: `MuData` containing the selected modality and observation metadata.
        modality: Name of the modality to plot, such as `"protein"` or `"psm"`.
        layer: Quantification layer; `None` reads `.X`.
        groupby: Grouping column in observation metadata (or feature metadata where supported). `None` uses the resolved `obs_column`.
        colorby: Observation column used to assign sample colors when `groupby` resolves to `obs_column`; ignored for other groupings. `None` uses the template palette.
        template: Registered `plotly` template name, normally `"msmu"`.
        obs_column: Sample identifier in `mdata.obs`. If omitted, uses `.uns["plotting"]["default_obs_column"]`, then `source name`/`source_name`/`sample`/`filename`, then the observation index.
        include_decoy: Also count the decoy features (`.var["decoy"] == 1`), as a grey hatched segment on top of each group's bar. Default `False` counts targets only.
        kwargs: Additional `plotly` layout options, for example `width=800` or `title_text="QC"`.

    Returns:
        `plotly` `Figure`. Call `.show()` to display or `.write_html("plot.html")` to export.

    Notes:
        With quantification, counts features with a non-missing value in any sample of each group. Feature grouping or an all-zero/empty quantification matrix uses annotation counts instead. Quantification and embeddings are unchanged. Resolving an existing sample-identifier column can convert that column in `mdata.obs` to categorical; pass a copy to preserve its dtype.

    Examples:
        ```python
        import msmu as mm
        fig = mm.pl.plot_id(mdata, modality="protein")
        fig.show()
        ```
    """
    context = PlotContext.grouped(
        mdata,
        modality,
        groupby=groupby,
        obs_column=obs_column,
        colorby=colorby,
        layer=layer,
        template=template,
    )
    if context.groupby is None:
        raise ValueError("plot_id requires a grouping column.")

    title_text = f"Number of {context.modality_label}s"
    xaxis_title = f"{context.groupby.capitalize()}"
    yaxis_title = f"Number of {context.modality_label}s"
    hovertemplate = f"{xaxis_title}: %{{x}}<br>{yaxis_title}: %{{y:,d}}<extra></extra>"

    data = PlotData(
        context.mdata,
        context.modality,
        layer=context.layer,
        obs_column=context.obs_column,
    )
    plot = PlotBar(
        data=data.prep_id_bar(context.groupby, obs_column=context.obs_column),
        x=context.groupby,
        y="_count",
        name=context.groupby,
        hovertemplate=hovertemplate,
        text="_count",
    )
    fig = plot.figure()
    decoy_data = resolve_decoy_data(data, include_decoy)
    if decoy_data is not None:
        add_decoy_bar_segments(
            fig,
            decoy_data.prep_id_bar(context.groupby, obs_column=context.obs_column),
            x=context.groupby,
            y="_count",
            hovertemplate=hovertemplate,
        )
    fig.update_layout(
        title_text=title_text,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        yaxis_tickformat=",d",
        showlegend=True,
        legend=dict(title_text=f"{context.groupby.capitalize()}"),
    )
    fig.update_traces(texttemplate="%{y:,d}")

    return finalize_figure(fig, context=context, layout_kwargs=kwargs, apply_color=True)


def plot_upset(
    mdata: md.MuData,
    modality: str = "protein",
    *,
    layer: str | None = None,
    subset: str | None = None,
    subset_column: str | None = None,
    groupby: str | None = None,
    obs_column: str | None = None,
    **kwargs: str,
) -> go.Figure:
    """Show feature intersections across observation groups.

    Parameters:
        mdata: `MuData` containing the selected modality and observation metadata.
        modality: Name of the modality to plot, such as `"protein"` or `"psm"`.
        layer: Quantification layer; `None` reads `.X`.
        subset: Optional value to select in `subset_column` before plotting.
        subset_column: Observation column used for `subset`; omitted values use the same sample-identifier resolution as `obs_column`.
        groupby: Grouping column in observation metadata (or feature metadata where supported). `None` uses the resolved `obs_column`.
        obs_column: Sample identifier in `mdata.obs`. If omitted, uses `.uns["plotting"]["default_obs_column"]`, then `source name`/`source_name`/`sample`/`filename`, then the observation index.
        kwargs: Additional `plotly` layout options, for example `width=800` or `title_text="QC"`.

    Returns:
        `plotly` `Figure`. Call `.show()` to display or `.write_html("plot.html")` to export.

    Notes:
        Intersections are based on non-missing quantification. `groupby` must resolve to an observation grouping. Quantification and embeddings are unchanged. Resolving an existing sample-identifier column can convert that column in `mdata.obs` to categorical; pass a copy to preserve its dtype.

    Examples:
        ```python
        import msmu as mm
        fig = mm.pl.plot_upset(mdata, modality="protein")
        fig.show()
        ```
    """
    subset_context = PlotContext.obs_only(mdata, modality, obs_column=subset_column, layer=layer)

    if subset is not None:
        mdata = get_mudata(mdata[mdata.obs[subset_context.obs_column] == subset].copy())

    context = PlotContext.grouped(mdata, modality, groupby=groupby, obs_column=obs_column, layer=layer)
    if context.groupby is None:
        raise ValueError("plot_upset requires a grouping column.")

    title_text = f"Intersection of Proteins among {context.groupby.capitalize()}"

    data = PlotData(
        context.mdata,
        context.modality,
        layer=context.layer,
        obs_column=context.obs_column,
    )
    fig = _build_upset_figure(data.prep_id_upset(context.groupby, context.obs_column))
    fig.update_layout(title_text=title_text)

    return finalize_figure(fig, context=context, layout_kwargs=kwargs)
