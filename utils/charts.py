"""All charts in one place, with one consistent look (Plotly).

Colour rules, so charts stay readable (also for colour-blind viewers):
  * categories get colours in a FIXED order, and a category keeps its colour everywhere
  * amounts (heatmaps) use one colour from light to dark
  * +/- values (correlations) go red <- grey -> blue, with grey meaning "zero"
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

import config

# Colour-blind-checked palette, always used in this order.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#a3a3a3"
SENTIMENT_COLORS = {"Positive": "#257de0", "Negative": "#ec4647", "Neutral": GREY, "Other": "#f2a600"}
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
RED_BLUE = [[0, "#d63a3b"], [0.25, "#f3a3a3"], [0.5, "#efefef"], [0.75, "#84b9f3"], [1, "#1757ac"]]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#ececf2", "#c9c8d3"

pio.templates["socialscope"] = go.layout.Template(layout=dict(
    font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", size=13, color=INK_2),
    title=dict(font=dict(size=16, color=INK), x=0, xanchor="left", y=0.97),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=PALETTE,
    xaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", automargin=True),
    yaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", automargin=True),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="", bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(color=INK)),
    margin=dict(l=8, r=8, t=64, b=8),
    bargap=0.4, barcornerradius=4,
))
pio.templates.default = "plotly_white+socialscope"


def colors_for(values) -> dict:
    """Same category -> same colour on every chart (sorted, so the order is stable)."""
    names = sorted(pd.Series(list(values)).dropna().astype(str).unique())
    return {n: PALETTE[i] if i < len(PALETTE) else GREY for i, n in enumerate(names)}


def _finish(fig, title, x=None, y=None, height=400):
    fig.update_layout(title=title, height=height, legend_title_text="")
    if x is not None:
        fig.update_xaxes(title_text=x)
    if y is not None:
        fig.update_yaxes(title_text=y)
    return fig


# ---------------------------------------------------------------------------
# Basic charts
# ---------------------------------------------------------------------------
def bar(df, x, y, title, horizontal=False, x_label=None, y_label=None, color=None,
        colors=None, labels=False, height=400):
    """Bar chart. One colour unless `color` names a column to colour by."""
    axes = dict(x=y, y=x, orientation="h") if horizontal else dict(x=x, y=y)
    fig = px.bar(df, **axes, color=color, color_discrete_map=colors,
                 color_discrete_sequence=[PALETTE[0]], text=y if labels else None)
    fig.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False,
                      texttemplate="%{text:.3~f}" if labels else None, textfont_color=INK_2)
    if horizontal:
        fig.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=list(df[x]))
    else:
        fig.update_xaxes(type="category")
    if color:
        fig.update_layout(showlegend=False)
    # Few bars -> wider gaps, so bars stay slim instead of becoming big blocks.
    n = len(df)
    fig.update_layout(bargap=0.7 if n <= 4 else 0.55 if n <= 8 else 0.4 if n <= 15 else 0.3)
    if horizontal:  # the category names already label the axis
        return _finish(fig, title, y_label or y, x_label or "", height)
    return _finish(fig, title, x_label or x, y_label or y, height)


def grouped_bar(df, x, ys, title, y_label, height=360):
    """Bars side by side: one colour per column in `ys`, one group per value of `x`."""
    long = df.melt(id_vars=x, value_vars=ys, var_name="measure", value_name="value")
    long["measure"] = long["measure"].str.replace("avg_", "average ").str.replace("_", " ")
    fig = px.bar(long, x=x, y="value", color="measure", barmode="group", color_discrete_sequence=PALETTE)
    fig.update_traces(marker_line_width=0)
    fig.update_layout(bargap=0.3, bargroupgap=0.08)
    return _finish(fig, title, "", y_label, height)


def histogram(df, column, title, nbins=40, height=400):
    fig = px.histogram(df, x=column, nbins=nbins, color_discrete_sequence=[PALETTE[0]])
    fig.update_traces(marker_line_color="white", marker_line_width=1)
    fig.update_layout(bargap=0.04)
    return _finish(fig, title, column, "Users", height)


def box(df, x, y, title, height=420):
    """Box per group, groups sorted by median."""
    order = df.groupby(x)[y].median().sort_values(ascending=False).index.tolist()
    fig = px.box(df, x=x, y=y, category_orders={x: order}, points=False,
                 color_discrete_sequence=[PALETTE[0]])
    return _finish(fig, title, x, y, height)


def stacked_share(table, title, x_label, colors=None, height=400):
    """100% stacked bars from a table whose rows add up to 100."""
    fig = go.Figure()
    colors = colors or colors_for(table.columns)
    for c in table.columns:
        fig.add_bar(name=str(c), x=table.index.astype(str), y=table[c],
                    marker=dict(color=colors.get(str(c), GREY), line=dict(color="white", width=2)),
                    hovertemplate=f"{c}: %{{y:.1f}}%<extra>%{{x}}</extra>")
    fig.update_layout(barmode="stack", barcornerradius=0, bargap=0.45, legend_traceorder="normal")
    return _finish(fig, title, x_label, "Share of posts (%)", height)


def heatmap(matrix, title, diverging=False, fmt=".2f", x_label="", y_label="", height=500):
    """Correlations (diverging, -1..1) or counts (one colour, light -> dark)."""
    scale = RED_BLUE if diverging else [[i / (len(BLUES) - 1), c] for i, c in enumerate(BLUES)]
    fig = go.Figure(go.Heatmap(
        z=matrix.to_numpy(float), x=[str(c) for c in matrix.columns], y=[str(i) for i in matrix.index],
        colorscale=scale, zmid=0 if diverging else None,
        zmin=-1 if diverging else None, zmax=1 if diverging else None,
        texttemplate=f"%{{z:{fmt}}}", textfont=dict(size=10), xgap=2, ygap=2,
        hovertemplate="%{y} × %{x}: %{z:" + fmt + "}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return _finish(fig, title, x_label, y_label, height)


def line(df, x, ys, title, x_label=None, y_label=None, colors=None, height=400):
    """One line per column in `ys`."""
    fig = go.Figure()
    for i, col in enumerate(ys):
        c = (colors or {}).get(col, PALETTE[i % len(PALETTE)])
        fig.add_scatter(x=df[x], y=df[col], name=col, mode="lines+markers",
                        line=dict(color=c, width=2), marker=dict(size=8, line=dict(color="white", width=2)))
    fig.update_layout(hovermode="x unified", showlegend=len(ys) > 1)
    return _finish(fig, title, x_label or x, y_label, height)


def scatter(df, x, y, title, color=None, colors=None, continuous=False, hover=None,
            size=6, opacity=0.7, height=480):
    """Scatter plot, optionally coloured by a category or (continuous=True) a number."""
    extra = dict(color_continuous_scale=BLUES[2:]) if continuous else dict(color_discrete_map=colors)
    fig = px.scatter(df, x=x, y=y, color=color, hover_data=hover, opacity=opacity,
                     color_discrete_sequence=[PALETTE[0]], **extra)
    fig.update_traces(marker=dict(size=size, line=dict(width=0)))
    return _finish(fig, title, x, y, height)


def scatter_3d(df, x, y, z, color, title, colors):
    fig = px.scatter_3d(df, x=x, y=y, z=z, color=color, opacity=0.6, color_discrete_map=colors)
    fig.update_traces(marker=dict(size=3))
    return _finish(fig, title, height=600)


def radar(values: pd.DataFrame, title: str):
    """Each column of `values` is one shape; each row is one axis (scaled 0-1)."""
    fig = go.Figure()
    names = [config.SHORT_NAMES.get(a, a.replace("_", " ")) for a in values.index]
    axes = names + names[:1]  # repeat the first point to close the shape
    for i, name in enumerate(values.columns):
        r = values[name].tolist()
        fig.add_scatterpolar(r=r + r[:1], theta=axes, name=name,
                             line=dict(color=[PALETTE[0], GREY, PALETTE[1]][i], width=2),
                             fill="toself" if i == 0 else None, fillcolor="rgba(37,125,224,0.12)",
                             hovertemplate="%{theta}: %{r:.2f}<extra>" + name + "</extra>")
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], gridcolor=GRID, showticklabels=False),
                                 angularaxis=dict(gridcolor=GRID), bgcolor="rgba(0,0,0,0)"),
                      legend=dict(y=-0.12, yanchor="top"), margin=dict(l=95, r=95, t=30, b=30))
    return _finish(fig, title, height=500)


# ---------------------------------------------------------------------------
# Charts for specific results
# ---------------------------------------------------------------------------
def k_curve(scores, column, chosen, title, y_label):
    """Elbow / silhouette line with the chosen k highlighted."""
    fig = go.Figure(go.Scatter(x=scores["k"], y=scores[column], mode="lines+markers",
                               line=dict(color=PALETTE[0], width=2), marker=dict(size=8),
                               hovertemplate="k = %{x}<br>%{y:.3f}<extra></extra>"))
    best = scores[scores["k"] == chosen]
    fig.add_scatter(x=best["k"], y=best[column], mode="markers+text", text=[f"k = {chosen}"],
                    textposition="top center", hoverinfo="skip",
                    marker=dict(size=15, color=PALETTE[1], line=dict(color="white", width=2)))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(dtick=1)
    return _finish(fig, title, "k (number of clusters)", y_label, 340)


def model_scores(comparison):
    """One group of bars per model, one bar per metric."""
    fig = grouped_bar(comparison, "model", ["accuracy", "precision", "recall", "f1"],
                      "Test-set scores per model (baselines on the left)", "Score (0–1)", 400)
    return fig.update_yaxes(range=[0, 1])


def confusion(matrix, title):
    """Rows = true class, columns = predicted class; the diagonal is correct."""
    return heatmap(matrix, title, fmt=".0f", x_label="Predicted", y_label="Actual",
                   height=max(320, 50 * len(matrix) + 140))


def sentiment_colors(groups) -> dict:
    return {g: SENTIMENT_COLORS.get(g, GREY) for g in groups}

