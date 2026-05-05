import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.stattools import acf as sm_acf
from statsmodels.tsa.stattools import pacf as sm_pacf


def _base_layout(height: int, title: str | None = None) -> dict:
    layout = {
        "height": height,
        "hovermode": "x unified",
        "margin": {"l": 40, "r": 20, "t": 60 if title else 30, "b": 40},
    }
    if title:
        layout["title"] = {"text": title}
    return layout


def _confidence_band(series: pd.Series) -> float:
    return 1.96 / np.sqrt(len(series))


def _add_correlation_panel(
    fig: go.Figure,
    values,
    confidence_band: float,
    row: int,
    col: int,
) -> None:
    lags = list(range(len(values)))
    fig.add_trace(
        go.Bar(
            x=lags,
            y=values,
            showlegend=False,
            marker_color="#1f77b4",
            hovertemplate="Lag=%{x}<br>Value=%{y:.3f}<extra></extra>",
        ),
        row=row,
        col=col,
    )
    fig.add_hline(y=0, line_width=1, line_color="#666666", row=row, col=col)
    fig.add_hline(
        y=confidence_band,
        line_width=1,
        line_dash="dot",
        line_color="#d62728",
        row=row,
        col=col,
    )
    fig.add_hline(
        y=-confidence_band,
        line_width=1,
        line_dash="dot",
        line_color="#d62728",
        row=row,
        col=col,
    )
    fig.update_xaxes(title_text="Lag", row=row, col=col)


def build_autocorr_series(series: pd.Series, differencing_order: int) -> pd.Series:
    if differencing_order > 0:
        return series.diff(differencing_order).dropna()
    return series.dropna()


def create_single_series_acf_pacf(series: pd.Series, lags: int, title: str) -> go.Figure:
    acf_values = sm_acf(series, nlags=lags, fft=False)
    pacf_values = sm_pacf(series, nlags=lags, method="ywm")
    confidence_band = _confidence_band(series)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("ACF", "PACF"),
        horizontal_spacing=0.12,
    )

    _add_correlation_panel(fig, acf_values, confidence_band, row=1, col=1)
    _add_correlation_panel(fig, pacf_values, confidence_band, row=1, col=2)

    fig.update_yaxes(title_text="Correlation", row=1, col=1)
    fig.update_yaxes(title_text="Correlation", row=1, col=2)
    fig.update_layout(**_base_layout(height=400, title=title))
    return fig


def create_weekly_oe_qty_acf_pacf(
    week_df: pd.DataFrame,
    differencing_order: int = 1,
    lags: int = 20,
    column: str = "oe_qty",
) -> go.Figure:
    series = build_autocorr_series(week_df[column], differencing_order)
    title = f"ACF and PACF for Weekly {column} (DIFFERENCING_ORDER={differencing_order})"
    return create_single_series_acf_pacf(series, lags=lags, title=title)
