"""Plotly charts with a dark wildlife theme."""
from __future__ import annotations

from collections import Counter

import pandas as pd
import plotly.graph_objects as go

from analytics.statistics import confidence_bins
from config.settings import DIET_COLORS_HEX

BG = "rgba(0,0,0,0)"
FONT = dict(family="Inter, Segoe UI, sans-serif", color="#e8efe9")


def _layout(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=16)), paper_bgcolor=BG, plot_bgcolor=BG,
                      font=FONT, height=height, margin=dict(l=20, r=20, t=50, b=30),
                      legend=dict(bgcolor=BG))
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.07)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.07)")
    return fig


def _empty(title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text="No data yet", showarrow=False, font=dict(size=16, color="#8a9a90"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, title, 280)


def species_bar(animals: list[dict], title: str = "Species distribution") -> go.Figure:
    if not animals:
        return _empty(title)
    df = pd.DataFrame(animals).groupby(["species", "diet"]).size().reset_index(name="count")
    fig = go.Figure(go.Bar(x=df["species"], y=df["count"],
                           marker_color=[DIET_COLORS_HEX.get(d, "#888") for d in df["diet"]],
                           text=df["count"], textposition="outside"))
    return _layout(fig, title)


def diet_pie(animals: list[dict], title: str = "Dietary category distribution") -> go.Figure:
    if not animals:
        return _empty(title)
    c = Counter(a["diet"] for a in animals)
    fig = go.Figure(go.Pie(labels=[k.title() for k in c], values=list(c.values()), hole=0.55,
                           marker=dict(colors=[DIET_COLORS_HEX.get(k, "#888") for k in c])))
    return _layout(fig, title)


def confidence_hist(animals: list[dict], title: str = "Detection confidence distribution") -> go.Figure:
    if not animals:
        return _empty(title)
    bins = confidence_bins(animals)
    fig = go.Figure(go.Bar(x=list(bins), y=list(bins.values()), marker_color="#2fbf8f"))
    return _layout(fig, title)


def carnivore_bar(animals: list[dict], title: str = "Carnivore detections by species") -> go.Figure:
    carn = [a for a in animals if a["diet"] == "carnivore"]
    if not carn:
        return _empty(title)
    c = Counter(a["species"] for a in carn)
    fig = go.Figure(go.Bar(x=list(c), y=list(c.values()), marker_color=DIET_COLORS_HEX["carnivore"],
                           text=list(c.values()), textposition="outside"))
    return _layout(fig, title)


def video_timeline(timeline: list[dict], title: str = "Video timeline") -> go.Figure:
    if not timeline:
        return _empty(title)
    df = pd.DataFrame(timeline)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["t"], y=df["animals"], name="Animals in frame", mode="lines",
                             line=dict(color=DIET_COLORS_HEX["herbivore"], width=2)))
    fig.add_trace(go.Scatter(x=df["t"], y=df["carnivores"], name="Carnivores in frame", mode="lines",
                             line=dict(color=DIET_COLORS_HEX["carnivore"], width=2)))
    fig.update_xaxes(title="Time (s)")
    fig.update_yaxes(title="Detections in frame", dtick=1)
    return _layout(fig, title)


def history_trend(sessions: pd.DataFrame, title: str = "Detections per session") -> go.Figure:
    if sessions is None or sessions.empty:
        return _empty(title)
    df = sessions.sort_values("id")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["id"].astype(str), y=df["carnivores"], name="Carnivores",
                         marker_color=DIET_COLORS_HEX["carnivore"]))
    fig.add_trace(go.Bar(x=df["id"].astype(str), y=df["herbivores"] + df["omnivores"],
                         name="Herbivores + omnivores", marker_color=DIET_COLORS_HEX["herbivore"]))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Session #")
    return _layout(fig, title)
