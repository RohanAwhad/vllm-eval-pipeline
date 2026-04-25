"""Grafana dashboard JSON generation using plain Python dicts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DashboardGenerator:
    """Generate Grafana-compatible dashboard JSON.

    This class generates Grafana dashboards using plain Python dictionaries,
    avoiding the need for external dependencies like grafanalib.

    Attributes:
        title: Dashboard title.
        datasource: Grafana datasource name.
        panels: List of panel dictionaries.
    """

    def __init__(self, title: str, datasource: str = "Prometheus"):
        """Initialize dashboard generator.

        Args:
            title: Dashboard title.
            datasource: Grafana datasource name (default: "Prometheus").
        """
        self.title = title
        self.datasource = datasource
        self.panels: list[dict[str, Any]] = []
        self._panel_id_counter = 1

    def add_timeseries_panel(
        self,
        title: str,
        expr: str,
        y_axis_label: str,
        grid_pos: tuple[int, int, int, int],
    ) -> None:
        """Add a time series panel.

        Args:
            title: Panel title.
            expr: Prometheus query expression.
            y_axis_label: Y-axis label.
            grid_pos: Grid position tuple (h, w, x, y) where:
                h = height in grid units
                w = width in grid units
                x = x position (column)
                y = y position (row)
        """
        h, w, x, y = grid_pos
        panel: dict[str, Any] = {
            "id": self._panel_id_counter,
            "type": "timeseries",
            "title": title,
            "datasource": {"type": "prometheus", "uid": self.datasource},
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "targets": [
                {
                    "expr": expr,
                    "refId": "A",
                    "legendFormat": "__auto",
                }
            ],
            "fieldConfig": {
                "defaults": {
                    "custom": {
                        "drawStyle": "line",
                        "lineInterpolation": "linear",
                        "lineWidth": 1,
                        "fillOpacity": 10,
                        "showPoints": "never",
                    },
                    "unit": "short",
                },
                "overrides": [],
            },
            "options": {
                "tooltip": {"mode": "multi", "sort": "none"},
                "legend": {"showLegend": True, "displayMode": "list", "placement": "bottom"},
            },
        }

        # Add custom y-axis label if provided
        if y_axis_label:
            panel["fieldConfig"]["defaults"]["custom"]["axisLabel"] = y_axis_label

        self.panels.append(panel)
        self._panel_id_counter += 1

    def add_gauge_panel(
        self,
        title: str,
        expr: str,
        thresholds: list[dict],
        grid_pos: tuple[int, int, int, int],
    ) -> None:
        """Add a gauge panel.

        Args:
            title: Panel title.
            expr: Prometheus query expression.
            thresholds: List of threshold dicts with keys "value" and "color".
                Example: [{"value": 0, "color": "green"}, {"value": 80, "color": "red"}]
            grid_pos: Grid position tuple (h, w, x, y).
        """
        h, w, x, y = grid_pos

        # Convert threshold list to Grafana format
        threshold_steps = [{"color": t["color"], "value": t["value"]} for t in thresholds]

        panel: dict[str, Any] = {
            "id": self._panel_id_counter,
            "type": "gauge",
            "title": title,
            "datasource": {"type": "prometheus", "uid": self.datasource},
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "targets": [
                {
                    "expr": expr,
                    "refId": "A",
                }
            ],
            "fieldConfig": {
                "defaults": {
                    "unit": "percent",
                    "min": 0,
                    "max": 100,
                    "thresholds": {
                        "mode": "absolute",
                        "steps": threshold_steps,
                    },
                },
                "overrides": [],
            },
            "options": {
                "showThresholdLabels": False,
                "showThresholdMarkers": True,
            },
        }

        self.panels.append(panel)
        self._panel_id_counter += 1

    def add_table_panel(
        self,
        title: str,
        targets: list[dict],
        grid_pos: tuple[int, int, int, int],
    ) -> None:
        """Add a table panel.

        Args:
            title: Panel title.
            targets: List of target dicts with keys "expr" and "refId".
                Example: [{"expr": "up", "refId": "A"}]
            grid_pos: Grid position tuple (h, w, x, y).
        """
        h, w, x, y = grid_pos
        panel: dict[str, Any] = {
            "id": self._panel_id_counter,
            "type": "table",
            "title": title,
            "datasource": {"type": "prometheus", "uid": self.datasource},
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "targets": [
                {
                    "expr": t["expr"],
                    "refId": t["refId"],
                    "format": "table",
                    "instant": True,
                }
                for t in targets
            ],
            "options": {
                "showHeader": True,
            },
            "fieldConfig": {
                "defaults": {},
                "overrides": [],
            },
        }

        self.panels.append(panel)
        self._panel_id_counter += 1

    def generate(self) -> dict:
        """Generate complete Grafana dashboard JSON.

        Returns:
            Dict containing complete Grafana dashboard specification.
        """
        return {
            "dashboard": {
                "title": self.title,
                "tags": ["vllm", "benchmark", "performance"],
                "timezone": "browser",
                "schemaVersion": 38,
                "version": 1,
                "refresh": "5s",
                "time": {
                    "from": "now-1h",
                    "to": "now",
                },
                "timepicker": {
                    "refresh_intervals": ["5s", "10s", "30s", "1m", "5m"],
                },
                "panels": self.panels,
                "templating": {
                    "list": [],
                },
                "annotations": {
                    "list": [],
                },
                "editable": True,
                "fiscalYearStartMonth": 0,
                "graphTooltip": 1,
                "links": [],
                "liveNow": False,
                "weekStart": "",
            },
            "overwrite": True,
        }

    def save(self, path: Path) -> None:
        """Save dashboard JSON to file.

        Args:
            path: Output file path.
        """
        dashboard_json = self.generate()
        with open(path, "w") as f:
            json.dump(dashboard_json, f, indent=2)


def generate_vllm_benchmark_dashboard(
    model_name: str = "vLLM",
    datasource: str = "Prometheus",
) -> dict:
    """Generate a pre-configured vLLM benchmark dashboard.

    Creates a comprehensive dashboard with panels for:
    - Throughput over time (generation + prompt)
    - Request latency percentiles
    - GPU and CPU cache usage
    - Request queue metrics (running, waiting, swapped)

    Args:
        model_name: Model name to include in dashboard title.
        datasource: Grafana datasource name.

    Returns:
        Dict containing complete Grafana dashboard JSON.
    """
    gen = DashboardGenerator(
        title=f"{model_name} Benchmark Dashboard",
        datasource=datasource,
    )

    # Row 1: Throughput panels (y=0)
    gen.add_timeseries_panel(
        title="Generation Throughput",
        expr="vllm:avg_generation_throughput_toks_per_s",
        y_axis_label="Tokens/sec",
        grid_pos=(8, 12, 0, 0),
    )

    gen.add_timeseries_panel(
        title="Prompt Throughput",
        expr="vllm:avg_prompt_throughput_toks_per_s",
        y_axis_label="Tokens/sec",
        grid_pos=(8, 12, 12, 0),
    )

    # Row 2: Latency panel (y=8)
    gen.add_timeseries_panel(
        title="Request Latency (P50, P95, P99)",
        expr=(
            'quantile_over_time(0.50, vllm:e2e_request_latency_seconds[1m]) or '
            'quantile_over_time(0.95, vllm:e2e_request_latency_seconds[1m]) or '
            'quantile_over_time(0.99, vllm:e2e_request_latency_seconds[1m])'
        ),
        y_axis_label="Seconds",
        grid_pos=(8, 24, 0, 8),
    )

    # Row 3: Cache usage gauges (y=16)
    gen.add_gauge_panel(
        title="GPU Cache Usage",
        expr="vllm:gpu_cache_usage_perc",
        thresholds=[
            {"value": 0, "color": "green"},
            {"value": 70, "color": "yellow"},
            {"value": 90, "color": "red"},
        ],
        grid_pos=(6, 6, 0, 16),
    )

    gen.add_gauge_panel(
        title="CPU Cache Usage",
        expr="vllm:cpu_cache_usage_perc",
        thresholds=[
            {"value": 0, "color": "green"},
            {"value": 70, "color": "yellow"},
            {"value": 90, "color": "red"},
        ],
        grid_pos=(6, 6, 6, 16),
    )

    # Row 3: Request queue metrics (y=16, right side)
    gen.add_timeseries_panel(
        title="Running Requests",
        expr="vllm:num_requests_running",
        y_axis_label="Count",
        grid_pos=(6, 6, 12, 16),
    )

    gen.add_timeseries_panel(
        title="Waiting Requests",
        expr="vllm:num_requests_waiting",
        y_axis_label="Count",
        grid_pos=(6, 6, 18, 16),
    )

    # Row 4: Swapped requests (y=22)
    gen.add_timeseries_panel(
        title="Swapped Requests",
        expr="vllm:num_requests_swapped",
        y_axis_label="Count",
        grid_pos=(6, 12, 0, 22),
    )

    return gen.generate()
