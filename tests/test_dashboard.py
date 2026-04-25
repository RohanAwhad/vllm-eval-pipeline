"""Tests for Grafana dashboard generator."""
from __future__ import annotations

import json
from pathlib import Path

from dashboards.generator import DashboardGenerator, generate_vllm_benchmark_dashboard


def test_dashboard_generator_initialization() -> None:
    """Test DashboardGenerator initialization."""
    gen = DashboardGenerator(title="Test Dashboard", datasource="TestDS")
    assert gen.title == "Test Dashboard"
    assert gen.datasource == "TestDS"
    assert gen.panels == []
    assert gen._panel_id_counter == 1


def test_add_timeseries_panel() -> None:
    """Test adding a timeseries panel."""
    gen = DashboardGenerator(title="Test", datasource="Prometheus")
    gen.add_timeseries_panel(
        title="Throughput",
        expr="vllm:throughput",
        y_axis_label="Tokens/sec",
        grid_pos=(8, 12, 0, 0),
    )

    assert len(gen.panels) == 1
    panel = gen.panels[0]

    # Verify panel structure
    assert panel["id"] == 1
    assert panel["type"] == "timeseries"
    assert panel["title"] == "Throughput"
    assert panel["datasource"]["type"] == "prometheus"
    assert panel["datasource"]["uid"] == "Prometheus"
    assert panel["gridPos"] == {"h": 8, "w": 12, "x": 0, "y": 0}
    assert len(panel["targets"]) == 1
    assert panel["targets"][0]["expr"] == "vllm:throughput"
    assert panel["targets"][0]["refId"] == "A"
    assert panel["fieldConfig"]["defaults"]["custom"]["axisLabel"] == "Tokens/sec"


def test_add_gauge_panel() -> None:
    """Test adding a gauge panel."""
    gen = DashboardGenerator(title="Test", datasource="Prometheus")
    gen.add_gauge_panel(
        title="GPU Usage",
        expr="vllm:gpu_cache_usage_perc",
        thresholds=[
            {"value": 0, "color": "green"},
            {"value": 80, "color": "red"},
        ],
        grid_pos=(6, 6, 0, 0),
    )

    assert len(gen.panels) == 1
    panel = gen.panels[0]

    # Verify panel structure
    assert panel["id"] == 1
    assert panel["type"] == "gauge"
    assert panel["title"] == "GPU Usage"
    assert panel["gridPos"] == {"h": 6, "w": 6, "x": 0, "y": 0}
    assert panel["fieldConfig"]["defaults"]["unit"] == "percent"
    assert panel["fieldConfig"]["defaults"]["min"] == 0
    assert panel["fieldConfig"]["defaults"]["max"] == 100

    # Verify thresholds
    steps = panel["fieldConfig"]["defaults"]["thresholds"]["steps"]
    assert len(steps) == 2
    assert steps[0] == {"color": "green", "value": 0}
    assert steps[1] == {"color": "red", "value": 80}


def test_add_table_panel() -> None:
    """Test adding a table panel."""
    gen = DashboardGenerator(title="Test", datasource="Prometheus")
    targets = [
        {"expr": "up", "refId": "A"},
        {"expr": "down", "refId": "B"},
    ]
    gen.add_table_panel(
        title="Status",
        targets=targets,
        grid_pos=(8, 12, 0, 0),
    )

    assert len(gen.panels) == 1
    panel = gen.panels[0]

    # Verify panel structure
    assert panel["id"] == 1
    assert panel["type"] == "table"
    assert panel["title"] == "Status"
    assert len(panel["targets"]) == 2
    assert panel["targets"][0]["expr"] == "up"
    assert panel["targets"][0]["refId"] == "A"
    assert panel["targets"][0]["format"] == "table"
    assert panel["targets"][0]["instant"] is True


def test_panel_id_counter_increments() -> None:
    """Test panel ID counter increments for each panel."""
    gen = DashboardGenerator(title="Test", datasource="Prometheus")

    gen.add_timeseries_panel("Panel 1", "expr1", "Y1", (8, 12, 0, 0))
    gen.add_gauge_panel("Panel 2", "expr2", [], (6, 6, 0, 8))
    gen.add_table_panel("Panel 3", [{"expr": "expr3", "refId": "A"}], (8, 12, 12, 0))

    assert len(gen.panels) == 3
    assert gen.panels[0]["id"] == 1
    assert gen.panels[1]["id"] == 2
    assert gen.panels[2]["id"] == 3


def test_generate_produces_valid_structure() -> None:
    """Test generate() produces valid Grafana dashboard structure."""
    gen = DashboardGenerator(title="Test Dashboard", datasource="Prometheus")
    gen.add_timeseries_panel("Test Panel", "test_expr", "Y", (8, 12, 0, 0))

    dashboard = gen.generate()

    # Verify top-level structure
    assert "dashboard" in dashboard
    assert "overwrite" in dashboard
    assert dashboard["overwrite"] is True

    # Verify dashboard structure
    dash = dashboard["dashboard"]
    assert dash["title"] == "Test Dashboard"
    assert "tags" in dash
    assert "vllm" in dash["tags"]
    assert dash["schemaVersion"] == 38
    assert dash["refresh"] == "5s"

    # Verify time settings
    assert "time" in dash
    assert dash["time"]["from"] == "now-1h"
    assert dash["time"]["to"] == "now"

    # Verify panels
    assert "panels" in dash
    assert len(dash["panels"]) == 1

    # Verify other required fields
    assert "templating" in dash
    assert "annotations" in dash
    assert "editable" in dash
    assert dash["editable"] is True


def test_save_writes_json_file(tmp_path: Path) -> None:
    """Test save() writes valid JSON to file."""
    gen = DashboardGenerator(title="Test", datasource="Prometheus")
    gen.add_timeseries_panel("Test", "expr", "Y", (8, 12, 0, 0))

    output_path = tmp_path / "test_dashboard.json"
    gen.save(output_path)

    # Verify file exists
    assert output_path.exists()

    # Verify file contains valid JSON
    with open(output_path) as f:
        data = json.load(f)

    assert "dashboard" in data
    assert data["dashboard"]["title"] == "Test"


def test_generate_vllm_benchmark_dashboard() -> None:
    """Test generate_vllm_benchmark_dashboard produces complete dashboard."""
    dashboard = generate_vllm_benchmark_dashboard(
        model_name="TestModel",
        datasource="TestDS",
    )

    # Verify structure
    assert "dashboard" in dashboard
    dash = dashboard["dashboard"]
    assert dash["title"] == "TestModel Benchmark Dashboard"

    # Verify panels exist
    assert "panels" in dash
    panels = dash["panels"]

    # Should have 8 panels:
    # 1. Generation Throughput
    # 2. Prompt Throughput
    # 3. Request Latency
    # 4. GPU Cache Usage
    # 5. CPU Cache Usage
    # 6. Running Requests
    # 7. Waiting Requests
    # 8. Swapped Requests
    assert len(panels) >= 8

    # Verify panel types
    panel_types = {p["type"] for p in panels}
    assert "timeseries" in panel_types
    assert "gauge" in panel_types

    # Verify panel titles
    panel_titles = {p["title"] for p in panels}
    assert "Generation Throughput" in panel_titles
    assert "Prompt Throughput" in panel_titles
    assert "Request Latency (P50, P95, P99)" in panel_titles
    assert "GPU Cache Usage" in panel_titles
    assert "CPU Cache Usage" in panel_titles
    assert "Running Requests" in panel_titles
    assert "Waiting Requests" in panel_titles
    assert "Swapped Requests" in panel_titles


def test_vllm_dashboard_has_correct_metrics() -> None:
    """Test vLLM dashboard uses correct Prometheus metrics."""
    dashboard = generate_vllm_benchmark_dashboard()
    panels = dashboard["dashboard"]["panels"]

    # Find specific panels and verify their queries
    for panel in panels:
        if panel["title"] == "Generation Throughput":
            assert panel["targets"][0]["expr"] == "vllm:avg_generation_throughput_toks_per_s"
        elif panel["title"] == "Prompt Throughput":
            assert panel["targets"][0]["expr"] == "vllm:avg_prompt_throughput_toks_per_s"
        elif panel["title"] == "GPU Cache Usage":
            assert panel["targets"][0]["expr"] == "vllm:gpu_cache_usage_perc"
        elif panel["title"] == "CPU Cache Usage":
            assert panel["targets"][0]["expr"] == "vllm:cpu_cache_usage_perc"
        elif panel["title"] == "Running Requests":
            assert panel["targets"][0]["expr"] == "vllm:num_requests_running"
        elif panel["title"] == "Waiting Requests":
            assert panel["targets"][0]["expr"] == "vllm:num_requests_waiting"
        elif panel["title"] == "Swapped Requests":
            assert panel["targets"][0]["expr"] == "vllm:num_requests_swapped"


def test_vllm_dashboard_gauge_thresholds() -> None:
    """Test vLLM dashboard gauge panels have proper thresholds."""
    dashboard = generate_vllm_benchmark_dashboard()
    panels = dashboard["dashboard"]["panels"]

    # Find gauge panels
    gauge_panels = [p for p in panels if p["type"] == "gauge"]
    assert len(gauge_panels) >= 2  # GPU and CPU cache gauges

    for panel in gauge_panels:
        # Verify thresholds exist
        thresholds = panel["fieldConfig"]["defaults"]["thresholds"]
        assert "steps" in thresholds
        steps = thresholds["steps"]

        # Should have at least 2 threshold steps
        assert len(steps) >= 2

        # Verify threshold structure
        for step in steps:
            assert "color" in step
            assert "value" in step


def test_dashboard_json_is_importable_format(tmp_path: Path) -> None:
    """Test dashboard JSON is in Grafana importable format."""
    dashboard = generate_vllm_benchmark_dashboard()

    # Save to file
    output_path = tmp_path / "dashboard.json"
    with open(output_path, "w") as f:
        json.dump(dashboard, f, indent=2)

    # Read back and verify
    with open(output_path) as f:
        data = json.load(f)

    # Grafana import expects these top-level keys
    assert "dashboard" in data
    assert "overwrite" in data

    # Dashboard should have required fields
    dash = data["dashboard"]
    required_fields = [
        "title",
        "panels",
        "schemaVersion",
        "version",
        "time",
        "templating",
        "annotations",
    ]
    for field in required_fields:
        assert field in dash, f"Missing required field: {field}"


def test_empty_dashboard_generates_valid_json() -> None:
    """Test generating dashboard with no panels still produces valid JSON."""
    gen = DashboardGenerator(title="Empty", datasource="Prometheus")
    dashboard = gen.generate()

    assert "dashboard" in dashboard
    assert dashboard["dashboard"]["title"] == "Empty"
    assert dashboard["dashboard"]["panels"] == []


def test_multiple_panels_have_unique_ids() -> None:
    """Test multiple panels get unique IDs."""
    gen = DashboardGenerator(title="Test", datasource="Prometheus")

    # Add 10 panels
    for i in range(10):
        gen.add_timeseries_panel(f"Panel {i}", f"expr{i}", "Y", (8, 12, 0, i * 8))

    # Collect all panel IDs
    panel_ids = {p["id"] for p in gen.panels}

    # All IDs should be unique
    assert len(panel_ids) == 10
    assert panel_ids == set(range(1, 11))
