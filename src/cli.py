"""CLI entrypoint using Typer."""
from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from src.benchmark import BenchmarkRunner
from src.config import BenchmarkConfig, ServerConfig
from src.logging import configure_logging
from src.results import ResultStore
from src.sweep import SweepConfig, ParameterSweep

app = typer.Typer(help="vLLM Benchmark Pipeline CLI")
console = Console()


@app.command()
def run(
    model: str = typer.Option(..., help="HuggingFace model ID or path"),
    workload: str = typer.Option("throughput", help="Workload profile name"),
    duration: int = typer.Option(300, help="Measurement duration in seconds"),
    warmup_duration: int = typer.Option(60, help="Warmup duration in seconds"),
    tensor_parallel_size: int = typer.Option(1, help="Number of GPUs for tensor parallelism"),
    max_num_seqs: int = typer.Option(128, help="Maximum number of parallel sequences"),
    gpu_memory_utilization: float = typer.Option(
        0.90, help="GPU memory utilization fraction"
    ),
    enforce_eager: bool = typer.Option(False, help="Disable CUDA graphs"),
    enable_chunked_prefill: bool = typer.Option(False, help="Enable chunked prefill"),
    port: int = typer.Option(8000, help="Server port"),
    output_dir: str = typer.Option("results", help="Output directory for results"),
    json_logs: bool = typer.Option(False, help="Use JSON logging format"),
    profile: str | None = typer.Option(
        None,
        help="Override GuideLLM profile "
        "(sweep, throughput, synchronous, poisson, concurrent, constant)",
    ),
    data: str | None = typer.Option(
        None, help="Data config (e.g. 'prompt_tokens=256,output_tokens=128')"
    ),
    detect_saturation: bool = typer.Option(
        True,
        "--detect-saturation/--no-detect-saturation",
        help="Enable oversaturation detection",
    ),
    rate: list[float] | None = typer.Option(
        None, help="Rate values for GuideLLM profile"
    ),
    output_formats: str = typer.Option(
        "json", help="GuideLLM output formats, comma-separated (json,csv,html)"
    ),
    guidellm_output_dir: str | None = typer.Option(
        None, help="Directory for GuideLLM native output"
    ),
) -> None:
    """Run a benchmark with the specified configuration."""
    # Configure logging
    configure_logging(json_output=json_logs)

    # Build config
    server_config = ServerConfig(
        tensor_parallel_size=tensor_parallel_size,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=enforce_eager,
        enable_chunked_prefill=enable_chunked_prefill,
    )

    config = BenchmarkConfig(
        model=model,
        server=server_config,
        workload=workload,
        duration=duration,
        warmup_duration=warmup_duration,
        port=port,
        profile=profile,
        data=data,
        detect_saturation=detect_saturation,
        rate=rate if rate is not None else None,
        output_formats=output_formats.split(",") if output_formats else ["json"],
        guidellm_output_dir=guidellm_output_dir,
    )

    # Display configuration
    console.print("\n[bold blue]Benchmark Configuration[/bold blue]")
    table = Table(show_header=False)
    table.add_row("Model", model)
    table.add_row("Workload", workload)
    table.add_row("Duration", f"{duration}s")
    table.add_row("Warmup", f"{warmup_duration}s")
    table.add_row("Tensor Parallel", str(tensor_parallel_size))
    table.add_row("Max Sequences", str(max_num_seqs))
    table.add_row("GPU Memory", f"{gpu_memory_utilization:.0%}")
    if profile:
        table.add_row("Profile Override", profile)
    if data:
        table.add_row("Data Config", data)
    table.add_row("Detect Saturation", "Yes" if detect_saturation else "No")
    console.print(table)
    console.print()

    # Run benchmark
    console.print("[bold green]Starting benchmark...[/bold green]")
    runner = BenchmarkRunner()

    try:
        result = asyncio.run(runner.run(config))
    except Exception as e:
        console.print(f"[bold red]Benchmark failed:[/bold red] {e}")
        raise typer.Exit(1)

    # Display results
    console.print("\n[bold blue]Benchmark Results[/bold blue]")
    results_table = Table(show_header=True)
    results_table.add_column("Metric")
    results_table.add_column("Value")

    if result.metrics.throughput_tps is not None:
        results_table.add_row("Throughput", f"{result.metrics.throughput_tps:.2f} tok/s")
    if result.metrics.latency_p50_ms is not None:
        results_table.add_row("Latency P50", f"{result.metrics.latency_p50_ms:.2f} ms")
    if result.metrics.latency_p95_ms is not None:
        results_table.add_row("Latency P95", f"{result.metrics.latency_p95_ms:.2f} ms")
    if result.metrics.latency_p99_ms is not None:
        results_table.add_row("Latency P99", f"{result.metrics.latency_p99_ms:.2f} ms")
    if result.metrics.ttft_p50_ms is not None:
        results_table.add_row("TTFT P50", f"{result.metrics.ttft_p50_ms:.2f} ms")
    if result.metrics.ttft_p95_ms is not None:
        results_table.add_row("TTFT P95", f"{result.metrics.ttft_p95_ms:.2f} ms")
    if result.metrics.itl_p50_ms is not None:
        results_table.add_row("ITL P50", f"{result.metrics.itl_p50_ms:.2f} ms")
    if result.metrics.itl_p95_ms is not None:
        results_table.add_row("ITL P95", f"{result.metrics.itl_p95_ms:.2f} ms")
    if result.metrics.itl_p99_ms is not None:
        results_table.add_row("ITL P99", f"{result.metrics.itl_p99_ms:.2f} ms")
    if result.metrics.ttft_p99_ms is not None:
        results_table.add_row("TTFT P99", f"{result.metrics.ttft_p99_ms:.2f} ms")
    if result.metrics.gpu_cache_usage_avg is not None:
        results_table.add_row(
            "GPU Cache Usage", f"{result.metrics.gpu_cache_usage_avg:.1f}%"
        )
    if result.metrics.request_concurrency is not None:
        results_table.add_row("Concurrency", f"{result.metrics.request_concurrency:.1f}")
    if result.metrics.total_requests is not None:
        results_table.add_row("Total Requests", str(result.metrics.total_requests))
    if result.metrics.total_errors is not None:
        results_table.add_row("Total Errors", str(result.metrics.total_errors))

    console.print(results_table)

    # Save result
    store = ResultStore(output_dir)
    output_path = store.save(result)
    console.print(f"\n[bold green]✓[/bold green] Results saved to: {output_path}")


@app.command()
def sweep(
    config: Path = typer.Option(..., help="Path to YAML sweep config"),
    duration: int | None = typer.Option(None, help="Override duration from config"),
    dry_run: bool = typer.Option(False, help="Show configs without running"),
    resume: bool = typer.Option(True, help="Skip completed configs"),
    random_samples: int | None = typer.Option(None, help="Random sample N configs"),
    output_dir: str = typer.Option("results", help="Output directory"),
    json_logs: bool = typer.Option(False, help="JSON logging format"),
) -> None:
    """Run a parameter sweep from YAML configuration."""
    # Configure logging
    configure_logging(json_output=json_logs)

    # Load sweep config
    try:
        sweep_config = SweepConfig.from_yaml(config)
    except Exception as e:
        console.print(f"[bold red]Failed to load config:[/bold red] {e}")
        raise typer.Exit(1)

    # Override duration if specified
    if duration is not None:
        sweep_config.duration = duration

    # Create parameter sweep
    param_sweep = ParameterSweep(
        param_grid=sweep_config.parameters, workload=sweep_config.workload
    )

    # Generate configs
    if random_samples is not None:
        configs = param_sweep.random_sample(random_samples)
    else:
        configs = list(param_sweep.generate_configs())

    # Display sweep configuration
    console.print("\n[bold blue]Parameter Sweep Configuration[/bold blue]")
    info_table = Table(show_header=False)
    info_table.add_row("Config File", str(config))
    info_table.add_row("Model", sweep_config.model)
    info_table.add_row("Workload", sweep_config.workload)
    info_table.add_row("Duration", f"{sweep_config.duration}s")
    info_table.add_row("Warmup", f"{sweep_config.warmup_duration}s")
    info_table.add_row("Total Configs", str(len(configs)))
    if random_samples is not None:
        info_table.add_row("Sampling", f"Random ({random_samples} requested)")
    else:
        info_table.add_row("Sampling", "Full grid search")
    info_table.add_row("Resume", "Yes" if resume else "No")
    console.print(info_table)

    # Estimate total time
    # Each config: warmup + duration + ~30s overhead for server startup/shutdown
    time_per_config = sweep_config.warmup_duration + sweep_config.duration + 30
    estimated_time = param_sweep.estimate_duration(time_per_config)
    console.print(f"\n[yellow]Estimated total time:[/yellow] {estimated_time}\n")

    # Dry run: show all configs
    if dry_run:
        console.print("[bold blue]Configuration Preview (dry run)[/bold blue]\n")
        configs_table = Table(show_header=True)
        configs_table.add_column("#", style="dim")
        configs_table.add_column("Hash", style="cyan")

        # Add columns for each parameter
        param_names = list(sweep_config.parameters.keys())
        for param_name in param_names:
            configs_table.add_column(param_name)

        # Add rows for each config
        for idx, cfg in enumerate(configs, 1):
            row = [str(idx), param_sweep.config_hash(cfg)]
            for param_name in param_names:
                value = cfg.get(param_name, "")
                row.append(str(value))
            configs_table.add_row(*row)

        console.print(configs_table)
        console.print(
            "\n[bold green]Dry run complete.[/bold green] "
            "Run without --dry-run to execute sweep."
        )
        return

    # Run sweep
    console.print("[bold green]Starting parameter sweep...[/bold green]\n")

    runner = BenchmarkRunner()
    completed_configs = 0
    failed_configs = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("•"),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Running sweep...", total=len(configs))

        def on_progress(current: int, total: int, result):
            """Update progress bar after each config."""
            nonlocal completed_configs, failed_configs
            if result is not None:
                completed_configs += 1
            elif current > 0:  # Not skipped, so it failed
                # Check if it was skipped or failed by looking at logs
                # For now, we'll just count non-None results as completed
                pass
            progress.update(task, completed=current)

        try:
            results, failures = asyncio.run(
                runner.run_sweep(
                    sweep_config=sweep_config,
                    results_dir=output_dir,
                    resume=resume,
                    random_samples=random_samples,
                    on_progress=on_progress,
                )
            )
        except Exception as e:
            console.print(f"\n[bold red]Sweep failed:[/bold red] {e}")
            raise typer.Exit(1)

    console.print("\n[bold blue]Sweep Summary[/bold blue]")
    summary_table = Table(show_header=False)
    summary_table.add_row("Total Configs", str(len(configs)))
    summary_table.add_row("Completed", str(len(results)))
    summary_table.add_row("Skipped", str(len(configs) - len(results) - len(failures)))
    summary_table.add_row("Failed", str(len(failures)))
    console.print(summary_table)

    console.print(f"\n[bold green]✓[/bold green] Sweep complete. Results saved to: {output_dir}")


@app.command()
def analyze(
    results_dir: Path = typer.Option(..., help="Directory containing benchmark results"),
    workload: str | None = typer.Option(None, help="Filter by workload type"),
    objective: str = typer.Option(
        "max_throughput",
        help="Optimization objective (max_throughput | min_latency | balanced)",
    ),
    top_n: int = typer.Option(10, help="Number of top results to show"),
    show_pareto: bool = typer.Option(False, help="Show Pareto frontier"),
    group_by: str | None = typer.Option(None, help="Group results by parameter name"),
) -> None:
    """Analyze benchmark results and find optimal configurations."""
    from src.analyzer import ResultAnalyzer

    # Load results
    try:
        analyzer = ResultAnalyzer.from_directory(results_dir, workload=workload)
    except Exception as e:
        console.print(f"[bold red]Failed to load results:[/bold red] {e}")
        raise typer.Exit(1)

    if not analyzer.results:
        console.print(f"[yellow]No results found in {results_dir}[/yellow]")
        if workload:
            console.print(f"[yellow]Workload filter: {workload}[/yellow]")
        return

    console.print(f"\n[bold blue]Loaded {len(analyzer.results)} results[/bold blue]")
    if workload:
        console.print(f"[dim]Workload: {workload}[/dim]")
    console.print()

    # Show comparison table
    console.print(f"[bold blue]Top {top_n} Configurations ({objective})[/bold blue]\n")

    try:
        optimal = analyzer.find_optimal(objective)[:top_n]
    except ValueError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)

    if not optimal:
        console.print("[yellow]No results with required metrics for this objective[/yellow]")
        return

    # Create comparison table
    comp_table = Table(show_header=True)
    comp_table.add_column("Rank", style="cyan", justify="right")
    comp_table.add_column("TP Size", justify="right")
    comp_table.add_column("Max Seqs", justify="right")
    comp_table.add_column("GPU Mem", justify="right")
    comp_table.add_column("Throughput\n(tok/s)", justify="right")
    comp_table.add_column("Latency P95\n(ms)", justify="right")
    comp_table.add_column("Cache Usage\n(%)", justify="right")

    for rank, result in enumerate(optimal, 1):
        comp_table.add_row(
            str(rank),
            str(result.config.tensor_parallel_size),
            str(result.config.max_num_seqs),
            f"{result.config.gpu_memory_utilization:.0%}",
            f"{result.metrics.throughput_tps:.2f}" if result.metrics.throughput_tps else "N/A",
            f"{result.metrics.latency_p95_ms:.2f}" if result.metrics.latency_p95_ms else "N/A",
            (
                f"{result.metrics.gpu_cache_usage_avg:.1f}"
                if result.metrics.gpu_cache_usage_avg
                else "N/A"
            ),
        )

    console.print(comp_table)
    console.print()

    # Show Pareto frontier if requested
    if show_pareto:
        console.print("[bold blue]Pareto Frontier (Throughput vs Latency)[/bold blue]\n")
        pareto_results = analyzer.pareto_frontier()

        if not pareto_results:
            console.print("[yellow]No Pareto-optimal results found[/yellow]")
        else:
            pareto_table = Table(show_header=True)
            pareto_table.add_column("#", style="cyan", justify="right")
            pareto_table.add_column("Throughput (tok/s)", justify="right")
            pareto_table.add_column("Latency P95 (ms)", justify="right")
            pareto_table.add_column("Config Hash", style="dim")

            for idx, result in enumerate(pareto_results, 1):
                pareto_table.add_row(
                    str(idx),
                    f"{result.metrics.throughput_tps:.2f}",
                    f"{result.metrics.latency_p95_ms:.2f}",
                    str(result.run_id)[:16],
                )

            console.print(pareto_table)
            console.print(f"\n[green]Found {len(pareto_results)} Pareto-optimal configurations[/green]")
        console.print()

    # Show parameter aggregation if requested
    if group_by:
        console.print(f"[bold blue]Analysis by Parameter: {group_by}[/bold blue]\n")

        try:
            aggregated = analyzer.aggregate_by_parameter(group_by)
        except AttributeError:
            console.print(f"[bold red]Error:[/bold red] Parameter '{group_by}' not found")
            console.print(
                "[dim]Available parameters: tensor_parallel_size, max_num_seqs, "
                "gpu_memory_utilization, enforce_eager, enable_chunked_prefill[/dim]"
            )
            raise typer.Exit(1)

        if not aggregated:
            console.print(f"[yellow]No results to aggregate by {group_by}[/yellow]")
            return

        agg_table = Table(show_header=True)
        agg_table.add_column(group_by, style="cyan")
        agg_table.add_column("Count", justify="right")
        agg_table.add_column("Avg Throughput\n(tok/s)", justify="right")
        agg_table.add_column("Avg Latency P95\n(ms)", justify="right")
        agg_table.add_column("Avg Cache Usage\n(%)", justify="right")

        for param_value, metrics in sorted(aggregated.items()):
            agg_table.add_row(
                param_value,
                str(metrics["count"]),
                f"{metrics['avg_throughput']:.2f}" if metrics["avg_throughput"] else "N/A",
                f"{metrics['avg_latency_p95']:.2f}" if metrics["avg_latency_p95"] else "N/A",
                (
                    f"{metrics['avg_gpu_cache_usage']:.1f}"
                    if metrics["avg_gpu_cache_usage"]
                    else "N/A"
                ),
            )

        console.print(agg_table)
        console.print()


@app.command()
def dashboard(
    output: Path = typer.Option("dashboard.json", help="Output JSON file path"),
    model_name: str = typer.Option("vLLM Benchmark", help="Dashboard title prefix"),
    datasource: str = typer.Option("Prometheus", help="Grafana datasource name"),
) -> None:
    """Generate a Grafana dashboard JSON file."""
    from dashboards.generator import generate_vllm_benchmark_dashboard

    console.print("\n[bold blue]Generating Grafana Dashboard[/bold blue]")
    console.print(f"Title: {model_name} Benchmark Dashboard")
    console.print(f"Datasource: {datasource}")
    console.print()

    try:
        dashboard_json = generate_vllm_benchmark_dashboard(
            model_name=model_name,
            datasource=datasource,
        )
    except Exception as e:
        console.print(f"[bold red]Failed to generate dashboard:[/bold red] {e}")
        raise typer.Exit(1)

    # Save to file
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            import json

            json.dump(dashboard_json, f, indent=2)
    except Exception as e:
        console.print(f"[bold red]Failed to save dashboard:[/bold red] {e}")
        raise typer.Exit(1)

    console.print(f"[bold green]✓[/bold green] Dashboard saved to: {output}")
    console.print("\n[dim]Import this JSON file into Grafana:[/dim]")
    console.print("[dim]1. Open Grafana UI[/dim]")
    console.print("[dim]2. Navigate to Dashboards → Import[/dim]")
    console.print("[dim]3. Upload the JSON file[/dim]")
    console.print("[dim]4. Select your Prometheus datasource[/dim]")


@app.command()
def recommend(
    results_dir: Path = typer.Option(..., help="Directory containing benchmark results"),
    workload: str | None = typer.Option(None, help="Filter by workload type"),
    goal: str = typer.Option(
        "maximize throughput",
        help="Natural language goal for Claude (e.g. 'maximize throughput while keeping p95 latency under 250ms')",
    ),
    objective: str = typer.Option(
        "max_throughput",
        help="Deterministic objective for ranking (max_throughput | min_latency | balanced)",
    ),
    top_n: int = typer.Option(20, help="Number of top results to include in context"),
    constraint: list[str] | None = typer.Option(None, help="Constraints (e.g. 'latency_p95_ms<=250')"),
    budget: int = typer.Option(10, help="Number of experiments for next sweep"),
    focus_param: str | None = typer.Option(None, help="Parameter to focus exploration on"),
    include_failures: bool = typer.Option(False, help="Include failed configs in context"),
    report_out: Path | None = typer.Option(None, help="Path to save markdown report"),
    next_sweep_out: Path | None = typer.Option(None, help="Path to save generated sweep YAML"),
    claude_model: str = typer.Option("opus-4-6", help="Claude model to use"),
    claude_timeout: int = typer.Option(120, help="Timeout in seconds for Claude invocation"),
    dry_run_prompt: bool = typer.Option(False, help="Print the prompt without invoking Claude"),
    json_logs: bool = typer.Option(False, help="JSON logging format"),
) -> None:
    """Get AI-powered recommendations for next benchmark configurations."""
    from src.recommend import (
        build_markdown_report,
        build_next_sweep_yaml,
        run_recommendation,
    )

    configure_logging(json_output=json_logs)

    constraints = list(constraint) if constraint else []
    if goal and goal != "maximize throughput":
        constraints.insert(0, f"goal: {goal}")
    if focus_param:
        constraints.append(f"focus_param: {focus_param}")

    console.print("\n[bold blue]Benchmark Recommendation Pipeline[/bold blue]")
    info_table = Table(show_header=False)
    info_table.add_row("Results Dir", str(results_dir))
    if workload:
        info_table.add_row("Workload", workload)
    info_table.add_row("Objective", objective)
    info_table.add_row("Top N", str(top_n))
    info_table.add_row("Budget", str(budget))
    if constraints:
        info_table.add_row("Constraints", ", ".join(constraints))
    info_table.add_row("Claude Model", claude_model)
    console.print(info_table)
    console.print()

    console.print("[cyan]Loading results and building analysis context...[/cyan]")

    report, ctx, prompt = run_recommendation(
        results_dir,
        workload=workload,
        objective=objective,
        constraints=constraints,
        budget=budget,
        top_n=top_n,
        include_failures=include_failures,
        model=claude_model,
        timeout=claude_timeout,
        dry_run_prompt=dry_run_prompt,
    )

    console.print(f"[green]Analyzed {ctx.total_runs} benchmark results[/green]")

    if dry_run_prompt:
        console.print("\n[bold blue]Assembled Prompt (dry run)[/bold blue]\n")
        console.print(prompt)
        return

    if report is None:
        console.print("[bold red]No report generated[/bold red]")
        raise typer.Exit(1)

    # Console summary
    console.print(f"\n[bold blue]Recommendation Summary[/bold blue]")
    console.print(f"\n[bold]{report.executive_summary}[/bold]\n")
    console.print(f"Confidence: {report.confidence}")
    console.print(f"Best configs: {len(report.best_configs)}")
    console.print(f"Anomalies: {len(report.anomalies)}")
    console.print(f"Next experiments: {len(report.recommended_next_experiments)}")
    console.print(f"Open questions: {len(report.open_questions)}")

    if report.best_configs:
        console.print(f"\n[bold blue]Top Recommended Configurations[/bold blue]\n")
        cfg_table = Table(show_header=True)
        cfg_table.add_column("#", style="cyan", justify="right")
        cfg_table.add_column("TP Size", justify="right")
        cfg_table.add_column("Max Seqs", justify="right")
        cfg_table.add_column("GPU Mem", justify="right")
        cfg_table.add_column("Confidence")
        cfg_table.add_column("Why")

        for i, cfg in enumerate(report.best_configs, 1):
            cfg_table.add_row(
                str(i),
                str(cfg.config.get("tensor_parallel_size", "?")),
                str(cfg.config.get("max_num_seqs", "?")),
                str(cfg.config.get("gpu_memory_utilization", "?")),
                cfg.confidence,
                cfg.why[:60] + "..." if len(cfg.why) > 60 else cfg.why,
            )
        console.print(cfg_table)

    # Save markdown report
    if report_out:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        md = build_markdown_report(report, ctx)
        report_out.write_text(md)
        console.print(f"\n[bold green]✓[/bold green] Report saved to: {report_out}")

    # Save next sweep YAML
    if next_sweep_out and report.next_sweep:
        import yaml

        next_sweep_out.parent.mkdir(parents=True, exist_ok=True)
        sweep_yaml = build_next_sweep_yaml(report, ctx)
        if sweep_yaml:
            next_sweep_out.write_text(yaml.dump(sweep_yaml, default_flow_style=False))
            console.print(f"[bold green]✓[/bold green] Next sweep saved to: {next_sweep_out}")
    elif next_sweep_out and report.next_sweep is None:
        console.print("[yellow]Claude did not recommend a next sweep[/yellow]")


if __name__ == "__main__":
    app()
