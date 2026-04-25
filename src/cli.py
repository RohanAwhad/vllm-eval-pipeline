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
    concurrency: int | None = typer.Option(
        None, help="Override workload concurrency (throughput: 64, latency: 1, long-context: 2)"
    ),
    request_rate: int | None = typer.Option(
        None, help="Override request rate for mixed workload (default: 10 req/s)"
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
    console.print(table)
    console.print()

    # Run benchmark
    console.print("[bold green]Starting benchmark...[/bold green]")
    runner = BenchmarkRunner(concurrency=concurrency, request_rate=request_rate)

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
    if result.metrics.gpu_cache_usage_avg is not None:
        results_table.add_row(
            "GPU Cache Usage", f"{result.metrics.gpu_cache_usage_avg:.1f}%"
        )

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
            results = asyncio.run(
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

    # Display summary
    console.print("\n[bold blue]Sweep Summary[/bold blue]")
    summary_table = Table(show_header=False)
    summary_table.add_row("Total Configs", str(len(configs)))
    summary_table.add_row("Completed", str(len(results)))
    summary_table.add_row("Skipped", str(len(configs) - len(results) - failed_configs))
    summary_table.add_row("Failed", str(failed_configs))
    console.print(summary_table)

    console.print(f"\n[bold green]✓[/bold green] Sweep complete. Results saved to: {output_dir}")


if __name__ == "__main__":
    app()
