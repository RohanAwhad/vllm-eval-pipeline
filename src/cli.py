"""CLI entrypoint using Typer."""
from __future__ import annotations

import asyncio

import typer
from rich.console import Console
from rich.table import Table

from src.benchmark import BenchmarkRunner
from src.config import BenchmarkConfig, ServerConfig
from src.logging import configure_logging
from src.results import ResultStore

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


if __name__ == "__main__":
    app()
