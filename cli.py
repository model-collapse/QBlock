#!/usr/bin/env python3
# Copyright 2024 QBlock Authors
# SPDX-License-Identifier: Apache-2.0
"""
QBlock command-line interface for sparse vector retrieval benchmarking.

Commands:
    run-bitq        Run BitQ queries with configurable parameters
    recall-search   Binary search to find optimal parameters for target recall
    bench-window-size  Benchmark different window sizes to analyze cache effects
"""

import os
import sys
import time

import click
import numpy as np
from scipy.sparse import csr_matrix

# Add build directory to path for local development
BUILD_DIR = os.path.join(os.path.dirname(__file__), "build")
if os.path.exists(BUILD_DIR):
    sys.path.insert(0, BUILD_DIR)

import qblock

# Dataset configurations
DATASETS_DIR = os.path.join(os.path.dirname(__file__), "Datasets")

DATASET_CONFIG = {
    "msmarco_v1_splade": {
        "data-file": "docs.csr",
        "query-file": "queries.csr",
        "truth-file": "cocondense_ground_truth_int.txt",
    },
    "msmarco_v1_v3_gte": {
        "data-file": "msmarco_docs_v3_gte.csr",
        "query-file": "msmarco_queries_v3_gte.csr",
        "truth-file": "v3_gte_ground_truth_int.txt",
    },
    "msmarco_v2_splade": {
        "data-file": "merged_passages.csr",
        "query-file": "queries.csr",
        "truth-file": "v2_ground_truth_int.txt",
    },
    "NQ_splade": {
        "data-file": "nq_docs.csr",
        "query-file": "nq_queries.csr",
        "truth-file": "nq_ground_truth_int.txt",
    },
}


def resolve_dataset_paths(ctx, param, value):
    """Callback to resolve dataset paths when --dataset is provided."""
    if value is None:
        return value
    if value not in DATASET_CONFIG:
        available = list(DATASET_CONFIG.keys())
        raise click.BadParameter(f"Unknown dataset: {value}. Available: {available}")
    return value


def apply_dataset_defaults(kwargs):
    """Apply dataset defaults to kwargs if --dataset is provided."""
    dataset = kwargs.get("dataset")
    if dataset and dataset in DATASET_CONFIG:
        config = DATASET_CONFIG[dataset]
        base_path = os.path.join(DATASETS_DIR, dataset)
        if not kwargs.get("data_file"):
            kwargs["data_file"] = os.path.join(base_path, config["data-file"])
        if not kwargs.get("query_file"):
            kwargs["query_file"] = os.path.join(base_path, config["query-file"])
        if not kwargs.get("truth_file"):
            kwargs["truth_file"] = os.path.join(base_path, config["truth-file"])


def read_sparse_matrix(fname):
    """Read a CSR matrix in spmat format."""
    with open(fname, "rb") as f:
        sizes = np.fromfile(f, dtype="int64", count=3)
        nrow, ncol, nnz = sizes
        indptr = np.fromfile(f, dtype="int64", count=nrow + 1)
        assert nnz == indptr[-1], f"nnz mismatch: {nnz} != {indptr[-1]}"
        indices = np.fromfile(f, dtype="int32", count=nnz)
        assert np.all(indices >= 0) and np.all(indices < ncol)
        data = np.fromfile(f, dtype="float32", count=nnz)
        return csr_matrix((data, indices, indptr), shape=(len(indptr) - 1, ncol))


def build_index(data_file, parameters, lut_file=None, quant_map_file=None):
    """Build BitQ index from data file."""
    click.echo(f"Building BitQ index from {data_file}...", err=True)
    click.echo(parameters.to_string(), err=True)

    index = qblock.BitQIndex(parameters)

    if lut_file:
        click.echo(f"Loading LUT from {lut_file}...", err=True)
        qblock.load_lut(lut_file)

    if quant_map_file:
        click.echo(f"Loading quant_map from {quant_map_file}...", err=True)
        qblock.load_quant_map(quant_map_file)

    index.load(data_file, 100000)
    return index


def run_query(index, queries, search_args):
    """Run search query and return results."""
    return index.search(
        queries.shape,
        queries.indptr.astype(np.uint32),
        queries.indices.astype(np.uint32),
        queries.data.astype(np.float32),
        search_args,
    )


def compute_recall(results, ground_truth, k):
    """Compute recall@k given results and ground truth."""
    recalls = np.zeros(len(ground_truth))
    for i in range(len(ground_truth)):
        retrieved = set(results[i][:k])
        relevant = set(ground_truth[i][:k])
        recalls[i] = len(retrieved & relevant) / float(k)
    return recalls


@click.group()
@click.version_option(version=qblock.__version__, prog_name="qblock")
def cli():
    """QBlock: Efficient sparse vector retrieval with block-based quantization."""
    pass


@cli.command("run-bitq")
@click.option(
    "--dataset",
    callback=resolve_dataset_paths,
    help="Dataset name (e.g., msmarco_v1_splade, NQ_splade)",
)
@click.option("--data-file", help="Path to document vectors (CSR format)")
@click.option("--query-file", help="Path to query vectors (CSR format)")
@click.option("--truth-file", help="Path to ground truth file")
@click.option("--top-k", default=10, help="Return top-k results per query")
@click.option("--k-prime", default=1000, help="K-prime for candidate selection")
@click.option(
    "--alpha",
    type=str,
    default="0.5",
    help="Alpha-mass parameter (comma-separated for multiple)",
)
@click.option("--doc-cut-alpha", type=float, default=1.0, help="Document cut alpha")
@click.option("--lut-file", help="Path to LUT file")
@click.option("--quant-map-file", help="Path to quantization map file")
@click.option("--time-budget", type=int, default=0, help="Time budget in μs (0=disabled)")
@click.option("--window-size", type=int, default=65536, help="Window size for index")
@click.option("--window-group-size", type=int, default=1, help="Window group size")
@click.option("--threads", type=int, default=1, help="Number of threads")
@click.option("--metric-collect", is_flag=True, help="Enable metric collection mode")
def run_bitq(
    dataset,
    data_file,
    query_file,
    truth_file,
    top_k,
    k_prime,
    alpha,
    doc_cut_alpha,
    lut_file,
    quant_map_file,
    time_budget,
    window_size,
    window_group_size,
    threads,
    metric_collect,
):
    """Run BitQ queries with configurable parameters."""
    kwargs = locals()
    apply_dataset_defaults(kwargs)
    data_file = kwargs["data_file"]
    query_file = kwargs["query_file"]
    truth_file = kwargs["truth_file"]

    if not data_file or not query_file:
        raise click.UsageError("--data-file and --query-file are required")

    # Build index
    parameters = qblock.Parameter(
        l=1000,
        a=0.5,
        b=100,
        k=5,
        threads=threads,
        window_size=window_size,
        doc_cut_alpha=doc_cut_alpha,
        doc_cut_alpha_2=1.0,
        window_group_size=window_group_size,
    )
    index = build_index(data_file, parameters, lut_file, quant_map_file)

    # Load queries and ground truth
    queries = read_sparse_matrix(query_file)
    click.echo(f"Query shape: {queries.shape}")

    ground_truth = None
    if truth_file and os.path.exists(truth_file):
        ground_truth = np.loadtxt(truth_file, delimiter=",", dtype=int)
        click.echo(f"Ground truth loaded: {ground_truth.shape}")

    # Parse alpha values
    alphas = [float(a.strip()) for a in alpha.split(",")]

    for alpha_val in alphas:
        click.echo(f"\nRunning with alpha={alpha_val:.4f}, k'={k_prime}...")

        search_args = qblock.QueryArguments(
            k=top_k,
            kprime=k_prime,
            cut=0,
            heap_factor=1.5,
            ip_budget=0,
            doc_limit=0,
            alpha_mass=True,
            alpha=alpha_val,
            alpha2=0.0,
            threads=threads,
            dump_metric=metric_collect,
            time_budget_us=time_budget,
        )

        start = time.time()
        results = run_query(index, queries, search_args)
        elapsed = time.time() - start

        latency_ms = elapsed / queries.shape[0] * 1000
        click.echo(f"Latency: {latency_ms:.3f} ms/query")

        if ground_truth is not None:
            recalls = compute_recall(results, ground_truth, top_k)
            click.echo(f"Recall@{top_k}: {np.mean(recalls):.6f}")

        if metric_collect:
            # Save metric files
            click.echo("Metric collection enabled - check block_cnt.csv and score_ops.csv")


@cli.command("recall-search")
@click.option(
    "--dataset",
    callback=resolve_dataset_paths,
    help="Dataset name (e.g., msmarco_v1_splade, NQ_splade)",
)
@click.option("--data-file", help="Path to document vectors (CSR format)")
@click.option("--query-file", help="Path to query vectors (CSR format)")
@click.option("--truth-file", help="Path to ground truth file")
@click.option("--top-k", default=10, help="Return top-k results per query")
@click.option("--k-prime", default=1000, help="K-prime for candidate selection")
@click.option("--lut-file", help="Path to LUT file")
@click.option("--quant-map-file", help="Path to quantization map file")
@click.option(
    "--recall-targets",
    required=True,
    help="Comma-separated recall targets (e.g., 0.8,0.85,0.9,0.95)",
)
@click.option(
    "--search-mode",
    type=click.Choice(["alpha", "time-budget"]),
    default="alpha",
    help="Parameter to optimize",
)
@click.option("--max-iterations", default=20, help="Maximum search iterations per target")
@click.option("--doc-cut-alpha", type=float, default=1.0, help="Document cut alpha")
@click.option("--window-size", type=int, default=65536, help="Window size for index")
@click.option("--window-group-size", type=int, default=1, help="Window group size")
@click.option("--threads", type=int, default=1, help="Number of threads")
def recall_search(
    dataset,
    data_file,
    query_file,
    truth_file,
    top_k,
    k_prime,
    lut_file,
    quant_map_file,
    recall_targets,
    search_mode,
    max_iterations,
    doc_cut_alpha,
    window_size,
    window_group_size,
    threads,
):
    """Binary search for optimal parameters to achieve target recall values."""
    kwargs = locals()
    apply_dataset_defaults(kwargs)
    data_file = kwargs["data_file"]
    query_file = kwargs["query_file"]
    truth_file = kwargs["truth_file"]

    if not data_file or not query_file or not truth_file:
        raise click.UsageError(
            "--data-file, --query-file, and --truth-file are required"
        )

    targets = [float(x.strip()) for x in recall_targets.split(",")]
    click.echo(f"Searching for {search_mode} parameters to achieve recalls: {targets}")

    # Build index
    parameters = qblock.Parameter(
        l=1000,
        a=0.5,
        b=100,
        k=5,
        threads=threads,
        window_size=window_size,
        doc_cut_alpha=doc_cut_alpha,
        doc_cut_alpha_2=1.0,
        window_group_size=window_group_size,
    )
    index = build_index(data_file, parameters, lut_file, quant_map_file)

    # Load queries and ground truth
    queries = read_sparse_matrix(query_file)
    ground_truth = np.loadtxt(truth_file, delimiter=",", dtype=int)

    results = []

    for target_recall in targets:
        click.echo(f"\nSearching for {search_mode} to achieve recall {target_recall:.3f}...")

        if search_mode == "alpha":
            param, actual_recall, latency = _binary_search_alpha(
                index, queries, ground_truth, target_recall, top_k, k_prime,
                max_iterations, threads
            )
        else:
            param, actual_recall, latency = _binary_search_time_budget(
                index, queries, ground_truth, target_recall, top_k, k_prime,
                max_iterations, threads
            )

        results.append((target_recall, param, actual_recall, latency))
        click.echo(
            f"Target: {target_recall:.3f}, {search_mode}: {param}, "
            f"Actual: {actual_recall:.6f}, Latency: {latency:.1f}μs"
        )

    # Print summary
    click.echo(f"\n{'=' * 80}")
    click.echo("RECALL SEARCH RESULTS")
    click.echo(f"{'=' * 80}")
    header = f"{'Target':<8} {search_mode.title():<12} {'Actual':<10} {'Error':<10} {'Latency(μs)':<12}"
    click.echo(header)
    click.echo("-" * 80)

    for target, param, actual, latency in results:
        error = abs(actual - target)
        status = "OK" if error < 0.01 else "MISS"
        if isinstance(param, float):
            param_str = f"{param:.6f}"
        else:
            param_str = str(param)
        click.echo(
            f"{target:<8.3f} {param_str:<12} {actual:<10.6f} {error:<10.6f} {latency:<12.1f} {status}"
        )


def _binary_search_alpha(index, queries, ground_truth, target_recall, top_k, k_prime,
                         max_iterations, threads):
    """Binary search for alpha parameter to achieve target recall."""
    low, high = 0.01, 1.0
    best_param, best_recall, best_latency = 0.5, 0.0, 0.0

    for _ in range(max_iterations):
        alpha = (low + high) / 2.0

        search_args = qblock.QueryArguments(
            k=top_k,
            kprime=k_prime,
            cut=0,
            heap_factor=1.5,
            ip_budget=0,
            doc_limit=0,
            alpha_mass=True,
            alpha=alpha,
            alpha2=0.0,
            threads=threads,
            dump_metric=False,
            time_budget_us=0,
        )

        start = time.time()
        results = run_query(index, queries, search_args)
        elapsed = time.time() - start

        recalls = compute_recall(results, ground_truth, top_k)
        actual_recall = np.mean(recalls)
        latency_us = elapsed / queries.shape[0] * 1e6

        best_param, best_recall, best_latency = alpha, actual_recall, latency_us

        error = abs(actual_recall - target_recall)
        if error < 1e-3:
            break

        if actual_recall < target_recall:
            low = alpha
            if alpha > 0.999:
                click.echo(
                    f"Warning: alpha={alpha:.4f} but recall={actual_recall:.4f} "
                    f"< target={target_recall:.4f}"
                )
                break
        else:
            high = alpha

    return best_param, best_recall, best_latency


def _binary_search_time_budget(index, queries, ground_truth, target_recall, top_k, k_prime,
                               max_iterations, threads):
    """Binary search for time budget parameter to achieve target recall."""
    low, high = 200, 5000  # μs range
    best_param, best_recall, best_latency = 1000, 0.0, 0.0

    for _ in range(max_iterations):
        budget = int((low + high) / 2)

        search_args = qblock.QueryArguments(
            k=top_k,
            kprime=k_prime,
            cut=0,
            heap_factor=1.5,
            ip_budget=0,
            doc_limit=0,
            alpha_mass=True,
            alpha=0.5,
            alpha2=0.0,
            threads=threads,
            dump_metric=False,
            time_budget_us=budget,
        )

        start = time.time()
        results = run_query(index, queries, search_args)
        elapsed = time.time() - start

        recalls = compute_recall(results, ground_truth, top_k)
        actual_recall = np.mean(recalls)
        latency_us = elapsed / queries.shape[0] * 1e6

        best_param, best_recall, best_latency = budget, actual_recall, latency_us

        error = abs(actual_recall - target_recall)
        if error < 1e-3:
            break

        if actual_recall < target_recall:
            low = budget
        else:
            high = budget

    return best_param, best_recall, best_latency


@cli.command("bench-window-size")
@click.option(
    "--dataset",
    callback=resolve_dataset_paths,
    help="Dataset name (e.g., msmarco_v1_splade, NQ_splade)",
)
@click.option("--data-file", help="Path to document vectors (CSR format)")
@click.option("--query-file", help="Path to query vectors (CSR format)")
@click.option("--truth-file", help="Path to ground truth file")
@click.option("--top-k", default=10, help="Return top-k results per query")
@click.option("--k-prime", default=1000, help="K-prime for candidate selection")
@click.option("--alpha", type=float, default=0.286, help="Alpha-mass parameter")
@click.option("--doc-cut-alpha", type=float, default=0.3, help="Document cut alpha")
@click.option("--lut-file", help="Path to LUT file")
@click.option("--quant-map-file", help="Path to quantization map file")
@click.option("--window-group-size", type=int, default=1, help="Window group size")
@click.option("--threads", type=int, default=1, help="Number of threads")
@click.option(
    "--window-sizes",
    default="30000,60000,100000,200000,400000,600000,1000000,2000000",
    help="Comma-separated window sizes to test",
)
def bench_window_size(
    dataset,
    data_file,
    query_file,
    truth_file,
    top_k,
    k_prime,
    alpha,
    doc_cut_alpha,
    lut_file,
    quant_map_file,
    window_group_size,
    threads,
    window_sizes,
):
    """Benchmark different window sizes to analyze cache effects."""
    kwargs = locals()
    apply_dataset_defaults(kwargs)
    data_file = kwargs["data_file"]
    query_file = kwargs["query_file"]
    truth_file = kwargs["truth_file"]

    if not data_file or not query_file:
        raise click.UsageError("--data-file and --query-file are required")

    sizes = [int(x.strip()) for x in window_sizes.split(",")]
    click.echo(f"Testing window sizes: {sizes}")

    # Load queries
    queries = read_sparse_matrix(query_file)

    ground_truth = None
    if truth_file and os.path.exists(truth_file):
        ground_truth = np.loadtxt(truth_file, delimiter=",", dtype=int)

    results = []

    for ws in sizes:
        click.echo(f"\n{'=' * 60}")
        click.echo(f"Testing window_size = {ws} (score_buf = {ws * 4 / 1024:.1f} KB)")
        click.echo(f"{'=' * 60}")

        parameters = qblock.Parameter(
            l=1000,
            a=0.5,
            b=100,
            k=5,
            threads=threads,
            window_size=ws,
            doc_cut_alpha=doc_cut_alpha,
            doc_cut_alpha_2=1.0,
            window_group_size=window_group_size,
        )
        index = build_index(data_file, parameters, lut_file, quant_map_file)

        search_args = qblock.QueryArguments(
            k=top_k,
            kprime=k_prime,
            cut=0,
            heap_factor=1.5,
            ip_budget=0,
            doc_limit=0,
            alpha_mass=True,
            alpha=alpha,
            alpha2=0.0,
            threads=threads,
            dump_metric=False,
            time_budget_us=0,
        )

        # Warmup
        run_query(index, queries, search_args)

        # Timed run
        start = time.time()
        query_results = run_query(index, queries, search_args)
        elapsed = time.time() - start

        latency_ms = elapsed / queries.shape[0] * 1000

        recall = 0.0
        if ground_truth is not None:
            recalls = compute_recall(query_results, ground_truth, top_k)
            recall = np.mean(recalls)

        results.append((ws, ws * 4 / 1024, latency_ms, recall))
        click.echo(f"Latency: {latency_ms:.3f} ms/query, Recall: {recall:.4f}")

        del index

    # Print summary
    click.echo(f"\n{'=' * 60}")
    click.echo("Summary:")
    click.echo(f"{'Window Size':>12} {'Buffer(KB)':>12} {'Latency(ms)':>12} {'Recall':>10}")
    for ws, buf_kb, lat, rec in results:
        click.echo(f"{ws:>12} {buf_kb:>12.1f} {lat:>12.3f} {rec:>10.4f}")

    # Find optimal
    min_lat = min(r[2] for r in results)
    optimal = [r for r in results if r[2] == min_lat][0]
    click.echo(f"\nOptimal window_size: {optimal[0]} with latency {optimal[2]:.3f} ms")


@cli.command("evaluate")
@click.option("--result-file", required=True, help="Path to result file")
@click.option("--truth-file", required=True, help="Path to ground truth file")
@click.option("--k", type=int, default=10, help="Evaluate recall@k")
def evaluate(result_file, truth_file, k):
    """Evaluate retrieval results against ground truth."""
    results = np.loadtxt(result_file, delimiter=",").astype(int)
    ground_truth = np.loadtxt(truth_file, delimiter=",").astype(int)

    if len(results) != len(ground_truth):
        raise click.UsageError(
            f"Result count ({len(results)}) != ground truth count ({len(ground_truth)})"
        )

    recalls = compute_recall(results.tolist(), ground_truth.tolist(), k)
    mean_recall = np.mean(recalls)

    click.echo(f"Recall@{k}: {mean_recall:.6f}")
    click.echo(f"Queries evaluated: {len(results)}")
    click.echo(f"Min recall: {np.min(recalls):.6f}")
    click.echo(f"Max recall: {np.max(recalls):.6f}")
    click.echo(f"Std recall: {np.std(recalls):.6f}")


if __name__ == "__main__":
    cli()
