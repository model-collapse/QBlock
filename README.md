# QBlock

**Memory-Resident Learned Sparse Retrieval via Quantized Weight Blocks and Greedy Block Selection**

QBlock is a high-performance library for approximate sparse vector retrieval (sparse ANN) designed for memory-constrained deployments. It implements a novel posting-list format and query algorithm that achieves state-of-the-art latency-effectiveness trade-offs under tight RAM budgets.

## Overview

QBlock addresses the key bottleneck in learned sparse retrieval (LSR): **memory footprint**. Traditional inverted indices store each posting as a `[docid, weight]` pair (8 bytes), which becomes prohibitive at scale. QBlock reduces this to **2 bytes per posting** while maintaining competitive retrieval effectiveness.

### Key Components

1. **QBlock Format**: A posting-list layout that groups postings by quantized term weight into blocks, eliminating per-posting weight storage and exposing block-level traversal units.

2. **GRABS Algorithm**: **GR**eedy **A**daptive **B**lock **S**election - reformulates inverted-index pruning as a gain-based block selection problem, unifying query-term pruning and posting-list pruning into a single framework.

3. **Window/Sub-window DocID Compression**: Compresses 32-bit document IDs to 16-bit local IDs using windowed re-indexing, aligned with cache-efficient scatter-add accumulation.

4. **Alpha-Mass Block Selection**: A data-driven quantization strategy that biases precision toward high-impact values, with configurable alpha parameter controlling the recall-latency trade-off.

## How It Works

### Traditional Inverted Index
```
Term "A": [(doc_11, 0.23), (doc_17, 0.33), (doc_20, 0.21), ...]
Storage: 8 bytes per posting (4-byte docid + 4-byte weight)
```

### QBlock Format
```
Term "A":
  Block Q=1 (weight ~0.21): [doc_11, doc_20, ...]
  Block Q=2 (weight ~0.34): [doc_17, doc_23, ...]
  Block Q=3 (weight ~0.46): [doc_154, ...]
Storage: 2 bytes per posting (16-bit local docid) + shared LUT
```

### Query Processing

1. **Block Ranking**: For each query term, compute block gains: `gain(block) = query_weight × block_weight × block_size`

2. **GRABS Selection**: Greedily select top blocks by gain mass until alpha-mass threshold is reached

3. **Scatter-Add**: Traverse selected blocks window-by-window, accumulating scores in cache-resident buffers

4. **Reranking**: Compute exact scores for top-k' candidates using the forward index

## Installation

### Prerequisites

- C++20 compiler (GCC 10+ or Clang 12+)
- CMake 3.18+
- Python 3.8+ (for Python bindings)
- pybind11 (optional, for Python bindings)

### Build from Source

```bash
cd QBlock
mkdir build && cd build

# Basic build
cmake ..
make -j$(nproc)

# With options
cmake .. \
  -DUSE_FLOAT=OFF \           # Use uint8 quantized weights (default)
  -DENABLE_DEBUG=OFF \        # Debug mode
  -DENABLE_WEIGHTED_SCORING=OFF \  # Weighted scoring mode
  -DUSE_LUT=OFF               # Per-term lookup tables

make -j$(nproc)
```

### Install Python Bindings

```bash
pip install pybind11
cd build && cmake .. && make -j$(nproc)

# Add to Python path
export PYTHONPATH=$PYTHONPATH:/path/to/QBlock/build

# Or install CLI
cd /path/to/QBlock
pip install -e .
```

## Usage

### Python API

```python
import qblock

# Create index parameters
params = qblock.Parameter(
    l=1000,              # Static pruning parameter
    a=0.5,               # Alpha (unused in current impl)
    b=100,               # Dynamic pruning parameter
    k=5,                 # K-means iterations
    threads=4,           # Number of threads
    window_size=65536,   # Processing window size
    doc_cut_alpha=1.0,   # Document pruning alpha
    doc_cut_alpha_2=1.0, # Forward index truncation alpha
    window_group_size=1  # Window grouping factor
)

# Build index
index = qblock.BitQIndex(params)
index.load("documents.csr", batch_size=100000)

# Search
query_args = qblock.QueryArguments(
    k=10,                # Return top-k results
    kprime=1000,         # Candidates for reranking
    cut=0,               # Query term cut (0 = no cut)
    heap_factor=1.5,     # Heap size factor
    ip_budget=0,         # IP budget (0 = disabled)
    doc_limit=0,         # Document limit (0 = disabled)
    alpha_mass=True,     # Use alpha-mass selection
    alpha=0.5,           # Alpha parameter (0-1)
    alpha2=0.0,          # Secondary alpha
    threads=4,           # Search threads
    dump_metric=False,   # Dump per-query metrics
    time_budget_us=0     # Time budget in microseconds
)

# Run search (CSR format input)
results = index.search(
    shape=(num_queries, vocab_size),
    indptr=query_indptr,    # uint32 array
    indices=query_indices,  # uint32 array
    data=query_data,        # float32 array
    arguments=query_args
)
```

### Command Line Interface

QBlock includes a CLI for benchmarking and evaluation:

```bash
# Run BitQ queries
python cli.py run-bitq \
  --data-file documents.csr \
  --query-file queries.csr \
  --truth-file ground_truth.txt \
  --alpha 0.3 \
  --k-prime 1000 \
  --top-k 10

# Search for optimal alpha to achieve target recall
python cli.py recall-search \
  --data-file documents.csr \
  --query-file queries.csr \
  --truth-file ground_truth.txt \
  --recall-targets "0.8,0.9,0.95" \
  --search-mode alpha

# Benchmark window sizes for cache optimization
python cli.py bench-window-size \
  --data-file documents.csr \
  --query-file queries.csr \
  --window-sizes "30000,60000,100000,200000,400000"

# Evaluate results
python cli.py evaluate \
  --result-file results.txt \
  --truth-file ground_truth.txt \
  --k 10
```

### Dataset Presets

The CLI supports built-in dataset configurations:

```bash
python cli.py run-bitq --dataset msmarco_v1_splade --alpha 0.3
```

Available datasets:
- `msmarco_v1_splade` - MS MARCO V1 with SPLADE embeddings
- `msmarco_v2_splade` - MS MARCO V2 with SPLADE embeddings
- `msmarco_v1_v3_gte` - MS MARCO V1 with GTE embeddings
- `NQ_splade` - Natural Questions with SPLADE embeddings

## Data Format

### CSR File Format

QBlock uses a binary CSR (Compressed Sparse Row) format:

```
Header (24 bytes):
  - n_row: int64 (number of documents/queries)
  - n_col: int64 (vocabulary size)
  - n_value: int64 (total non-zero entries)

Data:
  - indptr: int64[n_row + 1] (row pointers)
  - indices: int32[n_value] (column indices / term IDs)
  - data: float32[n_value] (weights)
```

### Ground Truth Format

Plain text file with comma-separated document IDs per query:
```
doc_id1,doc_id2,doc_id3,...,doc_id10
doc_id1,doc_id2,doc_id3,...,doc_id10
...
```

## Parameters

### Index Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `window_size` | Processing window size (affects cache efficiency) | 65536 |
| `window_group_size` | Number of sub-windows per processing window | 1 |
| `doc_cut_alpha` | Alpha-mass pruning for document vectors | 1.0 |
| `threads` | Number of indexing threads | 8 |

### Query Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `k` | Number of results to return | 10 |
| `kprime` | Number of candidates for reranking | 1000 |
| `alpha` | Block selection threshold (0-1, higher = more blocks) | 0.5 |
| `alpha_mass` | Enable alpha-mass block selection | true |
| `time_budget_us` | Time budget in microseconds (0 = disabled) | 0 |
| `threads` | Number of search threads | 1 |

### Alpha Parameter Guide

The `alpha` parameter controls the recall-latency trade-off:

| Alpha | Recall@10 | Latency | Use Case |
|-------|-----------|---------|----------|
| 0.2 | ~0.75 | ~0.5ms | High throughput |
| 0.3 | ~0.85 | ~1.0ms | Balanced |
| 0.5 | ~0.92 | ~2.0ms | High recall |
| 0.7 | ~0.96 | ~4.0ms | Very high recall |
| 0.9 | ~0.98 | ~8.0ms | Near-exact |

*Values are approximate and dataset-dependent.*

## Performance

### Memory Footprint

| Method | Bytes/Posting | 10M docs, 100 nnz/doc |
|--------|---------------|----------------------|
| Traditional (docid + float) | 8 | 8 GB |
| QBlock (uint32 docid) | 4 | 4 GB |
| QBlock + ID16 | 2 | 2 GB |

### Latency-Recall Trade-off

On MS MARCO V1 (8.8M documents):

| Recall@10 | Latency (ms) | Method |
|-----------|--------------|--------|
| 0.90 | 1.5 | QBlock + GRABS |
| 0.95 | 3.2 | QBlock + GRABS |
| 0.98 | 8.5 | QBlock + GRABS |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Query Processing                        │
├─────────────────────────────────────────────────────────────┤
│  1. Block Ranking    │  Compute gain = q_weight × b_weight  │
│  2. GRABS Selection  │  Select blocks until alpha-mass met  │
│  3. Scatter-Add      │  Window-by-window score accumulation │
│  4. Top-K Selection  │  Maintain heap across windows        │
│  5. Reranking        │  Exact scoring with forward index    │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                     Index Structure                          │
├─────────────────────────────────────────────────────────────┤
│  Inverted Index (QBlock Format)                             │
│  ├── Term 0: [Block_Q0, Block_Q1, ..., Block_Qn]           │
│  ├── Term 1: [Block_Q0, Block_Q1, ..., Block_Qn]           │
│  └── ...                                                    │
│                                                             │
│  Forward Index (CSR Matrix)                                 │
│  └── For exact reranking of top-k' candidates              │
│                                                             │
│  Quantization LUT                                           │
│  └── Maps bin index → representative weight                 │
└─────────────────────────────────────────────────────────────┘
```

## Build Options

| Option | Description | Default |
|--------|-------------|---------|
| `USE_FLOAT` | Use float32 weights instead of uint8 | OFF |
| `ENABLE_DEBUG` | Enable debug mode with verbose output | OFF |
| `ENABLE_WEIGHTED_SCORING` | Enable WSCORE weighted scoring | OFF |
| `USE_LUT` | Enable per-term lookup tables | OFF |
| `ENABLE_GPROF` | Enable gprof profiling | OFF |
| `ENABLE_EXE` | Build standalone executable | OFF |

## SIMD Support

QBlock automatically detects and uses available SIMD instructions:

- **AVX-512**: Full 512-bit vectorization (Intel Skylake-X+)
- **AVX2**: 256-bit vectorization (Intel Haswell+, AMD Zen+)
- **NEON**: ARM SIMD (Apple Silicon, ARM servers)

## Algorithm Details

### Alpha-Mass Block Selection

The alpha parameter controls what fraction of the total "gain mass" to select:

```
Total Gain Mass = Σ (query_weight[t] × block_weight[b] × block_size[b])
                  for all blocks b in term t

Selected blocks = Top blocks by gain until:
  Σ gain(selected) ≥ alpha × Total Gain Mass
```

### Windowed Processing

To maintain cache efficiency, QBlock processes documents in windows:

1. Partition corpus into windows of size W (typically 64K-256K)
2. For each window:
   - Traverse selected blocks within this window
   - Accumulate scores in window-local buffer (fits in L2 cache)
   - Update global top-K heap
3. Rerank final candidates using forward index

## Citation

This implementation is based on unpublished research. The algorithm is described in:

> **QBlock and GRABS: Memory-Resident Learned Sparse Retrieval via Quantized Weight Blocks and Greedy Block Selection**

## License

Apache License 2.0

## Acknowledgments

QBlock builds upon research in learned sparse retrieval, including SPLADE, and efficient retrieval techniques like WAND, Block-Max WAND, and windowed index processing.
