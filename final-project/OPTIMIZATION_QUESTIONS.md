Project Overview  
- Core code lives in `src/` and `include/`; tests/ contains standalone CUDA micro-benches and can be ignored for deployment.  
- `include/`: `config.h` (compiled-in model hyperparams), `tensor.h` (owning CPU tensor wrapper), `layer.h` (ops), `model.h` (DecoderLayer/Attention/ShortConv/SparseMoeBlock), `model_loader.h` (weight I/O).  
- `src/`:  
  - `tensor.cu`: CPU tensor container/reshape helpers (no GPU); operations are defined in `layer.cu`.  
  - `layer.cu`: CPU implementations of matmul/softmax/RMSNorm/RoPE/causal conv/MoE routing; uses OpenMP only.  
  - `model.cu`: High-level graph (Attention + ShortConv + MLP or SparseMoE), weight loading, per-layer forward logic.  
  - `model_loader.cpp`: weight file mapping.  
  - `main.cpp`: MPI-aware entry; rank0 reads inputs/weights, runs decoder on GPU0, dumps outputs/validation. GPUs are pre-set for 4 devices but only rank0 does compute today.  
- Cluster assumptions: up to 4 nodes × 4 GPUs each. MPI is initialized in `src/main.cpp`, but computation is centralized on rank0; other ranks idle except barriers. No NCCL/distributed matmul/attention today.  
- `2025SHPC-Fall-Project.pdf`: project spec/design notes; refer there for target architecture choices.  

Hot Paths / Bottlenecks  
- Attention: All math (QKV projection, RMSNorm, RoPE, GQA repeat, softmax, AV, out-proj) runs on CPU via `tensor_ops` with repeated reshapes/copies. No CUDA/GEMM backend in the real path.  
- ShortConv: in-proj, elementwise gate, causal conv1d, out-proj all on CPU; uses explicit transposes and separate buffers.  
- Sparse MoE: Routing (sigmoid + top-k) and expert MLPs on CPU; per-token loops and dynamic allocations.  
- Tensor ops: matmul/softmax/RMSNorm are naïve OpenMP loops; no BLAS, no vectorization hints, no fused kernels.  
- Data movement: Frequent view/reshape copies inside `model.cu` (e.g., attention flatten/transpose, conv split/transpose).  

Questions to ask a high-performance LLM (pick/apply as relevant)  
1) Attention/Matmul:  
   - “How should we replace the CPU `tensor_ops::matmul*` paths with GPU kernels or cuBLAS (batched GEMM) while retaining the current tensor shapes? Outline the minimal refactor to move Attention forward pass fully to GPU.”  
   - “What is an efficient fused kernel plan for Q/K/V projection + RMSNorm + RoPE to cut memory traffic, given hidden_size=2048, head_dim=64, seq_len≤128k?”  
2) Softmax/GQA:  
   - “Suggest a block/tile strategy for causal softmax over seq_len up to 16–128 tokens (current tests) that can scale to longer lengths; how to fuse mask+scale+softmax+AV to reduce reads/writes?”  
3) ShortConv:  
   - “Given a causal conv1d with kernel=3 over channels=2048, what CUDA kernel layout minimizes latency? Can we fuse in-proj split + gate + conv + C*conv_out?”  
4) MoE:  
   - “For NUM_EXPERTS=32, top-k=4, expert_hidden=1792, propose a GPU routing strategy (sigmoid+top-k) without CPU sorting; how to batch expert GEMMs (w1/w3/w2) with grouped GEMM or custom kernels?”  
5) Memory/Layouts:  
   - “Recommend tensor layouts to avoid repeated transpose/reshape copies in Attention/Conv (B,S,H vs B,H,S,D). How to standardize layouts to maximize coalescing and reuse in fused kernels?”  
6) Parallelism/Scheduling:  
   - “What stream and workspace planning (e.g., overlapping data transfers, reusing scratch buffers) would you apply to reduce per-token latency in an autoregressive loop?”  
7) Numerical/Kernel Tweaks:  
   - “Given RMSNorm eps=1e-5 and no dropout, what math mode (TF32/FP16/FP8) and accumulation policy are safe for quality while maximizing throughput on recent NVIDIA GPUs?”  
8) Integration:  
   - “Describe the minimal changes to `model.cu`/`layer.cu` to route everything through CUDA without rewriting the high-level graph, and how to gate fallback to CPU for portability.”  
9) Multi-node/MPI:  
   - “Propose a data/sequence parallel or expert-parallel strategy across up to 4 nodes × 4 GPUs (16 GPUs). How should we shard weights/activations and use NCCL + MPI for router/all-to-all (MoE) and KV sharding (attention)?”  
   - “How to modify `src/main.cpp` so non-root ranks participate in compute (weight loading/broadcast, pipelined inference) instead of idling? Outline initialization and communicator setup.”  

Use these prompts after reading `2025SHPC-Fall-Project.pdf` for any model-specific constraints.***
