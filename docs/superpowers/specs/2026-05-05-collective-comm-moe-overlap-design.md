# Research Design: Collective Communication Optimization and MoE Communication-Computation Overlap for LLM Inference Serving

**Date**: 2026-05-05
**Author**: Research Team (KAIST CASYS Lab)
**Target Venue**: MICRO/HPCA/ISCA

---

## 1. Research Overview

### 1.1 Core Research Question

How do collective communication algorithms and MoE communication-computation overlap strategies affect end-to-end performance in LLM inference serving?

### 1.2 Research Objectives

1. Extend LLMServingSim's collective communication modeling capabilities
2. Implement multiple communication algorithms (Ring, Tree, Hierarchical)
3. Design MoE communication-computation overlap scheduling strategies
4. Conduct systematic performance evaluation across different hardware configurations and model scales

### 1.3 Expected Contributions

- A configurable collective communication algorithm framework for LLM serving simulation
- Communication-computation overlap scheduling strategies for MoE models
- Comparative analysis of different communication algorithms in LLM serving scenarios

---

## 2. Research Architecture

### 2.1 Phase 1: Simulator Accuracy Improvement (Foundation)

**Goal**: Improve LLMServingSim's simulation accuracy for real hardware, especially for collective communication and MoE scenarios.

**Tasks**:

1. **Collective Communication Latency Calibration**
   - Measure actual Ring AllReduce / AllToAll latency on real hardware (A6000, H100)
   - Compare with LLMServingSim simulation results
   - Adjust communication model parameters in `total_ring_data()` function

2. **MoE Expert Routing Latency Calibration**
   - Measure ALLTOALL latency for different expert counts (8/16/64)
   - Verify accuracy of routing strategies in `gate_function.py`
   - Calibrate expert computation latency in `trace_generator.py`

3. **Attention Latency Prediction Improvement**
   - Current implementation uses scikit-learn model for attention latency prediction
   - Collect more real data points to improve prediction accuracy
   - Focus on long sequence scenarios (>4K tokens)

**Validation Method**:
- Use `evaluation/compare.sh` to compare accuracy before/after improvements
- Compare with real system TTFT/TPOT/ITL metrics

### 2.2 Phase 2: Optimization Technique Reproduction (Validation)

**Goal**: Reproduce and analyze performance impact of mainstream LLM inference optimization techniques using LLMServingSim.

**Techniques to Reproduce**:

1. **Continuous Batching**
   - Compare continuous batching vs static batching throughput
   - Analyze batch size impact on TTFT/TPOT
   - Already supported in LLMServingSim (vLLM/Orca style)

2. **Prefix Caching Optimization**
   - Compare NPU-only vs NPU+CPU vs NPU+CXL three-tier caching performance
   - Analyze TTFT improvement under different cache hit rates
   - Already supported (RadixAttention)

3. **Prefill/Decode Disaggregation**
   - Compare disaggregated vs co-located deployment performance
   - Analyze KV Cache transfer overhead impact on TPOT
   - Already supported

4. **MoE Expert Parallelism**
   - Compare different expert counts (8/16/64) performance
   - Analyze expert routing policy (RR/RAND/FAST) impact
   - Already supported

**Validation Method**:
- Use `evaluation/figure_5.sh` and `evaluation/figure_8.sh` data
- Compare with reported data from vLLM, SGLang, Orca papers

### 2.3 Phase 3: Collective Communication Algorithm Optimization (Core Contribution)

**Goal**: Implement multiple collective communication algorithms in LLMServingSim and study their performance differences in LLM serving scenarios.

**Algorithms to Implement**:

1. **Ring AllReduce**
   - Already implemented (`total_ring_data()`)
   - Communication volume: `2 * (N-1) * S` (S = L/N)

2. **Tree AllReduce**
   - New implementation
   - Communication volume: `2 * log2(N) * S`
   - Suitable for small messages, high-latency networks

3. **Hierarchical AllReduce**
   - New implementation
   - Intra-node Ring + Inter-node Tree
   - Suitable for multi-node topologies

4. **Ring AllToAll**
   - Already implemented
   - Communication volume: `(N-1) * S`

5. **Direct AllToAll**
   - New implementation
   - Communication volume: `(N-1) * S` (same total data as Ring)
   - Latency: `S / bandwidth` (single hop) vs Ring's `(N-1) * S / bandwidth`
   - Requires full crossbar connectivity between all NPUs
   - Suitable for NVLink/NVSwitch topologies where all-to-all bandwidth is uniform

**Extension Points**:

1. **`power_model.py` - `total_ring_data()` function**
   - Extend to support multiple algorithms
   - Add algorithm selection parameter

2. **`trace_generator.py` - Communication modeling**
   - Generate different communication traces based on selected algorithm
   - Support per-layer algorithm selection

3. **`config_builder.py` - Configuration extension**
   - Add collective communication algorithm configuration
   - Support different algorithms for different layers

**Evaluation Metrics**:
- Communication latency ratio
- End-to-end TTFT/TPOT
- Scalability under different NPU counts

### 2.4 Phase 4: MoE Communication-Computation Overlap (Innovation)

**Goal**: Design and evaluate overlap strategies between ALLTOALL communication and expert computation in MoE models.

**Core Problem**:
In MoE inference, ALLTOALL communication (expert routing) and expert computation are sequential. Overlapping these two can significantly reduce latency.

**Overlap Strategies**:

1. **Fine-grained Overlap**
   - Chunk ALLTOALL communication into smaller pieces
   - Start expert computation immediately after each chunk completes
   - Requires modifying MoE trace generation logic in `trace_generator.py`

2. **Pipeline Overlap**
   - Overlap communication and computation of different tokens
   - Token 1's communication runs in parallel with Token 2's computation
   - Requires modifying scheduling strategy

3. **Predictive Overlap**
   - Profile per-expert computation time for different token counts offline
   - Build a lookup table: `(expert_id, token_count) → computation_time`
   - At runtime, predict expert computation time from the lookup table
   - Start ALLTOALL communication earlier if predicted computation time exceeds communication time
   - Requires adding profile data to performance model directory

**Implementation Points**:

1. **`trace_generator.py` - MoE trace generation**
   - Modify `_synthesize_trace()` function
   - Support communication-computation overlap trace generation

2. **`scheduler.py` - Scheduling strategy**
   - Add overlap-aware batch scheduling
   - Prioritize requests that can be overlapped

3. **`power_model.py` - Communication modeling**
   - Support chunked communication energy calculation
   - Record overlap ratio and efficiency

**Evaluation Metrics**:
- Overlap ratio
- End-to-end latency improvement
- Benefits across different MoE models (Mixtral-8x7B, Phi-mini-MoE)

---

## 3. Implementation Plan

### 3.1 Phase 1 Implementation

**Files to Modify**:
- `inference_serving/power_model.py` - Communication model calibration
- `inference_serving/trace_generator.py` - Expert latency calibration
- `inference_serving/attn_utils.py` - Attention prediction improvement

**Steps**:
1. Set up real hardware measurement environment (A6000, H100)
2. Measure actual collective communication latency
3. Compare with simulation results and identify gaps
4. Adjust model parameters to minimize error
5. Validate using `evaluation/compare.sh`

### 3.2 Phase 2 Implementation

**Files to Modify**:
- No code changes needed (existing features)
- Use existing evaluation scripts

**Steps**:
1. Run `evaluation/figure_5.sh` for throughput validation
2. Run `evaluation/figure_8.sh` for accuracy comparison
3. Analyze results and identify optimization opportunities
4. Document findings

### 3.3 Phase 3 Implementation

**Files to Modify**:
- `inference_serving/power_model.py` - Add new communication algorithms
- `inference_serving/trace_generator.py` - Support algorithm selection
- `inference_serving/config_builder.py` - Add algorithm configuration
- `cluster_config/*.json` - Add algorithm field

**Steps**:
1. Design algorithm abstraction interface
2. Implement Tree AllReduce algorithm
3. Implement Hierarchical AllReduce algorithm
4. Implement Direct AllToAll algorithm
5. Add configuration support
6. Update trace generation to use selected algorithm
7. Run evaluation and compare algorithms

### 3.4 Phase 4 Implementation

**Files to Modify**:
- `inference_serving/trace_generator.py` - Overlap trace generation
- `inference_serving/scheduler.py` - Overlap-aware scheduling
- `inference_serving/power_model.py` - Overlap energy modeling

**Steps**:
1. Design overlap strategy interface
2. Implement fine-grained overlap
3. Implement pipeline overlap
4. Implement predictive overlap
5. Add overlap metrics collection
6. Run evaluation with different MoE models

---

## 4. Evaluation Plan

### 4.1 Hardware Configurations

- **Single Node**: A6000 (48GB), H100 (80GB)
- **Multi-Node**: 2-node, 4-node configurations
- **NPU Count**: 1, 2, 4, 8

### 4.2 Model Configurations

- **Dense Models**: Llama-3.1-8B, Llama-3.1-70B
- **MoE Models**: Mixtral-8x7B, Phi-mini-MoE

### 4.3 Workload Configurations

- **Dataset**: ShareGPT traces with different request rates
- **Batch Sizes**: 1, 4, 8, 16, 32
- **Sequence Lengths**: 128, 512, 1024, 4096 tokens

### 4.4 Metrics

- **Performance**: TTFT, TPOT, ITL, Throughput (req/s)
- **Communication**: Communication latency ratio, Overlap ratio
- **Energy**: Total energy consumption, Energy per token
- **Scalability**: Performance scaling with NPU count

### 4.5 Baseline Comparisons

- Ring AllReduce (current implementation)
- Static batching (no continuous batching)
- No prefix caching
- No MoE overlap

---

## 5. Publication Strategy

### 5.1 Phase 1-2: System Tool Paper

**Venue**: IISWC, CAL, or similar
**Title**: "LLMServingSim 3.0: Enhanced Collective Communication Modeling for LLM Inference Serving"
**Focus**: Simulator accuracy improvement and optimization technique reproduction

### 5.2 Phase 3-4: Architecture Paper

**Venue**: MICRO, HPCA, or ISCA
**Title**: "Communication-Optimized LLM Inference: A Study of Collective Algorithms and MoE Overlap Strategies"
**Focus**: Novel communication algorithms and MoE overlap scheduling

---

## 6. Risk Assessment

### 6.1 Technical Risks

1. **Real hardware measurement complexity**: May require access to specific hardware
   - Mitigation: Use cloud instances (AWS, GCP) for measurement

2. **Algorithm implementation complexity**: Tree/Hierarchical AllReduce may be complex
   - Mitigation: Start with simplified models, iterate

3. **Overlap strategy effectiveness**: Overlap benefits may be limited
   - Mitigation: Profile communication-computation patterns first

### 6.2 Timeline Risks

1. **Phase 1 duration**: Calibration may take longer than expected
   - Mitigation: Use existing evaluation data for initial validation

2. **Phase 3-4 integration**: New algorithms may conflict with existing code
   - Mitigation: Design clean abstraction interfaces

---

## 7. Success Criteria

### 7.1 Phase 1 Success

- Simulation accuracy improved by >20% for collective communication
- MoE expert routing latency error <10%

### 7.2 Phase 2 Success

- Successfully reproduce all four optimization techniques
- Results match reported data within 15% error margin

### 7.3 Phase 3 Success

- Implement at least 3 new communication algorithms
- Demonstrate >10% performance improvement with optimal algorithm selection

### 7.4 Phase 4 Success

- Implement at least 2 overlap strategies
- Demonstrate >15% latency improvement for MoE models

---

## 8. References

1. LLMServingSim: "A HW/SW Co-Simulation Infrastructure for LLM Inference Serving at Scale" (IISWC'24)
2. vLLM: "Efficient Memory Management for Large Language Model Serving" (SIGMOD'24)
3. SGLang: "Efficient Execution of Large Language Models with Structured Pruning" (OSDI'24)
4. Orca: "A Distributed Serving System for LLMs" (OSDI'23)
5. FlashAttention: "Fast and Memory-Efficient Exact Attention with IO-Awareness" (NeurIPS'22)
6. PagedAttention: "Efficient Memory Management for Large Language Model Serving" (SIGMOD'24)
