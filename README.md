# Gemma3-XMX-Engine 🚀

A high-performance, bare-metal inference engine for **Gemma 3 1B** written entirely in C++ and SYCL. 

This project was built to explore the absolute limits of Intel's hardware architecture, bypassing high-level libraries (PyTorch/HuggingFace) to talk directly to **XMX DPAS (Systolic)** engines and GPU ALUs.

## 🛠️ The "From Scratch" Stack
Unlike most inference scripts, this is a complete implementation of the LLM pipeline:
*   **Binary GGUF Parser:** Custom-built parser to handle quantized 4-bit (Q4_0) weight formats.
*   **BPE/SPE Tokenizer:** A from-scratch C++ implementation of the Byte-Pair Encoding and SentencePiece tokenizer.
*   **SYCL/XMX Kernel Suite:** Custom kernels utilizing `joint_matrix` to schedule Intel Xe Matrix Extensions (XMX).

## 🚀 Performance
*   **Throughput:** ~20 tokens/sec on Intel Arc 140v.
*   **Hardware Utilization:** Concurrent execution of GPU ALUs (for RoPE, Softmax, and Activations) and DPAS engines (for Matmuls).
*   **Memory Strategy:** Zero-copy shared memory architecture with on-the-fly dequantization.

## 🚧 Project State: Research & Development
**Current Status:** The engine hits 20 tok/s (approx. 60% of the speed of llama.cpp, the pioneer).
**The Challenge:** Currently debugging numerical alignment and tensor layout between the XMX systolic arrays and the activation buffers. Output is currently non-coherent, but the architectural throughput is validated.

## 🧩 Technical Deep Dive
*   **Fused Dequantization kernels:** Implemented custom Matrix multiplication kernels to use GPU ALU for asnychronous weight dequantization while using XMX Engines for Matrix Multiplication.
*   **3-Pass Online Softmax:** Implemented to bypass SLM (Shared Local Memory) constraints, enabling O(1) memory complexity for large contexts.
*   **Asymmetric Scheduling:** Standard GPU ALUs handle the logic (On the fly weight dequantization and Activations) while XMX handles the Matrix Multiplications.
*   **SIMD Optimized:** Utilizes sub-group primitives and branchless logic to saturate the memory wall.

---
*Note: This is an R&D project intended to showcase systems level hardware orchestration.*