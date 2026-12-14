# Quantization

Both models ship as GGUF Q4_K_M for llama.cpp, sized for 4GB RAM devices (model uses about 2.5GB, the OS takes the rest).

- Lite: 1,929,901,376 bytes, SHA256 8d256d889b858185dde9bb81591b01ee439b167b2330b97196660a1a4bf57e3d, score 129/194.
- Pro: 2,185,153,920 bytes, SHA256 5c5c068e2a2ffbe1ee4ba44de6d9ed00418b1d9586684a19fa12746a82db5bd7, score 133/194.

A Q3 requantization of Pro produced garbage and was rejected. Judge the quantized GGUF that ships, not the unquantized result.
