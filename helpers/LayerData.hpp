#ifndef LAYER_DATA_HPP
#define LAYER_DATA_HPP
#include <stdint.h>

#pragma pack(push, 1)

struct block_q4_0 {
    uint16_t d;
    uint8_t qs[16]; //32weightsd
};

struct block_q4_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qs[16]; //32 weights
};

struct block_q8_0 {
    uint16_t d;
    int8_t qs[32]; //32 weights
};

struct block_fp32 {
    float qs[8]; //8 weights
};


static_assert(sizeof(block_q4_0) == 18, "Q4_0 must be exactly 18 bytes");
static_assert(sizeof(block_q4_1) == 20, "Q4_1 must be exactly 20 bytes");
static_assert(sizeof(block_q8_0) == 34, "Q8_0 must be exactly 34 bytes");
static_assert(sizeof(block_fp32) == 32, "FP32 must be exactly 32 bytes");


struct output_norm {
    block_fp32 data[1152/8];
};

struct token_embed {
    block_q8_0 data[1152*262144/32];
};

struct transformer_blk_0_2 {
    block_q4_0 attn_k[1152*256/32];
    block_fp32 attn_k_norm[256/8];
    block_fp32 attn_norm[1152/8];
    block_q4_0 attn_output[1024*1152/32];
    block_q4_0 attn_q[1152*1024/32];
    block_fp32 attn_q_norm[256/8];
    block_q4_0 attn_v[1152*256/32];
    block_q4_1 ffn_down[6912*1152/32];
    block_q4_0 ffn_gate[1152*6912/32];
    block_fp32 ffn_norm[1152/8];
    block_q4_0 ffn_up[1152*6912/32];
    block_fp32 post_attn_norm[1152/8];
    block_fp32 post_ffw_norm[1152/8];
};

struct transformer_blk_3_25 {
    block_q4_0 attn_k[1152*256/32];
    block_fp32 attn_k_norm[256/8];
    block_fp32 attn_norm[1152/8];
    block_q4_0 attn_output[1024*1152/32];
    block_q4_0 attn_q[1152*1024/32];
    block_fp32 attn_q_norm[256/8];
    block_q4_0 attn_v[1152*256/32];
    block_q4_0 ffn_down[6912*1152/32];
    block_q4_0 ffn_gate[1152*6912/32];
    block_fp32 ffn_norm[1152/8];
    block_q4_0 ffn_up[1152*6912/32];
    block_fp32 post_attn_norm[1152/8];
    block_fp32 post_ffw_norm[1152/8];
};

struct gemma_3_1b {
    output_norm output_normalization;
    token_embed token_embeddings;
    transformer_blk_0_2 blocks_0_to_2[3];
    transformer_blk_3_25 blocks_3_to_25[23];
};

#pragma pack(pop)

#endif

