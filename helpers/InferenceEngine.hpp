#ifndef INFERENCE_ENGINE_HPP
#define INFERENCE_ENGINE_HPP

#include "LayerData.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix-unified.hpp>
#include <iostream>
#include <chrono>
#include <cmath>

namespace sycl_matrix = sycl::ext::oneapi::experimental::matrix;

class GemmaInferenceEngine
{
public:
    GemmaInferenceEngine(sycl::queue &q, const gemma_3_1b *weights)
        : q(q),
          dev(q.get_device()),
          local_weights(weights)
    {
        std::cout << "Initializing Backend Accelerator" << std::endl;
        std::cout << "Device: " << dev.get_info<sycl::info::device::name>() << std::endl;
        std::cout << "Max Compute Units: " << dev.get_info<sycl::info::device::max_compute_units>() << std::endl;

        hidden_state_space = sycl::malloc_shared<float>(32768 * 1152, q);
        norm_buf           = sycl::malloc_shared<float>(32768 * 1152, q); // Crucial for Pre-Norm Architecture
        hidden_state_half  = sycl::malloc_shared<sycl::half>(32768 * 1152, q);
        
        size_t total_kv_elements = 26ULL * 2 * 32768 * 256;
        kv_cache = sycl::malloc_shared<float>(total_kv_elements, q);
        q.memset(kv_cache, 0, total_kv_elements * sizeof(float)).wait();

        query_buf    = sycl::malloc_shared<float>(32768 * 1024, q); 
        key_buf      = sycl::malloc_shared<float>(32768 * 256, q);
        value_buf    = sycl::malloc_shared<float>(32768 * 256, q);
        attn_out_buf = sycl::malloc_shared<float>(32768 * 1024, q);
        ffn_gate_buf = sycl::malloc_shared<float>(32768 * 6912, q);
        ffn_up_buf   = sycl::malloc_shared<float>(32768 * 6912, q);
        ffn_down_buf = sycl::malloc_shared<float>(32768 * 1152, q);
        logits       = sycl::malloc_shared<float>(262144, q);
        
        temp_half_1024 = sycl::malloc_shared<sycl::half>(32768 * 1024, q);
        temp_half_6912 = sycl::malloc_shared<sycl::half>(32768 * 6912, q);
    }
    void forward(const int32_t *token_ids, int num_tokens, int current_pos)
    {
        // Extract class members into local variables to prevent ANY implicit 'this' captures 
        // propagating down to the device kernel level.
        float* local_hidden_state_space = this->hidden_state_space;
        sycl::half* local_hidden_state_half = this->hidden_state_half;
        const gemma_3_1b* weights = this->local_weights;

        // Step 1: Embedding lookups
        get_token_embeddings(token_ids, num_tokens);
        
        // Step 2: Transformer Blocks (26 Layers)
        for (int l = 0; l < 26; l++) {
            if (l < 3) {
                execute_layer(weights->blocks_0_to_2[l], l, num_tokens, current_pos);
            } else {
                execute_layer(weights->blocks_3_to_25[l-3], l, num_tokens, current_pos);
            }
        }

        // Step 3: Final Post-Transformer Norm 
        // (In-place operation is okay here since we don't need the residual state anymore)
        perform_rms_norm(num_tokens, weights->output_normalization.data, 1152, local_hidden_state_space, local_hidden_state_space);
        
        // Step 4: Cast to half precision for XMX Logits calculation
        cast_to_half(local_hidden_state_space, local_hidden_state_half, num_tokens * 1152);
        
        // Step 5: Compute Logits (Pass num_tokens to only calculate the prediction for the last token)
        compute_logits(weights->token_embeddings.data, 1152, 262144, num_tokens);
        
        // Ensure all device operations finish before we return execution to the CPU
        q.wait();
    }

    sycl::queue &get_queue() { return q; }
    float* get_logits(){ return logits; }

private:
    const gemma_3_1b *local_weights;
    sycl::queue &q;
    sycl::device dev;
    
    float* hidden_state_space; 
    float* norm_buf;           
    sycl::half* hidden_state_half;
    float* kv_cache; 
    
    float* query_buf;    
    float* key_buf;      
    float* value_buf;    
    float* attn_out_buf; 
    float* ffn_gate_buf; 
    float* ffn_up_buf;   
    float* ffn_down_buf; 
    float* logits;
    
    sycl::half* temp_half_1024;
    sycl::half* temp_half_6912;

    void get_token_embeddings(const int32_t *token_ids, int num_tokens)
    {
        float *output = this->hidden_state_space;
        const block_q8_0 *embd_table = this->local_weights->token_embeddings.data;

        q.submit([&](sycl::handler &h) { 
            h.parallel_for(sycl::range<1>(num_tokens * 36), [=](sycl::id<1> global_idx) {
                int t_idx = global_idx / 36;
                int b_idx = global_idx % 36;
                int32_t token_id = token_ids[t_idx];
                
                block_q8_0 block = embd_table[token_id * 36 + b_idx];
                sycl::half scale = reinterpret_cast<const sycl::half&>(block.d);
                auto* raw_ptr = reinterpret_cast<const sycl::vec<int8_t, 16>*>(block.qs);
                
                sycl::vec<int8_t, 16> quants_part1 = raw_ptr[0];
                sycl::vec<int8_t, 16> quants_part2 = raw_ptr[1];
                
                float common_scale = static_cast<float>(scale) * 33.941125f; // scale by sqrt(dim)
                sycl::vec<float, 16> floats1 = quants_part1.convert<float>() * common_scale;
                sycl::vec<float, 16> floats2 = quants_part2.convert<float>() * common_scale;
                
                auto* out_ptr = reinterpret_cast<sycl::vec<float, 16>*>(&output[global_idx * 32]);
                out_ptr[0] = floats1;
                out_ptr[1] = floats2; 
            }); 
        }).wait();
    }
    
    void perform_rms_norm_heads(int num_tokens, const block_fp32* layer, int num_heads, int head_dim, float* data) {
        q.parallel_for(sycl::nd_range<1>(num_tokens * num_heads * 32, 32), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = item.get_sub_group();
            int group_idx = item.get_group(0); 
            int t_id = sg.get_local_id();
            
            float* head_ptr = &data[group_idx * head_dim];

            float sum_sq = 0;
            for(int i = 0; i < head_dim / 32; ++i) {
                float val = head_ptr[t_id + i * 32];
                sum_sq += val * val;
            }
            
            float inv_std = 1.0f / sycl::sqrt(sycl::reduce_over_group(sg, sum_sq, sycl::plus<>()) / head_dim + 1e-6f);

            for(int i = 0; i < head_dim / 32; ++i) {
                int col = t_id + i * 32;
                float weight = layer[col / 8].qs[col % 8];
                head_ptr[col] *= inv_std * (1.0f + weight);
            }
        });
    }

    void perform_rms_norm(int32_t num_tokens, const block_fp32 *layer, int layer_size, const float* input_ptr, float* output_ptr){
        int elements_per_thread = layer_size / 32;

        q.parallel_for(sycl::nd_range<1>(num_tokens * 32, 32), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]]{
            auto sg = item.get_sub_group();
            int t_idx = item.get_group(0);
            int t_id = sg.get_local_id();
            
            float sum_sq = 0.0f;
            const float *in_row = &input_ptr[t_idx * layer_size];
            float *out_row = &output_ptr[t_idx * layer_size];

            for(int i = 0; i < elements_per_thread; ++i){
                float val = in_row[t_id + i * 32];
                sum_sq += val * val;
            }
            
            float inv_sum = 1.0f / sycl::sqrt((sycl::reduce_over_group(sg, sum_sq, sycl::plus<>()) / (float)layer_size) + 1e-6f);
            
            for (int i = 0; i < elements_per_thread; ++i){
                int col_idx = t_id + i * 32;
                float weight = layer[col_idx / 8].qs[col_idx % 8];
                out_row[col_idx] = in_row[col_idx] * inv_sum * (1.0f + weight);
            }
        });
    }

    void matmul(const block_q4_0* block, int M, int K, int N, sycl::half* input_A, float* output_ptr) {
        const size_t TM = 8; const size_t TN = 16; const size_t TK = 16;
        sycl::range<2> global(((M + TM - 1) / TM), ((N + TN - 1) / TN) * 16);
        sycl::range<2> local(1, 16);

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> slm_B(sycl::range<1>(TK * TN), h);

            h.parallel_for(sycl::nd_range<2>(global, local),[=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                sycl::sub_group sg = item.get_sub_group();
                int sg_row = item.get_group(0) * TM; 
                int sg_col = item.get_group(1) * TN;
                int l_id = item.get_local_id(1);

                sycl_matrix::joint_matrix<sycl::sub_group, sycl::half, sycl_matrix::use::a, TM, TK, sycl_matrix::layout::row_major> tA;
                sycl_matrix::joint_matrix<sycl::sub_group, sycl::half, sycl_matrix::use::b, TK, TN, sycl_matrix::layout::row_major> tB;
                sycl_matrix::joint_matrix<sycl::sub_group, float,      sycl_matrix::use::accumulator, TM, TN> tC;
                sycl_matrix::joint_matrix_fill(sg, tC, 0.0f);

                if (sg_row >= M || sg_col >= N) return;

                for (int k = 0; k < K; k += TK) {
                    // Fetch accurate transposed TKxTN weights into Local Memory
                    int n = sg_col + l_id;
                    int block_idx = (n * (K / 32)) + (k / 32);
                    bool is_upper_half = ((k % 32) != 0);

                    if (n < N) {
                        const block_q4_0& b = block[block_idx];
                        sycl::half w_scale = reinterpret_cast<const sycl::half&>(b.d);
                        
                        for (int i = 0; i < 16; i++) {
                            uint8_t raw = b.qs[i];
                            float val = is_upper_half ? (raw >> 4) : (raw & 0x0F);
                            slm_B[i * 16 + l_id] = static_cast<sycl::half>((val - 8.0f)) * w_scale; // transposed fill
                        }
                    }
                    sycl::group_barrier(sg);

                    sycl::half* ptr_A_raw = input_A + (sg_row * K + k);
                    auto global_ptr_A = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(ptr_A_raw);
                    sycl_matrix::joint_matrix_load(sg, tA, global_ptr_A, (size_t)K);

                    auto slm_ptr_B = slm_B.get_multi_ptr<sycl::access::decorated::no>();
                    sycl_matrix::joint_matrix_load(sg, tB, slm_ptr_B, TN);
                    sycl_matrix::joint_matrix_mad(sg, tC, tA, tB, tC);
                    
                    sycl::group_barrier(sg);
                }

                if (sg_row < M && sg_col < N) {
                    float* ptr_C = output_ptr + (sg_row * N + sg_col);
                    auto global_ptr_C = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(ptr_C);
                    sycl_matrix::joint_matrix_store(sg, tC, global_ptr_C, (size_t)N, sycl_matrix::layout::row_major);
                }
            });
        });
    }    

    void matmul(const block_q4_1* block, int M, int K, int N, sycl::half* input_A, float* output_ptr) {
        const size_t TM = 8; const size_t TN = 16; const size_t TK = 16;
        sycl::range<2> global(((M + TM - 1) / TM), ((N + TN - 1) / TN) * 16);
        sycl::range<2> local(1, 16);

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> slm_B(sycl::range<1>(TK * TN), h);

            h.parallel_for(sycl::nd_range<2>(global, local), [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                sycl::sub_group sg = item.get_sub_group();
                int sg_row = item.get_group(0) * TM; 
                int sg_col = item.get_group(1) * TN;
                int l_id = item.get_local_id(1);

                sycl_matrix::joint_matrix<sycl::sub_group, sycl::half, sycl_matrix::use::a, TM, TK, sycl_matrix::layout::row_major> tA;
                sycl_matrix::joint_matrix<sycl::sub_group, sycl::half, sycl_matrix::use::b, TK, TN, sycl_matrix::layout::row_major> tB;
                sycl_matrix::joint_matrix<sycl::sub_group, float,      sycl_matrix::use::accumulator, TM, TN> tC;
                sycl_matrix::joint_matrix_fill(sg, tC, 0.0f);

                if (sg_row >= M || sg_col >= N) return;

                for (int k = 0; k < K; k += TK) {
                    int n = sg_col + l_id;
                    int block_idx = (n * (K / 32)) + (k / 32);
                    bool is_upper_half = ((k % 32) != 0);

                    if (n < N) {
                        const block_q4_1& b = block[block_idx];
                        sycl::half w_scale = reinterpret_cast<const sycl::half&>(b.d);
                        sycl::half m_scale = reinterpret_cast<const sycl::half&>(b.m);
                        
                        for (int i = 0; i < 16; i++) {
                            uint8_t raw = b.qs[i];
                            float val = is_upper_half ? (raw >> 4) : (raw & 0x0F);
                            slm_B[i * 16 + l_id] = static_cast<sycl::half>(val) * w_scale + m_scale;
                        }
                    }
                    sycl::group_barrier(sg);

                    sycl::half* ptr_A_raw = input_A + (sg_row * K + k);
                    auto global_ptr_A = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(ptr_A_raw);
                    sycl_matrix::joint_matrix_load(sg, tA, global_ptr_A, (size_t)K);

                    auto slm_ptr_B = slm_B.get_multi_ptr<sycl::access::decorated::no>();
                    sycl_matrix::joint_matrix_load(sg, tB, slm_ptr_B, TN);
                    sycl_matrix::joint_matrix_mad(sg, tC, tA, tB, tC);
                    
                    sycl::group_barrier(sg);
                }

                if (sg_row < M && sg_col < N) {
                    float* ptr_C = output_ptr + (sg_row * N + sg_col);
                    auto global_ptr_C = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(ptr_C);
                    sycl_matrix::joint_matrix_store(sg, tC, global_ptr_C, (size_t)N, sycl_matrix::layout::row_major);
                }
            });
        });
    }

    void apply_rope(float *Q, float* K, int num_tokens, int pos_offset, int layer_idx) {
    float base = 1000000.0f; // gemma3.rope.freq_base

    // Q has 4 heads of size 256
    q.submit([&](sycl::handler &h){
        h.parallel_for(sycl::range<1>(num_tokens * 4 * 128), [=](sycl::id<1> idx){
            int token_idx = idx[0] / (4 * 128);
            int head_idx  = (idx[0] % (4 * 128)) / 128;
            int i         = idx[0] % 128; // 0 to 127
            int actual_pos = token_idx + pos_offset;
            
            float frequency = sycl::pow(base, -( (float)i * 2.0f / 256.0f ));
            float angle = (float)actual_pos * frequency;
            float s = sycl::sin(angle), c = sycl::cos(angle);
            
            // LLaMA Style: First half and Second half of the 256 head
            int idx_real = token_idx * 1024 + head_idx * 256 + i;
            int idx_imag = token_idx * 1024 + head_idx * 256 + i + 128;
            
            float x = Q[idx_real];
            float y = Q[idx_imag];

            Q[idx_real] = x*c - y*s;
            Q[idx_imag] = x*s + y*c;
        });
    });
    
    // K has 1 head of size 256
    q.submit([&](sycl::handler &h){
        h.parallel_for(sycl::range<1>(num_tokens * 1 * 128), [=](sycl::id<1> idx){
            int token_idx = idx[0] / 128;
            int i         = idx[0] % 128;
            int actual_pos = token_idx + pos_offset;
            
            float frequency = sycl::pow(base, -( (float)i * 2.0f / 256.0f ));
            float angle = (float)actual_pos * frequency;
            float s = sycl::sin(angle), c = sycl::cos(angle);
            
            int idx_real = token_idx * 256 + i;
            int idx_imag = token_idx * 256 + i + 128;
            
            float x = K[idx_real];
            float y = K[idx_imag];
            
            K[idx_real] = x*c - y*s;
            K[idx_imag] = x*s + y*c;
        });
    });
}
    // 3-Pass Online Softmax to bypass SLM constraints explicitly handling 32k contexts O(1) Memory
    void attention_swipe(float* Q, float* K, float* V, float* out, int pos_offset, int num_tokens, int layer_idx) {
        q.submit([&](sycl::handler &h) {
            h.parallel_for(sycl::nd_range<1>(num_tokens * 64, 64),[=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                int token_idx = item.get_group(0); 
                int head_idx = item.get_local_id() / 16; 
                int sg_lid = sg.get_local_id(); 
                
                int actual_pos = pos_offset + token_idx;
                int start_pos = (layer_idx % 6 != 5) ? actual_pos - 512 + 1 : 0; // Gemma 3 Sliding Window
                start_pos = (start_pos < 0) ? 0 : start_pos;
                
                float my_q[16];
                for(int i = 0; i < 16; i++){
                    my_q[i] = Q[token_idx * 1024 + head_idx * 256 + sg_lid * 16 + i];
                }

                float local_max = -INFINITY;
                for (int past_pos = start_pos; past_pos <= actual_pos; ++past_pos) {
                    float raw_dot = 0;
                    int k_offset = (layer_idx * 32768 * 256) + (past_pos * 256);
                    for (int i = 0; i < 16; i++) {
                        raw_dot += my_q[i] * K[k_offset + sg_lid * 16 + i];
                    }
                    float total_score = sycl::reduce_over_group(sg, raw_dot, sycl::plus<>());
                    total_score *= 0.0625f; // d_k scaling
                    total_score = 50.0f * sycl::tanh(total_score / 50.0f);
                    
                    if (total_score > local_max) local_max = total_score;
                }
                
                float local_sum = 0.0f;
                for (int past_pos = start_pos; past_pos <= actual_pos; ++past_pos) {
                    float raw_dot = 0;
                    int k_offset = (layer_idx * 32768 * 256) + (past_pos * 256);
                    for (int i = 0; i < 16; i++) {
                        raw_dot += my_q[i] * K[k_offset + sg_lid * 16 + i];
                    }
                    float total_score = sycl::reduce_over_group(sg, raw_dot, sycl::plus<>());
                    total_score *= 0.0625f;
                    total_score = 50.0f * sycl::tanh(total_score / 50.0f);
                    local_sum += sycl::exp(total_score - local_max);
                }
                
                float my_v[16] = {0.0f};
                for (int past_pos = start_pos; past_pos <= actual_pos; ++past_pos) {
                    float raw_dot = 0;
                    int k_offset = (layer_idx * 32768 * 256) + (past_pos * 256);
                    for (int i = 0; i < 16; i++) {
                        raw_dot += my_q[i] * K[k_offset + sg_lid * 16 + i];
                    }
                    float total_score = sycl::reduce_over_group(sg, raw_dot, sycl::plus<>());
                    total_score *= 0.0625f;
                    total_score = 50.0f * sycl::tanh(total_score / 50.0f);
                    float prob = sycl::exp(total_score - local_max) / local_sum;
                    int v_offset = (layer_idx * 32768 * 256) + (past_pos * 256) + (sg_lid * 16);
                    for (int i = 0; i < 16; i++){
                        my_v[i] += V[v_offset + i] * prob;
                    }
                }
                
                for(int i = 0; i < 16; i++){
                    out[token_idx * 1024 + head_idx * 256 + sg_lid * 16 + i] = my_v[i];
                }
            });
        });
    }

    void apply_gelu_ffn(float* gate_buf, float* up_buf, int num_tokens, int ffn_dim){
        q.parallel_for(sycl::range<1>(num_tokens * ffn_dim), [=](sycl::id<1> idx){
            float x = gate_buf[idx];
            float u = up_buf[idx];
            float gelu_x = 0.5f * x * (1.0f + sycl::erf(x * 0.70710678118f));
            gate_buf[idx] = gelu_x * u;
        });
    }

    void apply_residual(float* hidden_state, float* layer_output, int num_tokens, int dim){
        q.parallel_for(sycl::range<1>(num_tokens * dim),[=](sycl::id<1> idx){
            hidden_state[idx] += layer_output[idx]; 
        });
    }

    template <typename T>
    void execute_layer(const T& blk, int layer_idx, int num_tokens, int current_pos) {
        // --- PHASE 1: ATTENTION ---
        perform_rms_norm(num_tokens, blk.attn_norm, 1152, hidden_state_space, norm_buf);
        cast_to_half(norm_buf, hidden_state_half, num_tokens * 1152);
        
        matmul(blk.attn_q, num_tokens, 1152, 1024, hidden_state_half, query_buf);
        matmul(blk.attn_k, num_tokens, 1152, 256,  hidden_state_half, key_buf);
        matmul(blk.attn_v, num_tokens, 1152, 256,  hidden_state_half, value_buf);

        perform_rms_norm_heads(num_tokens, blk.attn_q_norm, 4, 256, query_buf);
        perform_rms_norm_heads(num_tokens, blk.attn_k_norm, 1, 256, key_buf);

        apply_rope(query_buf, key_buf, num_tokens, current_pos, layer_idx);

        // FIX: Extract class members into local variables so the SYCL lambda captures pointers, not 'this'
        float* local_kv_cache = this->kv_cache;
        float* local_key_buf = this->key_buf;
        float* local_value_buf = this->value_buf;

        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(num_tokens * 256),[=](sycl::id<1> idx) {
                int t_idx = idx[0] / 256;
                int c_idx = idx[0] % 256;
                int actual_pos = current_pos + t_idx;
                
                size_t layer_stride = 32768 * 256;
                size_t pos_offset_kv = (size_t)actual_pos * 256;
                
                // Use the local pointers inside the device kernel
                local_kv_cache[(layer_idx * layer_stride) + pos_offset_kv + c_idx] = local_key_buf[idx[0]];
                local_kv_cache[(26 * layer_stride) + (layer_idx * layer_stride) + pos_offset_kv + c_idx] = local_value_buf[idx[0]];
            });
        }).wait();

        attention_swipe(query_buf, kv_cache, kv_cache + (26 * 32768 * 256), attn_out_buf, current_pos, num_tokens, layer_idx);

        cast_to_half(attn_out_buf, temp_half_1024, num_tokens * 1024);
        matmul(blk.attn_output, num_tokens, 1024, 1152, temp_half_1024, ffn_down_buf); 

        perform_rms_norm(num_tokens, blk.post_attn_norm, 1152, ffn_down_buf, ffn_down_buf);
        apply_residual(hidden_state_space, ffn_down_buf, num_tokens, 1152);

        // --- PHASE 2: FEED-FORWARD ---
        perform_rms_norm(num_tokens, blk.ffn_norm, 1152, hidden_state_space, norm_buf);
        cast_to_half(norm_buf, hidden_state_half, num_tokens * 1152);

        matmul(blk.ffn_up,   num_tokens, 1152, 6912, hidden_state_half, ffn_up_buf);
        matmul(blk.ffn_gate, num_tokens, 1152, 6912, hidden_state_half, ffn_gate_buf);

        apply_gelu_ffn(ffn_gate_buf, ffn_up_buf, num_tokens, 6912);

        cast_to_half(ffn_gate_buf, temp_half_6912, num_tokens * 6912);
        matmul(blk.ffn_down, num_tokens, 6912, 1152, temp_half_6912, ffn_down_buf);

        perform_rms_norm(num_tokens, blk.post_ffw_norm, 1152, ffn_down_buf, ffn_down_buf);
        apply_residual(hidden_state_space, ffn_down_buf, num_tokens, 1152);
    }
    void compute_logits(const block_q8_0* embd_table, int K, int VocabSize, int num_tokens) {
        // Point to the last token parsed for predictions during prefill/decode
        sycl::half* hidden = this->hidden_state_half + (num_tokens - 1) * K; 
        float* out = this->logits;

        q.parallel_for(sycl::range<1>(VocabSize), [=](sycl::id<1> v_idx) {
            float sum = 0.0f;
            for (int b = 0; b < K / 32; b++) {
                block_q8_0 block = embd_table[v_idx * 36 + b];
                float scale = static_cast<float>(reinterpret_cast<const sycl::half&>(block.d));
                for (int i = 0; i < 32; i++) {
                    float weight = static_cast<float>(block.qs[i]) * scale;
                    float state_val = static_cast<float>(hidden[b * 32 + i]);
                    sum += weight * state_val;
                }
            }
            out[v_idx] = sum;
        });
    }

    void cast_to_half(float* src, sycl::half* dst, int count) {
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
            dst[i] = static_cast<sycl::half>(src[i]);
        }); 
    }
};

#endif


