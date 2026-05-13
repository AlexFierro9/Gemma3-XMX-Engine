#include "helpers/Reader.hpp"
#include "helpers/Tokenizer.hpp"
#include "helpers/InferenceEngine.hpp"
#include <sycl/sycl.hpp>
#include <iostream>
#include <chrono>

// icpx -O3 -march=native -fsycl \
//      -fsycl-targets=spir64_gen \
//      -Xsycl-target-backend "-device xe2-lpg" \
//      ./gemma3.cpp -o ./gemma3


using namespace std;

// Argmax sampler
int32_t sample_argmax(float* logits, int vocab_size) {
    float max_score = -INFINITY;
    int best_token = -1;
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] > max_score) {
            max_score = logits[i];
            best_token = i;
        }
    }
    return best_token;
}

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
        
        GemmaReader reader(q, "gemma-3-1b-it-Q4_0.gguf");
        auto tokens         = reader.get_tokens();
        auto scores         = reader.get_scores();
        auto token_types    = reader.get_token_types();
        
        cout << "Successfully loaded " << tokens.size() << " tokens. Tokenizer ready." << endl;
        
        GemmaTokenizer tokenizer(std::move(tokens), std::move(scores), std::move(token_types));
        const gemma_3_1b* weights = reader.load_weights();
        GemmaInferenceEngine InferenceEngine(q, weights);
        
        // Setup prompt
        auto string_tokens = tokenizer.tokenize("<start_of_turn>user\nCapital of United Stateso of America is?<end_of_turn>\n<start_of_turn>model\n");
        int num_tokens = string_tokens.size();
        
        // Allocate buffer large enough for Prompt + 150 generation tokens
        int32_t* token_ids = sycl::malloc_shared<int32_t>(2048, q);
        q.copy(string_tokens.data(), token_ids, num_tokens).wait();
        
        std::cout << "\n--- Generating ---" << std::endl;
        
        // 1. Context Prefill Stage
        auto t0 = std::chrono::high_resolution_clock::now();
        InferenceEngine.forward(token_ids, num_tokens, 0);
        InferenceEngine.get_queue().wait();
        auto t1 = std::chrono::high_resolution_clock::now();
        
        double ttft = std::chrono::duration<double>(t1 - t0).count();
        int vocab_size = 262144;
        
        // Fetch first generated token
        int32_t next_token = sample_argmax(InferenceEngine.get_logits(), vocab_size);
        std::cout << "Model Says: " << tokenizer.detokenize({next_token}) << std::flush;
        
        int current_pos = num_tokens;
        int generated_count = 1;
        int max_gen_tokens = 100;
        
        // 2. Auto-regressive Decoding Stage
        auto t2 = std::chrono::high_resolution_clock::now();
        
        for (int step = 0; step < max_gen_tokens; step++) {
            // Re-use front of array for the 1 new token passing into the engine
            token_ids[0] = next_token; 
            
            InferenceEngine.forward(token_ids, 1, current_pos);
            InferenceEngine.get_queue().wait();
            
            next_token = sample_argmax(InferenceEngine.get_logits(), vocab_size);
            
            // EOS Token (End of Turn) check
            if (next_token == 1 || next_token == 107) {
                break;
            }
            
            std::cout << tokenizer.detokenize({next_token}) << std::flush;
            
            current_pos++;
            generated_count++;
        }
        std::cout << std::endl;
        
        auto t3 = std::chrono::high_resolution_clock::now();
        double decode_time = std::chrono::duration<double>(t3 - t2).count();
        
        std::cout << "\n--- Execution Metrics ---" << std::endl;
        std::cout << "Prefill Tokens: " << num_tokens << std::endl;
        std::cout << "Time to First Token (TTFT): " << ttft << " seconds" << std::endl;
        std::cout << "Total Generated Tokens: " << generated_count << std::endl;
        std::cout << "Average TPS: " << (generated_count - 1) / decode_time << " tokens/sec" << std::endl;
        std::cout << "-------------------------" << std::endl;

        sycl::free(token_ids, q);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}


