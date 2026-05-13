#ifndef GEMMA_READER_HPP
#define GEMMA_READER_HPP

#include <iostream>
#include <vector>
#include <string>
#include <string_view>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include<stdint.h>
#include<fstream>
#include<filesystem>
#include"LayerData.hpp"
#include<sycl/sycl.hpp>




class GemmaReader {
public:
    GemmaReader(sycl::queue& q, const std::string& filepath) {
        file_size = std::filesystem::file_size(filepath);
        data =  sycl::malloc_shared<unsigned char>(file_size, q);
        std::ifstream file(filepath, std::ios::binary);
        file.read(reinterpret_cast<char*>(data), file_size);
        file.close();
    }

    std::vector<std::string> get_tokens() const {
        const int vocab_size = 262144;
        std::vector<std::string> tokens(vocab_size);
        uint64_t offset = 995;
        for(int i = 0; i < vocab_size; i++) {
            uint64_t key_len;
            std::memcpy(&key_len, data + offset, 8); 
            offset += 8;
            tokens[i] = std::string(reinterpret_cast<const char*>(data + offset), key_len);
            offset += key_len;
        }
        return tokens;
    }

    std::vector<float> get_scores() const {
        const int vocab_size = 262144;
        std::vector<float> scores(vocab_size);
        uint64_t offset = 4413558;
        for (int i = 0; i <= vocab_size - 16; i += 16) {
            _mm_prefetch(reinterpret_cast<const char*>(data + offset + 128), _MM_HINT_T0);
            __m256 r1 = _mm256_loadu_ps(reinterpret_cast<const float*>(data + offset));
            __m256 r2 = _mm256_loadu_ps(reinterpret_cast<const float*>(data + offset + 32));
            _mm256_storeu_ps(&scores[i], r1);
            _mm256_storeu_ps(&scores[i + 8], r2);
            offset += 64; 
        }
        return scores;
    }

    std::vector<int32_t> get_token_types() const {
        const int vocab_size = 262144;
        std::vector<int32_t> types(vocab_size);
        uint64_t offset = 5462183;
        for(int i = 0; i <= vocab_size - 16; i += 16) {
            _mm_prefetch(reinterpret_cast<const char*>(data + offset + 128), _MM_HINT_T0);
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + offset));
            __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + offset + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&types[i]), r1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&types[i + 8]), r2);
            offset += 64;
        }
        return types;
    }

    std::string_view get_chat_template() const {
        uint64_t offset = 6511056;
        uint64_t string_len;
        std::memcpy(&string_len, data + offset, 8);
        return std::string_view(reinterpret_cast<const char*>(data + offset + 8), string_len);
    }

    const gemma_3_1b* load_weights() const{
        uint64_t offset = 6533121 + 31;
        return reinterpret_cast<const gemma_3_1b*>(data + offset);
    }
    


private:
    int fd = -1;
    size_t file_size = 0;
    unsigned char* data = nullptr;
    void * addr;
};

#endif


