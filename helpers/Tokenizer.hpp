#ifndef GEMMA_TOKENIZER_HPP
#define GEMMA_TOKENIZER_HPP

#include <vector>
#include <string>
#include <string_view>
#include <unordered_map>
#include <map>
#include <algorithm>
#include <set>

using namespace std;


struct Symbol {
    int prev, next;
    string text;
};

class GemmaTokenizer {
public:
    GemmaTokenizer(vector<string> tokens_arg, vector<float> scores_arg, vector<int32_t> types_arg) 
        : tokens(std::move(tokens_arg)), scores(std::move(scores_arg)), token_types(std::move(types_arg)) 
    {
        for (int i = 0; i < (int)tokens.size(); i++) {
            token_id_map[tokens[i]] = i;
            if (token_types[i] == 3 || token_types[i] == 4) {
                if (tokens[i].find("<start_of_turn>") != string::npos || 
                    tokens[i].find("<end_of_turn>") != string::npos ||
                    tokens[i].find("<bos>") != string::npos) {
                    trie.insert(tokens[i], i);
                }
            }
        }
        for (int i = 0; i < 256; i++) {
            char b1[16], b2[16];
            snprintf(b1, 16, "<0x%02X>", i);
            snprintf(b2, 16, "<0x%02x>", i);
            if (token_id_map.count(b2)) byte_tokens[i] = token_id_map[b2];
            else if (token_id_map.count(b1)) byte_tokens[i] = token_id_map[b1];
            else byte_tokens[i] = 3;
            id_to_byte_map[byte_tokens[i]] = (uint8_t)i;
        }
    }

    vector<int32_t> tokenize(string s) {
        vector<int32_t> final_tokens;
        auto partitions = partition(s);
        for (auto &f : partitions) {
            if (f.is_special) final_tokens.push_back(f.id);
            else {
                string text = f.text;
                replace_all(text, " ", "\xe2\x96\x81");
                if (!text.empty() && text[0] != '\n' && (unsigned char)text[0] != 0xe2) {
                    text = "\xe2\x96\x81" + text;
                }
                auto merged = spe_merge_engine(text);
                final_tokens.insert(final_tokens.end(), merged.begin(), merged.end());
            }
        }
        return final_tokens;
    }

    string detokenize(const vector<int32_t>& ids) {
        string out;
        for (int32_t id : ids) {
            if (id_to_byte_map.count(id)) out.push_back(id_to_byte_map[id]);
            else out.append(tokens[id]);
        }
        replace_all(out, "\xe2\x96\x81", " ");
        return out;
    }

private:
    vector<string> tokens;
    vector<float> scores;
    vector<int32_t> token_types;
    int32_t byte_tokens[256];
    unordered_map<string, int> token_id_map;
    unordered_map<int, uint8_t> id_to_byte_map;
    
    struct Trie {
        map<char, Trie*> children;
        int token_id = -1;
        void insert(const string& s, int id) {
            Trie* curr = this;
            for(char c : s) {
                if(!curr->children[c]) curr->children[c] = new Trie();
                curr = curr->children[c];
            }
            curr->token_id = id;
        }
        pair<int, int> find_longest(const char* t, int len) {
            Trie* curr = this; pair<int, int> best = {0, -1};
            for(int i=0; i<len; i++) {
                if(!curr->children.count(t[i])) break;
                curr = curr->children[t[i]];
                if(curr->token_id != -1) best = {i+1, curr->token_id};
            }
            return best;
        }
    } trie;

    struct Fragment { bool is_special; int id; string text; };
    vector<Fragment> partition(string s) {
        vector<Fragment> chunks;
        int i=0, last=0, len=s.length();
        while(i < len) {
            auto m = trie.find_longest(&s[i], len-i);
            if(m.second != -1) {
                if(i > last) chunks.push_back({false, -1, s.substr(last, i-last)});
                chunks.push_back({true, m.second, ""});
                i += m.first; last = i;
            } else i++;
        }
        if(last < len) chunks.push_back({false, -1, s.substr(last)});
        return chunks;
    }


    vector<int32_t> spe_merge_engine(const string& s) {
        if(s.empty()) return {};
        vector<Symbol> syms;
        size_t off = 0;
        while(off < s.length()) {
            size_t n = unicode_len_utf8(s[off]);
            syms.push_back({(int)syms.size()-1, (int)syms.size()+1, s.substr(off, n)});
            off += n;
        }
        syms.back().next = -1;


        auto get_score = [&](int i) -> float {
            if (i < 0 || syms[i].next == -1) return -1e10;
            string bigram = syms[i].text + syms[syms[i].next].text;
            return token_id_map.count(bigram) ? scores[token_id_map[bigram]] : -1e10;
        };

        auto cmp = [&](int i, int j) {
            float si = get_score(i), sj = get_score(j);
            return si != sj ? si > sj : i < j;
        };
        set<int, decltype(cmp)> active_merges(cmp);

        for(int i=0; i<(int)syms.size()-1; i++) {
            if(get_score(i) > -1e9) active_merges.insert(i);
        }

        while(!active_merges.empty()) {
            int i = *active_merges.begin();
            active_merges.erase(active_merges.begin());

            int j = syms[i].next;
            if(j == -1) continue;


            int prev = syms[i].prev;
            int next_next = syms[j].next;

            if(prev != -1) active_merges.erase(prev);
            if(j != -1) active_merges.erase(j);


            syms[i].text += syms[j].text;
            syms[i].next = next_next;
            if(next_next != -1) syms[next_next].prev = i;
            
            // Re-insert updated potential merges
            if(get_score(i) > -1e9) active_merges.insert(i);
            if(prev != -1 && get_score(prev) > -1e9) active_merges.insert(prev);
        }

        vector<int32_t> out;
        for(int curr=0; curr != -1; curr = syms[curr].next) {
            if(token_id_map.count(syms[curr].text)) out.push_back(token_id_map[syms[curr].text]);
            else for(unsigned char c : syms[curr].text) out.push_back(byte_tokens[c]);
        }
        return out;
    }

    size_t unicode_len_utf8(unsigned char c) {
        if (c < 0x80) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
    }

    void replace_all(string& s, const string& src, const string& dst) {
        size_t p = 0;
        while((p = s.find(src, p)) != string::npos) {
            s.replace(p, src.length(), dst);
            p += dst.length();
        }
    }
};

#endif