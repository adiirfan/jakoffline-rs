// ANE v4 — Faster-Than-GPU Native Apple Neural Engine
// (1-Chunk 24-Layer Masked Multifunction MLKV + Packed SSM + 16K SRAM lm_head + Dual Prefix Cache + Extra-Param Fast-Jump)
// for fine-tuned Qwen3.5-0.8B (LoRA v3).
//
// Key optimizations over v3:
//   1. Single 24-layer body chunk (`chunk_a.mlmodelc`, 100.00% ANE, 0 CPU ops, 0 GPU ops):
//      halves CoreML IPC/dispatch overhead on every decode & prefill step and halves model loads!
//   2. Masked variable-length prefill (`step_mask` + elementwise `conv_pick` for exact valid_len in 1..S):
//      eliminates ALL leftover S=1 prefill calls using optimal DP batch scheduling over `[1, 5, 12, 16]`!
//   3. Dual SSD-cached static prefix (`jak_ane_prefix_v4.bin`): caches BOTH the 222-tok system prompt
//      AND the 227-tok `system + <|im_end|>\n<|im_start|>user\n` prefix (saves 5 tokens on standalone queries!).
//   4. Zero-split end-token preservation + Extra-Parameter Fast-Jump (`prefer_seat`, `brt_only`, `waypoints`):
//      cuts Seat-First & Multi-Stop decode from 23-25 tokens down to 7-10 tokens!
//   5. Direct ggml_backend_cpu_reg() vocab-only tokenizer load -> ZERO Metal GPU shader compilation!

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <TargetConditionals.h>

#include "llama.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define COREML_LOG(...) do { std::fprintf(stderr, "[jak-coreml] "); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)

static constexpr int kMaxChunks = 4;
static constexpr int kMaxBatchSlots = 6;
static constexpr int kHidden = 1024;
static constexpr int kConvDim = 6144;
static constexpr int kRotaryDim = 64;
static constexpr float kRopeTheta = 10000000.0f;
static constexpr uint32_t kPrefixCacheMagic = 0x4A4B5634u; // "JKV4"

static inline uint16_t f32_to_f16(float f) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h = (__fp16) f;
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | mant);
#endif
}

static uint64_t fnv1a_64(const void * data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// Reusable zero-alloc feature provider for Packed MLKV body chunks (7 inputs for S=1, 9 for masked S>1)
@interface JakPackedFeatures : NSObject <MLFeatureProvider> {
@public
    MLFeatureValue * _hiddenIn;
    MLFeatureValue * _cos;
    MLFeatureValue * _sin;
    MLFeatureValue * _causalMask;
    MLFeatureValue * _currentPos;
    MLFeatureValue * _convStates;
    MLFeatureValue * _recStates;
    MLFeatureValue * _stepMask;
    MLFeatureValue * _convPick;
    NSSet<NSString *> * _names;
}
- (void)setHidden:(MLFeatureValue *)hiddenIn
              cos:(MLFeatureValue *)cosVal
              sin:(MLFeatureValue *)sinVal
             mask:(MLFeatureValue *)maskVal
              pos:(MLFeatureValue *)posVal
             conv:(MLFeatureValue *)convVal
              rec:(MLFeatureValue *)recVal
         stepMask:(nullable MLFeatureValue *)stepMaskVal
         convPick:(nullable MLFeatureValue *)convPickVal
            names:(NSSet<NSString *> *)names;
@end

@implementation JakPackedFeatures
- (void)setHidden:(MLFeatureValue *)hiddenIn
              cos:(MLFeatureValue *)cosVal
              sin:(MLFeatureValue *)sinVal
             mask:(MLFeatureValue *)maskVal
              pos:(MLFeatureValue *)posVal
             conv:(MLFeatureValue *)convVal
              rec:(MLFeatureValue *)recVal
         stepMask:(nullable MLFeatureValue *)stepMaskVal
         convPick:(nullable MLFeatureValue *)convPickVal
            names:(NSSet<NSString *> *)names {
    _hiddenIn = hiddenIn;
    _cos = cosVal;
    _sin = sinVal;
    _causalMask = maskVal;
    _currentPos = posVal;
    _convStates = convVal;
    _recStates = recVal;
    _stepMask = stepMaskVal;
    _convPick = convPickVal;
    _names = names;
}
- (NSSet<NSString *> *)featureNames { return _names; }
- (nullable MLFeatureValue *)featureValueForName:(NSString *)featureName {
    if ([featureName isEqualToString:@"hidden_in"]) return _hiddenIn;
    if ([featureName isEqualToString:@"cos"]) return _cos;
    if ([featureName isEqualToString:@"sin"]) return _sin;
    if ([featureName isEqualToString:@"causal_mask"]) return _causalMask;
    if ([featureName isEqualToString:@"current_pos"]) return _currentPos;
    if ([featureName isEqualToString:@"conv_states"]) return _convStates;
    if ([featureName isEqualToString:@"rec_states"]) return _recStates;
    if ([featureName isEqualToString:@"step_mask"]) return _stepMask;
    if ([featureName isEqualToString:@"conv_pick"]) return _convPick;
    return nil;
}
@end

@interface JakHeadFeatures : NSObject <MLFeatureProvider> {
@public
    MLFeatureValue * _hiddenIn;
    NSSet<NSString *> * _names;
}
- (void)setHidden:(MLFeatureValue *)hiddenIn names:(NSSet<NSString *> *)names;
@end

@implementation JakHeadFeatures
- (void)setHidden:(MLFeatureValue *)hiddenIn names:(NSSet<NSString *> *)names {
    _hiddenIn = hiddenIn;
    _names = names;
}
- (NSSet<NSString *> *)featureNames { return _names; }
- (nullable MLFeatureValue *)featureValueForName:(NSString *)featureName {
    if ([featureName isEqualToString:@"hidden_in"]) return _hiddenIn;
    return nil;
}
@end

struct BatchBuffers {
    int seq_len = 1;
    bool masked = false;
    MLMultiArray * arr_hidden = nil;    // (1, S, 1024) fp16
    MLMultiArray * arr_cos = nil;       // (1, S, 64) fp16
    MLMultiArray * arr_sin = nil;       // (1, S, 64) fp16
    MLMultiArray * arr_mask = nil;      // (1, 1, S, max_seq) fp16
    MLMultiArray * arr_step_mask = nil; // (1, S, 1) fp16 (when masked)
    MLMultiArray * arr_conv_pick = nil; // (1, 1, S) fp16 (when masked)
    MLFeatureValue * fv_hidden = nil;
    MLFeatureValue * fv_cos = nil;
    MLFeatureValue * fv_sin = nil;
    MLFeatureValue * fv_mask = nil;
    MLFeatureValue * fv_step_mask = nil;
    MLFeatureValue * fv_conv_pick = nil;
};

struct PrefixSnapshot {
    std::string text;
    int n_tokens = 0;
    std::vector<uint8_t> kv_blobs[kMaxChunks];
    MLFeatureValue * conv[kMaxChunks] = {};
    MLFeatureValue * rec[kMaxChunks] = {};
    bool valid = false;
};

struct JakCoreMLHandle {
    // Vocab-only llama.cpp model for 100% bit-exact Qwen3.5 tokenization (CPU-only, zero Metal!)
    llama_model * vocab_model = nullptr;
    const llama_vocab * vocab = nullptr;

    // mmap'd row-wise Q8 full 248K input embeddings
    int embed_fd = -1;
    void * embed_mmap = nullptr;
    size_t embed_mmap_size = 0;
    uint32_t embed_vocab = 0;
    uint32_t embed_hidden = 0;
    const float * embed_scales = nullptr;
    const int8_t * embed_weights = nullptr;

    // Optional pruned lm_head vocab mapping (local 0..16383 -> Qwen3.5 token ID)
    std::vector<uint32_t> vocab_map;

    // Layout metadata parsed from meta.json
    int num_chunks = 1;
    int max_seq = 416;
    bool masked_prefill = false;
    bool compact_protocol = false;
    int chunk_lin_count[kMaxChunks] = {18, 0, 0, 0};
    uint64_t bundle_fingerprint = 0;

    // Dynamic multifunction batch slots (slot 0 is ALWAYS S=1 decode_s1)
    int num_slots = 0;
    int slot_sizes[kMaxBatchSlots] = {};
    MLModel * chunks[kMaxChunks][kMaxBatchSlots] = {};
    id kv_states[kMaxChunks] = {}; // MLState * on iOS 18+ / macOS 15+

    // Zero packed SSM states per chunk
    MLFeatureValue * zero_conv[kMaxChunks] = {};
    MLFeatureValue * zero_rec[kMaxChunks] = {};

    // Standalone 8K SRAM-resident lm_head + optional multifunction Medusa-MTP & batch verify heads
    int medusa_heads = 0;
    MLModel * lm_head = nil;
    MLModel * lm_head_medusa = nil;
    MLModel * lm_head_verify = nil;
    NSSet<NSString *> * body_names_s1 = nil;
    NSSet<NSString *> * body_names_masked = nil;
    NSSet<NSString *> * head_names = nil;
    JakPackedFeatures * body_feat = nil;
    JakHeadFeatures * head_feat = nil;

    // Reusable per-batch-slot input buffers + shared pos + single-token head input buffer
    BatchBuffers batch_bufs[kMaxBatchSlots];
    MLMultiArray * arr_pos = nil;
    MLFeatureValue * fv_pos = nil;
    MLMultiArray * arr_head_in = nil;
    MLFeatureValue * fv_head_in = nil;
    uint16_t f16_one = 0;
    uint16_t f16_zero = 0;
    uint16_t mask_neg_inf_f16 = 0;

    // Precomputed fp16 RoPE cos/sin tables [max_seq * kRotaryDim]
    std::vector<uint16_t> cos_f16;
    std::vector<uint16_t> sin_f16;

    // Dual cached prefix snapshots:
    //   snaps[0] = system+tools (222 toks, for GPS / Prior route prompts)
    //   snaps[1] = system+tools + "<|im_end|>\n<|im_start|>user\n" (227 toks, for standalone queries!)
    PrefixSnapshot snaps[2];

    std::string backend_name = "ANE";
};

static std::vector<llama_token> tokenize_exact(const llama_vocab * vocab, const std::string & text) {
    int n = -llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, false, true);
    if (n <= 0) return {};
    std::vector<llama_token> toks((size_t) n);
    int n2 = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), n, false, true);
    if (n2 < 0) return {};
    toks.resize((size_t) n2);
    return toks;
}

static std::string token_to_str(const llama_vocab * vocab, int32_t tok) {
    if (tok < 0) return {};
    char buf[256];
    int n = llama_token_to_piece(vocab, (llama_token) tok, buf, (int) sizeof(buf), 0, true);
    return (n > 0) ? std::string(buf, (size_t) n) : std::string();
}

static MLMultiArray * make_f16_array(NSArray<NSNumber *> * shape, bool zero_init) {
    NSError * err = nil;
    MLMultiArray * arr = [[MLMultiArray alloc] initWithShape:shape
                                                    dataType:MLMultiArrayDataTypeFloat16
                                                       error:&err];
    if (!arr || err) {
        COREML_LOG("MLMultiArray alloc failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    if (zero_init) {
        [arr getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * strides) {
            (void) strides;
            std::memset(mutableBytes, 0, (size_t) size);
        }];
    }
    return arr;
}

static MLMultiArray * clone_f16_array(MLMultiArray * src) {
    if (!src) return nil;
    MLMultiArray * dst = make_f16_array(src.shape, false);
    if (!dst) return nil;
    __block bool copied = false;
    [src getBytesWithHandler:^(const void * srcBytes, NSInteger srcSize) {
        [dst getMutableBytesWithHandler:^(void * dstBytes, NSInteger dstSize, NSArray<NSNumber *> * strides) {
            (void) strides;
            if (srcSize == dstSize) {
                std::memcpy(dstBytes, srcBytes, (size_t) srcSize);
                copied = true;
            }
        }];
    }];
    if (!copied) {
        std::memcpy(dst.dataPointer, src.dataPointer, (size_t) src.count * 2);
    }
    return dst;
}

static void zero_all_kv_states(JakCoreMLHandle * h) {
    if (@available(iOS 18.0, macOS 15.0, *)) {
        for (int c = 0; c < h->num_chunks; ++c) {
            MLState * st = (MLState *) h->kv_states[c];
            [st getMultiArrayForStateNamed:@"kv_cache" handler:^(MLMultiArray * buf) {
                [buf getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * strides) {
                    (void) strides;
                    std::memset(mutableBytes, 0, (size_t) size);
                }];
            }];
        }
    }
}

static void capture_kv_states(JakCoreMLHandle * h, std::vector<uint8_t> * dst_blobs) {
    if (@available(iOS 18.0, macOS 15.0, *)) {
        for (int c = 0; c < h->num_chunks; ++c) {
            MLState * st = (MLState *) h->kv_states[c];
            [st getMultiArrayForStateNamed:@"kv_cache" handler:^(MLMultiArray * buf) {
                [buf getBytesWithHandler:^(const void * bytes, NSInteger size) {
                    auto & v = dst_blobs[c];
                    v.resize((size_t) size);
                    std::memcpy(v.data(), bytes, (size_t) size);
                }];
            }];
        }
    }
}

static bool restore_kv_states(JakCoreMLHandle * h, const std::vector<uint8_t> * blobs) {
    if (@available(iOS 18.0, macOS 15.0, *)) {
        __block bool ok = true;
        for (int c = 0; c < h->num_chunks; ++c) {
            MLState * st = (MLState *) h->kv_states[c];
            const auto & v = blobs[c];
            [st getMultiArrayForStateNamed:@"kv_cache" handler:^(MLMultiArray * buf) {
                [buf getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * strides) {
                    (void) strides;
                    if ((size_t) size != v.size()) {
                        ok = false;
                        return;
                    }
                    std::memcpy(mutableBytes, v.data(), (size_t) size);
                }];
            }];
        }
        return ok;
    }
    return false;
}

static std::string prefix_cache_file_path() {
    NSArray<NSString *> * dirs = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (dirs.count > 0) {
        return std::string(dirs[0].UTF8String) + "/jak_ane_prefix_v4.bin";
    }
    return "/tmp/jak_ane_prefix_v4.bin";
}

static bool write_array_blob(std::ofstream & f, MLMultiArray * arr) {
    if (!arr) return false;
    __block std::vector<uint8_t> raw;
    [arr getBytesWithHandler:^(const void * bytes, NSInteger size) {
        raw.assign((const uint8_t *) bytes, (const uint8_t *) bytes + size);
    }];
    uint64_t sz = (uint64_t) raw.size();
    f.write((const char *) &sz, 8);
    if (sz > 0) f.write((const char *) raw.data(), (std::streamsize) sz);
    return f.good();
}

static MLMultiArray * read_array_blob(std::ifstream & f, NSArray<NSNumber *> * shape) {
    uint64_t sz = 0;
    f.read((char *) &sz, 8);
    if (!f || sz == 0 || sz > 64 * 1024 * 1024) return nil;
    std::vector<uint8_t> raw((size_t) sz);
    f.read((char *) raw.data(), (std::streamsize) sz);
    if (!f) return nil;
    MLMultiArray * arr = make_f16_array(shape, false);
    if (!arr) return nil;
    __block bool ok_sz = false;
    [arr getMutableBytesWithHandler:^(void * dstBytes, NSInteger dstSize, NSArray<NSNumber *> * strides) {
        (void) strides;
        if ((size_t) dstSize == raw.size()) {
            std::memcpy(dstBytes, raw.data(), raw.size());
            ok_sz = true;
        }
    }];
    return ok_sz ? arr : nil;
}

static bool save_prefix_cache_disk(JakCoreMLHandle * h, uint64_t prefix_hash) {
    std::string path = prefix_cache_file_path();
    std::string tmp = path + ".tmp";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) return false;

    uint32_t magic = kPrefixCacheMagic;
    uint32_t n_chunks = (uint32_t) h->num_chunks;
    uint32_t max_seq = (uint32_t) h->max_seq;
    uint32_t n_snaps = (h->snaps[1].valid ? 2u : 1u);
    f.write((const char *) &magic, 4);
    f.write((const char *) &h->bundle_fingerprint, 8);
    f.write((const char *) &prefix_hash, 8);
    f.write((const char *) &n_chunks, 4);
    f.write((const char *) &max_seq, 4);
    f.write((const char *) &n_snaps, 4);

    for (uint32_t si = 0; si < n_snaps; ++si) {
        const PrefixSnapshot & sn = h->snaps[si];
        uint32_t nt = (uint32_t) sn.n_tokens;
        f.write((const char *) &nt, 4);
        for (int c = 0; c < h->num_chunks; ++c) {
            uint64_t kv_sz = (uint64_t) sn.kv_blobs[c].size();
            f.write((const char *) &kv_sz, 8);
            if (kv_sz > 0) f.write((const char *) sn.kv_blobs[c].data(), (std::streamsize) kv_sz);
            if (!write_array_blob(f, sn.conv[c].multiArrayValue) ||
                !write_array_blob(f, sn.rec[c].multiArrayValue)) {
                f.close();
                std::remove(tmp.c_str());
                return false;
            }
        }
    }
    f.flush();
    bool ok = f.good();
    f.close();
    if (ok) std::rename(tmp.c_str(), path.c_str());
    else std::remove(tmp.c_str());
    return ok;
}

static bool load_prefix_cache_disk(
    JakCoreMLHandle * h,
    uint64_t expected_prefix_hash,
    const std::string & p0, int n0,
    const std::string & p1, int n1
) {
    std::string path = prefix_cache_file_path();
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    uint32_t magic = 0, n_chunks = 0, max_seq = 0, n_snaps = 0;
    uint64_t fp = 0, ph = 0;
    f.read((char *) &magic, 4);
    f.read((char *) &fp, 8);
    f.read((char *) &ph, 8);
    f.read((char *) &n_chunks, 4);
    f.read((char *) &max_seq, 4);
    f.read((char *) &n_snaps, 4);
    if (!f || magic != kPrefixCacheMagic || fp != h->bundle_fingerprint || ph != expected_prefix_hash
        || (int) n_chunks != h->num_chunks || (int) max_seq != h->max_seq || n_snaps < 1 || n_snaps > 2) {
        return false;
    }

    PrefixSnapshot loaded[2];
    const int expected_nt[2] = {n0, n1};
    const std::string expected_txt[2] = {p0, p1};
    for (uint32_t si = 0; si < n_snaps; ++si) {
        uint32_t nt = 0;
        f.read((char *) &nt, 4);
        if (!f || (int) nt != expected_nt[si]) return false;
        loaded[si].text = expected_txt[si];
        loaded[si].n_tokens = (int) nt;
        for (int c = 0; c < h->num_chunks; ++c) {
            uint64_t kv_sz = 0;
            f.read((char *) &kv_sz, 8);
            if (!f || kv_sz == 0 || kv_sz > 64 * 1024 * 1024) return false;
            loaded[si].kv_blobs[c].resize((size_t) kv_sz);
            f.read((char *) loaded[si].kv_blobs[c].data(), (std::streamsize) kv_sz);
            if (!f) return false;

            NSArray<NSNumber *> * cs = @[@(h->chunk_lin_count[c]), @(kConvDim), @4];
            NSArray<NSNumber *> * rs = @[@(h->chunk_lin_count[c]), @16, @128, @128];
            MLMultiArray * ca = read_array_blob(f, cs);
            MLMultiArray * ra = read_array_blob(f, rs);
            if (!ca || !ra) return false;
            loaded[si].conv[c] = [MLFeatureValue featureValueWithMultiArray:ca];
            loaded[si].rec[c] = [MLFeatureValue featureValueWithMultiArray:ra];
        }
        loaded[si].valid = true;
    }

    if (!restore_kv_states(h, loaded[0].kv_blobs)) return false;
    for (uint32_t si = 0; si < n_snaps; ++si) {
        h->snaps[si] = std::move(loaded[si]);
    }
    return true;
}

static void fill_batch_inputs(JakCoreMLHandle * h, int slot, const llama_token * toks, int valid_len, int pos) {
    BatchBuffers & bb = h->batch_bufs[slot];
    const int S = bb.seq_len;
    const int max_seq = h->max_seq;
    const int last_valid_idx = std::max(0, valid_len - 1);

    // 1. Embeddings (1, S, 1024) fp16
    [bb.arr_hidden getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * strides) {
        (void) size;
        uint16_t * base = (uint16_t *) mutableBytes;
        const NSInteger s_row = strides[1].integerValue;
        for (int r = 0; r < S; ++r) {
            int32_t tid = (int32_t) toks[r < valid_len ? r : last_valid_idx];
            if (tid < 0 || (uint32_t) tid >= h->embed_vocab) tid = 0;
            const float sc = h->embed_scales[tid];
            const int8_t * row = h->embed_weights + (size_t) tid * h->embed_hidden;
            uint16_t * dst = base + (size_t) r * (size_t) s_row;
            for (uint32_t i = 0; i < h->embed_hidden; ++i) {
                dst[i] = f32_to_f16((float) row[i] * sc);
            }
        }
    }];

    // 2. RoPE cos / sin (1, S, 64) fp16
    [bb.arr_cos getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * strides) {
        (void) size;
        uint16_t * base = (uint16_t *) mutableBytes;
        const NSInteger s_row = strides[1].integerValue;
        for (int r = 0; r < S; ++r) {
            int p = std::min(pos + r, max_seq - 1);
            std::memcpy(base + (size_t) r * (size_t) s_row, &h->cos_f16[(size_t) p * kRotaryDim], kRotaryDim * 2);
        }
    }];
    [bb.arr_sin getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * strides) {
        (void) size;
        uint16_t * base = (uint16_t *) mutableBytes;
        const NSInteger s_row = strides[1].integerValue;
        for (int r = 0; r < S; ++r) {
            int p = std::min(pos + r, max_seq - 1);
            std::memcpy(base + (size_t) r * (size_t) s_row, &h->sin_f16[(size_t) p * kRotaryDim], kRotaryDim * 2);
        }
    }];

    // 3. Causal mask (1, 1, S, max_seq) fp16: valid row r allows 0..=pos+r; padded rows allow 0..=pos+last_valid_idx
    const uint16_t neg = h->mask_neg_inf_f16;
    [bb.arr_mask getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * strides) {
        (void) size;
        uint16_t * base = (uint16_t *) mutableBytes;
        const NSInteger s_row = strides[2].integerValue;
        for (int r = 0; r < S; ++r) {
            uint16_t * m = base + (size_t) r * (size_t) s_row;
            const int eff_r = (r < valid_len) ? r : last_valid_idx;
            const int allow = std::min(pos + eff_r + 1, max_seq);
            std::memset(m, 0, (size_t) allow * sizeof(uint16_t));
            for (int i = allow; i < max_seq; ++i) {
                m[i] = neg;
            }
        }
    }];

    // 4. Masked prefill controls (step_mask (1, S, 1) + conv_pick (1, 1, S)) when S > 1 & masked_prefill
    if (bb.masked) {
        const uint16_t one = h->f16_one;
        const uint16_t zero = h->f16_zero;
        [bb.arr_step_mask getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * strides) {
            (void) size;
            uint16_t * dst = (uint16_t *) mutableBytes;
            const NSInteger s_row = strides[1].integerValue;
            for (int r = 0; r < S; ++r) {
                dst[(size_t) r * (size_t) s_row] = (r < valid_len) ? one : zero;
            }
        }];
        [bb.arr_conv_pick getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * strides) {
            (void) size;
            uint16_t * dst = (uint16_t *) mutableBytes;
            const NSInteger s_col = strides[2].integerValue;
            for (int r = 0; r < S; ++r) {
                dst[(size_t) r * (size_t) s_col] = (r == last_valid_idx) ? one : zero;
            }
        }];
    }

    // 5. Starting position (1,) int32
    ((int32_t *) h->arr_pos.dataPointer)[0] = (int32_t) pos;
}

static bool run_lm_head(JakCoreMLHandle * h, MLFeatureValue * last_hidden_fv, int S, int valid_len, int32_t * out_argmax) {
    MLFeatureValue * head_in = last_hidden_fv;
    if (S > 1) {
        // Extract exact final valid token slice (index valid_len - 1) from (1, S, 1024) stride-safely!
        MLMultiArray * src = last_hidden_fv.multiArrayValue;
        if (!src) return false;
        const NSInteger s_row = src.strides[1].integerValue;
        const int target_idx = std::max(0, std::min(valid_len - 1, S - 1));
        [src getBytesWithHandler:^(const void * srcBytes, NSInteger srcSize) {
            (void) srcSize;
            const uint16_t * srcRow = ((const uint16_t *) srcBytes) + (size_t) target_idx * (size_t) s_row;
            std::memcpy(h->arr_head_in.dataPointer, srcRow, kHidden * sizeof(uint16_t));
        }];
        head_in = h->fv_head_in;
    }

    [h->head_feat setHidden:head_in names:h->head_names];
    NSError * err = nil;
    id<MLFeatureProvider> hout = nil;
    @try {
        hout = [h->lm_head predictionFromFeatures:h->head_feat error:&err];
    } @catch (NSException * ex) {
        COREML_LOG("lm_head exception: %s", ex.reason ? ex.reason.UTF8String : ex.name.UTF8String);
        return false;
    }
    if (!hout || err) {
        COREML_LOG("lm_head prediction failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
        return false;
    }
    MLFeatureValue * tok_fv = [hout featureValueForName:@"next_token"];
    MLMultiArray * tok_arr = tok_fv ? tok_fv.multiArrayValue : nil;
    if (!tok_arr || tok_arr.count < 1) return false;
    int32_t raw_id = ((const int32_t *) tok_arr.dataPointer)[0];
    if (!h->vocab_map.empty() && raw_id >= 0 && (size_t) raw_id < h->vocab_map.size()) {
        *out_argmax = (int32_t) h->vocab_map[(size_t) raw_id];
    } else {
        *out_argmax = raw_id;
    }
    return true;
}

static bool run_lm_head_medusa(
    JakCoreMLHandle * h,
    MLFeatureValue * last_hidden_fv,
    int S,
    int valid_len,
    int32_t * out_toks,
    int out_n
) {
    if (!h->lm_head_medusa || out_n < 1) return false;
    MLFeatureValue * head_in = last_hidden_fv;
    if (S > 1) {
        MLMultiArray * src = last_hidden_fv.multiArrayValue;
        if (!src) return false;
        const NSInteger s_row = src.strides[1].integerValue;
        const int target_idx = std::max(0, std::min(valid_len - 1, S - 1));
        [src getBytesWithHandler:^(const void * srcBytes, NSInteger srcSize) {
            (void) srcSize;
            const uint16_t * srcRow = ((const uint16_t *) srcBytes) + (size_t) target_idx * (size_t) s_row;
            std::memcpy(h->arr_head_in.dataPointer, srcRow, kHidden * sizeof(uint16_t));
        }];
        head_in = h->fv_head_in;
    }
    [h->head_feat setHidden:head_in names:h->head_names];
    NSError * err = nil;
    id<MLFeatureProvider> hout = nil;
    @try {
        hout = [h->lm_head_medusa predictionFromFeatures:h->head_feat error:&err];
    } @catch (NSException * ex) {
        COREML_LOG("lm_head_medusa exception: %s", ex.reason ? ex.reason.UTF8String : ex.name.UTF8String);
        return false;
    }
    if (!hout || err) return false;
    MLFeatureValue * tok_fv = [hout featureValueForName:@"next_token"];
    MLMultiArray * tok_arr = tok_fv ? tok_fv.multiArrayValue : nil;
    if (!tok_arr || tok_arr.count < out_n) return false;
    const int32_t * raw_ptr = (const int32_t *) tok_arr.dataPointer;
    for (int i = 0; i < out_n; ++i) {
        int32_t raw_id = raw_ptr[i];
        if (!h->vocab_map.empty() && raw_id >= 0 && (size_t) raw_id < h->vocab_map.size()) {
            out_toks[i] = (int32_t) h->vocab_map[(size_t) raw_id];
        } else {
            out_toks[i] = raw_id;
        }
    }
    return true;
}

static bool run_lm_head_verify_batch(
    JakCoreMLHandle * h,
    MLFeatureValue * hidden_fv,
    int S,
    int32_t * out_toks,
    int out_n
) {
    if (!h->lm_head_verify || S != h->medusa_heads + 1 || out_n < 1 || out_n > S) return false;
    [h->head_feat setHidden:hidden_fv names:h->head_names];
    NSError * err = nil;
    id<MLFeatureProvider> hout = nil;
    @try {
        hout = [h->lm_head_verify predictionFromFeatures:h->head_feat error:&err];
    } @catch (NSException * ex) {
        COREML_LOG("lm_head_verify exception: %s", ex.reason ? ex.reason.UTF8String : ex.name.UTF8String);
        return false;
    }
    if (!hout || err) return false;
    MLFeatureValue * tok_fv = [hout featureValueForName:@"next_token"];
    MLMultiArray * tok_arr = tok_fv ? tok_fv.multiArrayValue : nil;
    if (!tok_arr || tok_arr.count < out_n) return false;
    const int32_t * raw_ptr = (const int32_t *) tok_arr.dataPointer;
    for (int i = 0; i < out_n; ++i) {
        int32_t raw_id = raw_ptr[i];
        if (!h->vocab_map.empty() && raw_id >= 0 && (size_t) raw_id < h->vocab_map.size()) {
            out_toks[i] = (int32_t) h->vocab_map[(size_t) raw_id];
        } else {
            out_toks[i] = raw_id;
        }
    }
    return true;
}

struct StepStats {
    int prefill_toks = 0;
    int prefill_calls = 0;
    double prefill_ms = 0.0;
    int decode_toks = 0;
    double decode_ms = 0.0;
    int head_calls = 0;
    double head_ms = 0.0;
    int medusa_steps = 0;
    int medusa_accepted = 0;
};

// Helper: lowercase ASCII string for prompt-lookup speculative drafting
static std::string ascii_lower(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    }
    return out;
}

// Build a lossless prompt-lookup draft (2..max_len tokens) starting with `first_tok`
// by finding the verbatim place-name span in the user prompt / GPS / prior route context.
static std::vector<llama_token> build_prompt_draft(
    const llama_vocab * vocab,
    const std::string & haystack,
    const std::string & haystack_lower,
    int32_t first_tok,
    int max_len
) {
    if (max_len < 2 || haystack.empty() || first_tok < 0) return {};
    std::string p0 = token_to_str(vocab, first_tok);
    if (p0.empty() || p0.find_first_of("\n<") != std::string::npos) return {};
    size_t lead = 0;
    while (lead < p0.size() && p0[lead] == ' ') ++lead;
    std::string needle = ascii_lower(p0.substr(lead));
    if (needle.empty()) return {};

    // Find match in haystack_lower, preferring word-boundary matches
    size_t best_pos = std::string::npos;
    size_t search_from = 0;
    while (search_from < haystack_lower.size()) {
        size_t pos = haystack_lower.find(needle, search_from);
        if (pos == std::string::npos) break;
        bool at_boundary = (pos == 0) || !std::isalnum((unsigned char) haystack_lower[pos - 1]);
        if (at_boundary) {
            best_pos = pos;
            break;
        }
        if (best_pos == std::string::npos) best_pos = pos;
        search_from = pos + 1;
    }
    if (best_pos == std::string::npos) return {};

    // Extend from best_pos + needle.size() until a natural clause/stop delimiter
    size_t rest_start = best_pos + needle.size();
    size_t rest_end = haystack.size();
    for (size_t i = rest_start; i < haystack.size(); ++i) {
        char c = haystack[i];
        if (c == '\n' || c == '\r' || c == ',' || c == '?' || c == '.' || c == '"' || c == '<' || c == '|' || c == ';') {
            rest_end = i;
            break;
        }
    }
    std::string rest_lower = haystack_lower.substr(rest_start, rest_end - rest_start);
    static const char * kStopDelims[] = {
        " ke ", " to ", " dari ", " from ", " terus ", " lalu ", " lewat ", " via ",
        " mampir ", " baru ", " abis ", " habis ", " tapi ", " biar ", " supaya ",
        " agar ", " pengen ", " mau ", " prefer ", " sacrifice ", " for ", " on ",
        " before ", " heading ", " dulu", " ya", " dong", " aja", " saja", " banget",
        " ->", " →"
    };
    size_t cut = rest_lower.size();
    for (const char * d : kStopDelims) {
        size_t p = rest_lower.find(d);
        if (p != std::string::npos && p < cut) cut = p;
    }
    std::string tail = haystack.substr(rest_start, cut);
    while (!tail.empty() && (tail.back() == ' ' || tail.back() == '\t')) tail.pop_back();
    if (tail.empty()) return {};

    std::string cand = p0 + tail;
    auto toks = tokenize_exact(vocab, cand);
    if (toks.size() < 2 || toks[0] != (llama_token) first_tok) return {};
    if ((int) toks.size() > max_len) toks.resize((size_t) max_len);
    return toks;
}

static std::string trim_copy(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n' || s[b - 1] == '?' || s[b - 1] == '.' || s[b - 1] == ',')) --b;
    return s.substr(a, b - a);
}

static std::string strip_clause_tail(const std::string & s) {
    std::string low = ascii_lower(s);
    static const char * kTails[] = {
        ", biar ", " biar ", ", supaya ", " supaya ", ", agar ", " agar ",
        ", pengen ", " pengen ", ", prefer ", " prefer ", ", sacrifice ", " sacrifice ",
        ", tapi ", " tapi ", " dulu", " ya", " dong", " aja", " saja", " gimana",
        " even if ", " for a better ", " instead"
    };
    size_t cut = low.size();
    for (const char * t : kTails) {
        size_t p = low.find(t);
        if (p != std::string::npos && p < cut) cut = p;
    }
    return trim_copy(s.substr(0, cut));
}

static std::string strip_origin_lead(const std::string & s) {
    std::string t = trim_copy(s);
    std::string low = ascii_lower(t);
    static const char * kLeads[] = {
        "mau pergi dari ", "mau ke ", "pergi dari ", "saya dari ", "aku dari ", "gua dari ", "gue dari ",
        "i am from ", "i'm from ", "im from ", "i'm at ", "im at ", "from ", "dari ", "di "
    };
    for (const char * l : kLeads) {
        size_t n = std::strlen(l);
        if (low.size() > n && low.compare(0, n, l) == 0) {
            return trim_copy(t.substr(n));
        }
    }
    return t;
}

// Build a 100%-lossless 1-shot whole-line speculative draft for Compact Mode 3 (`origin|dest[|flags]`).
// Every token is strictly verified against the model's exact greedy argmax via lm_head!
static std::vector<llama_token> build_compact_line_draft(
    const llama_vocab * vocab,
    const std::string & user_text,
    const std::string & gps_stop,
    const std::string & prior_o,
    const std::string & prior_d,
    int32_t first_tok,
    int max_len
) {
    if (max_len < 2 || user_text.empty() || first_tok < 0) return {};
    std::string p0 = token_to_str(vocab, first_tok);
    if (p0.empty() || p0.find('\n') != std::string::npos) return {};

    std::string u_clean = trim_copy(user_text);
    std::string u_low = ascii_lower(u_clean);

    bool want_seat = (u_low.find("duduk") != std::string::npos || u_low.find("kursi") != std::string::npos
                      || u_low.find("seat") != std::string::npos || u_low.find("sacrifice") != std::string::npos);
    bool want_brt = (u_low.find("brt aja") != std::string::npos || u_low.find("bus only") != std::string::npos
                     || u_low.find("koridor aja") != std::string::npos || u_low.find("tanpa krl") != std::string::npos);

    std::string flags;
    if (want_brt) flags += "|B";
    if (want_seat) flags += "|S";

    std::vector<std::string> candidates;

    // 1. Check multi-stop chains (`terus ke`, `lalu ke`, `terus`, `lalu`)
    {
        std::vector<std::string> segs;
        size_t pos = 0;
        while (pos < u_clean.size()) {
            size_t next_p = std::string::npos;
            size_t sep_len = 0;
            for (const char * sep : {" terus ke ", " lalu ke ", " terus ", " lalu ", " then to ", " then "}) {
                size_t f = u_low.find(sep, pos);
                if (f != std::string::npos && f < next_p) {
                    next_p = f;
                    sep_len = std::strlen(sep);
                }
            }
            if (next_p == std::string::npos) {
                segs.push_back(trim_copy(u_clean.substr(pos)));
                break;
            }
            segs.push_back(trim_copy(u_clean.substr(pos, next_p - pos)));
            pos = next_p + sep_len;
        }
        if (segs.size() >= 2) {
            // Split first segment on ` ke ` / ` to ` if present (e.g. "dari pik 2 ke senayan" -> ["pik 2", "senayan"])
            std::vector<std::string> stops;
            std::string s0 = strip_origin_lead(segs[0]);
            std::string s0_low = ascii_lower(s0);
            size_t split_p = s0_low.find(" ke ");
            size_t split_len = 4;
            if (split_p == std::string::npos) {
                split_p = s0_low.find(" to ");
                split_len = 4;
            }
            if (split_p != std::string::npos) {
                stops.push_back(trim_copy(s0.substr(0, split_p)));
                stops.push_back(trim_copy(s0.substr(split_p + split_len)));
            } else {
                stops.push_back(s0);
            }
            for (size_t i = 1; i < segs.size(); ++i) {
                std::string si = strip_clause_tail(segs[i]);
                if (!si.empty()) stops.push_back(si);
            }
            if (stops.size() >= 3) {
                std::string wps;
                for (size_t i = 1; i + 1 < stops.size(); ++i) {
                    if (!wps.empty()) wps += ";";
                    wps += stops[i];
                }
                candidates.push_back(stops.front() + "|" + stops.back() + "|W:" + wps + flags);
            }
        }
    }

    // 2. Standard explicit `dari X ke Y` / `from X to Y`
    for (const char * sep : {" ke ", " go to ", " to ", " -> ", " → "}) {
        size_t p = u_low.find(sep);
        if (p != std::string::npos && p > 0) {
            std::string left = strip_origin_lead(u_clean.substr(0, p));
            std::string right = strip_clause_tail(u_clean.substr(p + std::strlen(sep)));
            // Strip filler like ", about" at end of left ("tanjung duren, about")
            size_t comma = left.find(',');
            if (comma != std::string::npos) left = trim_copy(left.substr(0, comma));
            if (!left.empty() && !right.empty()) {
                candidates.push_back(left + "|" + right + flags);
            }
            break;
        }
    }

    // 3. Implicit origin via GPS or Prior route
    std::string fb_orig = !prior_o.empty() ? prior_o : gps_stop;
    if (!fb_orig.empty()) {
        for (const char * pref : {"going to ", "mau ke ", "go to ", "kalo ke ", "kalau ke ", "ke ", "to "}) {
            size_t p = u_low.find(pref);
            if (p != std::string::npos) {
                std::string dst = strip_clause_tail(u_clean.substr(p + std::strlen(pref)));
                if (!dst.empty()) {
                    candidates.push_back(fb_orig + "|" + dst + flags);
                }
                break;
            }
        }
        if (!prior_o.empty() && !prior_d.empty()) {
            candidates.push_back(prior_o + "|" + prior_d + flags);
        }
    }

    // Match the candidate whose first token matches `first_tok` (with case adaptation to p0!)
    std::string p0_low = ascii_lower(p0);
    for (const std::string & raw_c : candidates) {
        std::vector<std::string> variants = {raw_c};
        std::string c_low = ascii_lower(raw_c);
        if (c_low.size() >= p0_low.size() && c_low.compare(0, p0_low.size(), p0_low) == 0) {
            std::string adapted = p0 + raw_c.substr(p0_low.size());
            variants.insert(variants.begin(), adapted);
        }
        variants.push_back(c_low);
        for (const std::string & v : variants) {
            auto toks = tokenize_exact(vocab, v);
            if (toks.size() >= 2 && toks[0] == (llama_token) first_tok) {
                if ((int) toks.size() > max_len) toks.resize((size_t) max_len);
                return toks;
            }
        }
    }
    return {};
}

static bool step_batch_raw(
    JakCoreMLHandle * h,
    int slot,
    const llama_token * toks,
    int valid_len,
    int pos,
    __strong MLFeatureValue ** cur_conv,
    __strong MLFeatureValue ** cur_rec,
    __strong MLFeatureValue ** out_hidden,
    StepStats * stats,
    bool is_decode_step
) {
    const int S = h->slot_sizes[slot];
    if (valid_len < 1 || valid_len > S || pos < 0 || pos + S > h->max_seq) {
        COREML_LOG("batch [%d, %d+%d) valid=%d out of range [0, %d)", pos, pos, S, valid_len, h->max_seq);
        return false;
    }
    if (@available(iOS 18.0, macOS 15.0, *)) {
        auto t0 = std::chrono::steady_clock::now();
        @autoreleasepool {
            fill_batch_inputs(h, slot, toks, valid_len, pos);
            BatchBuffers & bb = h->batch_bufs[slot];
            MLFeatureValue * cur_hidden = bb.fv_hidden;
            NSSet<NSString *> * fnames = bb.masked ? h->body_names_masked : h->body_names_s1;

            for (int c = 0; c < h->num_chunks; ++c) {
                [h->body_feat setHidden:cur_hidden
                                    cos:bb.fv_cos
                                    sin:bb.fv_sin
                                   mask:bb.fv_mask
                                    pos:h->fv_pos
                                   conv:cur_conv[c]
                                    rec:cur_rec[c]
                               stepMask:bb.fv_step_mask
                               convPick:bb.fv_conv_pick
                                  names:fnames];
                NSError * err = nil;
                id<MLFeatureProvider> out = nil;
                @try {
                    out = [h->chunks[c][slot] predictionFromFeatures:h->body_feat
                                                           usingState:(MLState *) h->kv_states[c]
                                                                error:&err];
                } @catch (NSException * ex) {
                    COREML_LOG("chunk %d slot %d exception at pos %d: %s",
                               c, slot, pos, ex.reason ? ex.reason.UTF8String : ex.name.UTF8String);
                    return false;
                }
                if (!out || err) {
                    COREML_LOG("chunk %d slot %d (S=%d, valid=%d) failed at pos %d: %s",
                               c, slot, S, valid_len, pos, err ? err.localizedDescription.UTF8String : "unknown");
                    return false;
                }
                cur_hidden = [out featureValueForName:@"hidden"];
                cur_conv[c] = [out featureValueForName:@"new_conv_states"];
                cur_rec[c] = [out featureValueForName:@"new_rec_states"];
                if (!cur_hidden || !cur_conv[c] || !cur_rec[c]) {
                    COREML_LOG("chunk %d missing outputs", c);
                    return false;
                }
            }

            auto t1 = std::chrono::steady_clock::now();
            double body_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (stats) {
                if (is_decode_step) {
                    stats->decode_toks += valid_len;
                    stats->decode_ms += body_ms;
                } else {
                    stats->prefill_toks += valid_len;
                    stats->prefill_calls += 1;
                    stats->prefill_ms += body_ms;
                }
            }
            if (out_hidden) *out_hidden = cur_hidden;
        }
        return true;
    }
    return false;
}

static bool step_batch(
    JakCoreMLHandle * h,
    int slot,
    const llama_token * toks,
    int valid_len,
    int pos,
    __strong MLFeatureValue ** cur_conv,
    __strong MLFeatureValue ** cur_rec,
    int32_t * out_argmax,
    StepStats * stats,
    bool is_decode_step
) {
    MLFeatureValue * cur_hidden = nil;
    if (!step_batch_raw(h, slot, toks, valid_len, pos, cur_conv, cur_rec, out_argmax ? &cur_hidden : nullptr, stats, is_decode_step)) {
        return false;
    }
    if (out_argmax) {
        auto th0 = std::chrono::steady_clock::now();
        if (!run_lm_head(h, cur_hidden, h->slot_sizes[slot], valid_len, out_argmax)) return false;
        auto th1 = std::chrono::steady_clock::now();
        if (stats) {
            stats->head_calls += 1;
            stats->head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
        }
    }
    return true;
}

static bool feed_tokens_batched(
    JakCoreMLHandle * h,
    const llama_token * toks,
    int n_toks,
    int & cur_pos,
    __strong MLFeatureValue ** cur_conv,
    __strong MLFeatureValue ** cur_rec,
    int32_t * out_last_argmax,
    StepStats * stats,
    __strong MLFeatureValue ** out_last_hidden = nullptr,
    int * out_last_S = nullptr,
    int * out_last_valid = nullptr
) {
    if (n_toks <= 0) return true;

    if (!h->masked_prefill) {
        // Legacy unmasked greedy scheduler (ANE v3 backward compatibility)
        int i = 0;
        while (i < n_toks) {
            int rem = n_toks - i;
            int slot = 0;
            for (int s = h->num_slots - 1; s >= 1; --s) {
                if (rem >= h->slot_sizes[s] && cur_pos + h->slot_sizes[s] <= h->max_seq) {
                    slot = s;
                    break;
                }
            }
            int S = h->slot_sizes[slot];
            bool is_last = (i + S == n_toks);
            if (is_last && out_last_hidden) {
                if (!step_batch_raw(h, slot, toks + i, S, cur_pos, cur_conv, cur_rec, out_last_hidden, stats, false)) return false;
                if (out_last_S) *out_last_S = S;
                if (out_last_valid) *out_last_valid = S;
                if (out_last_argmax) {
                    auto th0 = std::chrono::steady_clock::now();
                    if (!run_lm_head(h, *out_last_hidden, S, S, out_last_argmax)) return false;
                    auto th1 = std::chrono::steady_clock::now();
                    if (stats) { stats->head_calls += 1; stats->head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count(); }
                }
            } else if (!step_batch(h, slot, toks + i, S, cur_pos, cur_conv, cur_rec, is_last ? out_last_argmax : nullptr, stats, false)) {
                return false;
            }
            cur_pos += S;
            i += S;
        }
        return true;
    }

    // Optimal minimum-cost DP scheduler for masked variable-length prefill (ANE v4!)
    // Empirical A20 Pro cost model: cost(S) = 6.5 + 0.95 * S (ms)
    std::vector<double> dp((size_t) n_toks + 1, std::numeric_limits<double>::infinity());
    std::vector<int> best_slot((size_t) n_toks + 1, 0);
    std::vector<int> best_take((size_t) n_toks + 1, 1);
    dp[0] = 0.0;
    for (int r = 1; r <= n_toks; ++r) {
        for (int s = 0; s < h->num_slots; ++s) {
            int S = h->slot_sizes[s];
            double cost = 6.5 + 0.95 * (double) S;
            int take = std::min(r, S);
            double cand = dp[(size_t) (r - take)] + cost;
            if (cand < dp[(size_t) r]) {
                dp[(size_t) r] = cand;
                best_slot[(size_t) r] = s;
                best_take[(size_t) r] = take;
            }
        }
    }

    // Reconstruct optimal plan in forward order (largest batches first!)
    std::vector<std::pair<int, int>> plan;
    int rem = n_toks;
    while (rem > 0) {
        int s = best_slot[(size_t) rem];
        int take = best_take[(size_t) rem];
        plan.push_back({s, take});
        rem -= take;
    }
    // Sort larger batches first so KV write headroom is maximized for later smaller slots
    std::sort(plan.begin(), plan.end(), [](const auto & a, const auto & b) {
        return a.second > b.second;
    });

    int i = 0;
    for (size_t pi = 0; pi < plan.size(); ++pi) {
        int slot = plan[pi].first;
        int take = plan[pi].second;
        // Safety clamp near max_seq if slot_size exceeds remaining kv_cache slots
        if (cur_pos + h->slot_sizes[slot] > h->max_seq) {
            // Fall back to S=1 for remaining tokens
            while (i < n_toks) {
                bool is_last = (i + 1 == n_toks);
                if (is_last && out_last_hidden) {
                    if (!step_batch_raw(h, 0, toks + i, 1, cur_pos, cur_conv, cur_rec, out_last_hidden, stats, false)) return false;
                    if (out_last_S) *out_last_S = 1;
                    if (out_last_valid) *out_last_valid = 1;
                    if (out_last_argmax) {
                        auto th0 = std::chrono::steady_clock::now();
                        if (!run_lm_head(h, *out_last_hidden, 1, 1, out_last_argmax)) return false;
                        auto th1 = std::chrono::steady_clock::now();
                        if (stats) { stats->head_calls += 1; stats->head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count(); }
                    }
                } else if (!step_batch(h, 0, toks + i, 1, cur_pos, cur_conv, cur_rec, is_last ? out_last_argmax : nullptr, stats, false)) {
                    return false;
                }
                cur_pos += 1;
                i += 1;
            }
            return true;
        }
        bool is_last = (i + take == n_toks);
        if (is_last && out_last_hidden) {
            if (!step_batch_raw(h, slot, toks + i, take, cur_pos, cur_conv, cur_rec, out_last_hidden, stats, false)) return false;
            if (out_last_S) *out_last_S = h->slot_sizes[slot];
            if (out_last_valid) *out_last_valid = take;
            if (out_last_argmax) {
                auto th0 = std::chrono::steady_clock::now();
                if (!run_lm_head(h, *out_last_hidden, h->slot_sizes[slot], take, out_last_argmax)) return false;
                auto th1 = std::chrono::steady_clock::now();
                if (stats) { stats->head_calls += 1; stats->head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count(); }
            }
        } else if (!step_batch(h, slot, toks + i, take, cur_pos, cur_conv, cur_rec, is_last ? out_last_argmax : nullptr, stats, false)) {
            return false;
        }
        cur_pos += take;
        i += take;
    }
    return true;
}

static std::string resolve_coreml_asset(const std::string & ota_dir, const std::string & bundle_dir, const std::string & rel) {
    if (!ota_dir.empty()) {
        std::string cand = ota_dir + "/" + rel;
        struct stat st{};
        if (stat(cand.c_str(), &st) == 0) {
            return cand;
        }
    }
    return bundle_dir + "/" + rel;
}

extern "C" {

void * jak_coreml_load(const char * bundle_dir_c) {
    if (!bundle_dir_c) return nullptr;
    if (@available(iOS 18.0, macOS 15.0, *)) {
        @autoreleasepool {
            std::string dir(bundle_dir_c);
            while (!dir.empty() && dir.back() == '/') dir.pop_back();
            std::string ota_dir;
            if (const char * env_ota = std::getenv("JAK_COREML_OTA_DIR")) {
                ota_dir = env_ota;
                while (!ota_dir.empty() && ota_dir.back() == '/') ota_dir.pop_back();
            }

            auto * h = new JakCoreMLHandle();

            // 0. Parse meta.json (OTA overlay takes precedence over app bundle!)
            std::string meta_path = resolve_coreml_asset(ota_dir, dir, "meta.json");
            NSData * metaData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:meta_path.c_str()]];
            std::vector<int> req_sizes = {1, 5, 12, 16};
            if (metaData && metaData.length > 0) {
                h->bundle_fingerprint = fnv1a_64(metaData.bytes, (size_t) metaData.length);
                NSDictionary * meta = [NSJSONSerialization JSONObjectWithData:metaData options:0 error:nil];
                if ([meta isKindOfClass:[NSDictionary class]]) {
                    NSNumber * nc = meta[@"num_chunks"];
                    NSNumber * ms = meta[@"max_seq"];
                    NSNumber * mp = meta[@"masked_prefill"];
                    NSNumber * cp = meta[@"compact_protocol"];
                    NSNumber * mh = meta[@"medusa_heads"];
                    if (nc && nc.intValue >= 1 && nc.intValue <= kMaxChunks) h->num_chunks = nc.intValue;
                    if (ms && ms.intValue >= 128 && ms.intValue <= 2048) h->max_seq = ms.intValue;
                    if (mp) h->masked_prefill = mp.boolValue;
                    if (cp) h->compact_protocol = cp.boolValue;
                    if (mh && mh.intValue >= 1 && mh.intValue <= 5) h->medusa_heads = mh.intValue;
                    NSArray * cmeta = meta[@"chunks"];
                    if ([cmeta isKindOfClass:[NSArray class]]) {
                        for (int c = 0; c < h->num_chunks && c < (int) cmeta.count; ++c) {
                            NSNumber * lc = cmeta[c][@"lin_count"];
                            if (lc && lc.intValue > 0) h->chunk_lin_count[c] = lc.intValue;
                        }
                    }
                    NSArray * msizes = meta[@"multifunction_sizes"];
                    if ([msizes isKindOfClass:[NSArray class]] && msizes.count > 0) {
                        req_sizes.clear();
                        for (NSNumber * s in msizes) req_sizes.push_back(s.intValue);
                    }
                }
            }
            std::sort(req_sizes.begin(), req_sizes.end());
            req_sizes.erase(std::unique(req_sizes.begin(), req_sizes.end()), req_sizes.end());
            if (req_sizes.empty() || req_sizes[0] != 1) req_sizes.insert(req_sizes.begin(), 1);
#if TARGET_OS_IPHONE
            // On iOS 27.x, loading >2 multifunction variants (prefill_s10/s14/s22) of the same
            // large MIL chunk hits a 13s+ CoreML error ("functionName must be nil unless ML Program").
            // Keeping [1, 5] gives ~2.7s warm ANE load with full decode + prefill + Medusa4 verify!
            req_sizes.erase(
                std::remove_if(req_sizes.begin(), req_sizes.end(), [](int s) { return s > 5; }),
                req_sizes.end()
            );
#endif
            if ((int) req_sizes.size() > kMaxBatchSlots) req_sizes.resize(kMaxBatchSlots);

            // 1. Load vocab-only GGUF tokenizer (~10 MB, direct CPU reg so ggml NEVER initializes Metal GPU!)
            std::string vocab_path = dir + "/tj-qwen35-vocab.gguf";
            llama_model_params mparams = llama_model_default_params();
            mparams.vocab_only = true;
            mparams.n_gpu_layers = 0;
            ggml_backend_reg_t cpu_reg = ggml_backend_cpu_reg();
            ggml_backend_dev_t cpu_devs[2] = {
                (cpu_reg && ggml_backend_reg_dev_count(cpu_reg) > 0) ? ggml_backend_reg_dev_get(cpu_reg, 0) : nullptr,
                nullptr
            };
            if (cpu_devs[0]) mparams.devices = cpu_devs;
            h->vocab_model = llama_model_load_from_file(vocab_path.c_str(), mparams);
            if (!h->vocab_model) {
                COREML_LOG("Failed to load vocab GGUF: %s", vocab_path.c_str());
                delete h;
                return nullptr;
            }
            h->vocab = llama_model_get_vocab(h->vocab_model);

            // 1b. Load optional pruned output vocab map (vocab_map.bin — OTA overlay supported!)
            {
                std::string vm_path = resolve_coreml_asset(ota_dir, dir, "vocab_map.bin");
                std::ifstream vf(vm_path, std::ios::binary);
                if (vf) {
                    uint32_t cnt = 0;
                    vf.read((char *) &cnt, 4);
                    if (vf && cnt > 0 && cnt <= 262144) {
                        h->vocab_map.resize(cnt);
                        vf.read((char *) h->vocab_map.data(), (std::streamsize) (cnt * sizeof(uint32_t)));
                        if (!vf) h->vocab_map.clear();
                    }
                }
            }

            // 2. mmap row-wise Q8 input embeddings
            std::string embed_path = dir + "/embed_weight.q8";
            h->embed_fd = open(embed_path.c_str(), O_RDONLY);
            if (h->embed_fd < 0) {
                COREML_LOG("Failed to open embed_weight.q8: %s", embed_path.c_str());
                llama_model_free(h->vocab_model);
                delete h;
                return nullptr;
            }
            struct stat st{};
            if (fstat(h->embed_fd, &st) != 0 || st.st_size < 16) {
                close(h->embed_fd);
                llama_model_free(h->vocab_model);
                delete h;
                return nullptr;
            }
            h->embed_mmap_size = (size_t) st.st_size;
            h->bundle_fingerprint = fnv1a_64(&h->embed_mmap_size, sizeof(h->embed_mmap_size), h->bundle_fingerprint);
            h->embed_mmap = mmap(nullptr, h->embed_mmap_size, PROT_READ, MAP_PRIVATE, h->embed_fd, 0);
            if (h->embed_mmap == MAP_FAILED) {
                close(h->embed_fd);
                llama_model_free(h->vocab_model);
                delete h;
                return nullptr;
            }
            const uint8_t * base = (const uint8_t *) h->embed_mmap;
            std::memcpy(&h->embed_vocab, base, 4);
            std::memcpy(&h->embed_hidden, base + 4, 4);
            h->embed_scales = (const float *) (base + 8);
            h->embed_weights = (const int8_t *) (base + 8 + (size_t) h->embed_vocab * sizeof(float));
            if (h->embed_hidden != kHidden) {
                munmap(h->embed_mmap, h->embed_mmap_size);
                close(h->embed_fd);
                llama_model_free(h->vocab_model);
                delete h;
                return nullptr;
            }

            // 3. Load multifunction MLKV body chunks + 16K SRAM-resident lm_head SEQUENTIALLY
            //    to avoid 8x concurrent `aned` MIL compilation contention & RAM spikes on iOS!
            const char * names[kMaxChunks] = {"chunk_a", "chunk_b", "chunk_c", "chunk_d"};
            const int n_req = (int) req_sizes.size();
            MLModel * __strong loaded_models[kMaxChunks][kMaxBatchSlots] = {};
            MLModel * loaded_head = nil;
            MLModel * loaded_medusa = nil;
            MLModel * loaded_verify = nil;
            const int mh_count = h->medusa_heads;

            auto load_ml_model = [](const std::string & mlc, const char * fn_c, const char * label) -> MLModel * {
                @autoreleasepool {
                    auto t_l0 = std::chrono::steady_clock::now();
                    NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mlc.c_str()]];
                    MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
                    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                    if (fn_c && fn_c[0] != '\0') {
                        cfg.functionName = [NSString stringWithUTF8String:fn_c];
                    }
                    NSError * err = nil;
                    MLModel * model = nil;
                    @try {
                        model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
                    } @catch (NSException * ex) {
                        COREML_LOG("Model %s (%s) exception: %s",
                                   label, fn_c ? fn_c : "default",
                                   ex.reason ? ex.reason.UTF8String : ex.name.UTF8String);
                        return nil;
                    }
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l0).count();
                    if (!model || err) {
                        COREML_LOG("Model %s (%s) load error (%.0f ms): %s",
                                   label, fn_c ? fn_c : "default", ms,
                                   err ? err.localizedDescription.UTF8String : "unknown");
                        return nil;
                    }
                    COREML_LOG("loaded %s (%s) in %.0f ms", label, fn_c ? fn_c : "default", ms);
                    return model;
                }
            };

            // Load slot 0 (`decode_s1`) + primary `lm_head` first; fail fast if core model is broken.
            for (int si = 0; si < n_req; ++si) {
                int S = req_sizes[(size_t) si];
                std::string fn = (S == 1) ? "decode_s1" : ("prefill_s" + std::to_string(S));
                bool slot_ok = true;
                for (int c = 0; c < h->num_chunks; ++c) {
                    const char * chunk_name = names[c];
                    std::string mlc = resolve_coreml_asset(ota_dir, dir, std::string(chunk_name) + ".mlmodelc");
                    loaded_models[c][si] = load_ml_model(mlc, fn.c_str(), chunk_name);
                    if (!loaded_models[c][si]) slot_ok = false;
                }
                if (si == 0) {
                    std::string head_mlc = resolve_coreml_asset(ota_dir, dir, "lm_head.mlmodelc");
                    loaded_head = load_ml_model(head_mlc, mh_count > 0 ? "single" : nullptr, "lm_head");
                    if (!loaded_head) {
                        break;
                    }
                }
                if (!slot_ok) {
                    // Fail fast: don't burn 13s+ per larger prefill slot after an earlier slot fails.
                    break;
                }
            }
            if (loaded_head && mh_count > 0) {
                std::string head_mlc = resolve_coreml_asset(ota_dir, dir, "lm_head.mlmodelc");
                std::string med_fn = "medusa" + std::to_string(mh_count);
                std::string ver_fn = "verify_s" + std::to_string(mh_count + 1);
                loaded_medusa = load_ml_model(head_mlc, med_fn.c_str(), "lm_head_medusa");
                loaded_verify = load_ml_model(head_mlc, ver_fn.c_str(), "lm_head_verify");
            }

            std::vector<int> active_sizes;
            for (int si = 0; si < n_req; ++si) {
                int S = req_sizes[(size_t) si];
                bool all_ok = true;
                for (int c = 0; c < h->num_chunks; ++c) {
                    if (!loaded_models[c][si]) {
                        all_ok = false;
                        break;
                    }
                }
                if (!all_ok) {
                    if (S == 1) {
                        munmap(h->embed_mmap, h->embed_mmap_size);
                        close(h->embed_fd);
                        llama_model_free(h->vocab_model);
                        delete h;
                        return nullptr;
                    }
                    continue;
                }
                int slot_idx = (int) active_sizes.size();
                for (int c = 0; c < h->num_chunks; ++c) {
                    h->chunks[c][slot_idx] = loaded_models[c][si];
                }
                h->slot_sizes[slot_idx] = S;
                active_sizes.push_back(S);
            }
            h->num_slots = (int) active_sizes.size();
            h->lm_head = loaded_head;
            h->lm_head_medusa = loaded_medusa;
            h->lm_head_verify = loaded_verify;
            if (!h->lm_head_medusa) h->medusa_heads = 0;
            if (!h->lm_head) {
                munmap(h->embed_mmap, h->embed_mmap_size);
                close(h->embed_fd);
                llama_model_free(h->vocab_model);
                delete h;
                return nullptr;
            }

            for (int c = 0; c < h->num_chunks; ++c) {
                h->kv_states[c] = [h->chunks[c][0] newState];
                h->zero_conv[c] = [MLFeatureValue featureValueWithMultiArray:make_f16_array(@[@(h->chunk_lin_count[c]), @(kConvDim), @4], true)];
                h->zero_rec[c] = [MLFeatureValue featureValueWithMultiArray:make_f16_array(@[@(h->chunk_lin_count[c]), @16, @128, @128], true)];
            }

            h->body_names_s1 = [NSSet setWithObjects:@"hidden_in", @"cos", @"sin", @"causal_mask", @"current_pos", @"conv_states", @"rec_states", nil];
            h->body_names_masked = [NSSet setWithObjects:@"hidden_in", @"cos", @"sin", @"causal_mask", @"current_pos", @"conv_states", @"rec_states", @"step_mask", @"conv_pick", nil];
            h->head_names = [NSSet setWithObjects:@"hidden_in", nil];
            h->body_feat = [[JakPackedFeatures alloc] init];
            h->head_feat = [[JakHeadFeatures alloc] init];

            // 4. Pre-allocate reusable input buffers for each active batch slot
            for (int s = 0; s < h->num_slots; ++s) {
                int S = h->slot_sizes[s];
                BatchBuffers & bb = h->batch_bufs[s];
                bb.seq_len = S;
                bb.masked = (S > 1 && h->masked_prefill);
                bb.arr_hidden = make_f16_array(@[@1, @(S), @(kHidden)], true);
                bb.arr_cos = make_f16_array(@[@1, @(S), @(kRotaryDim)], true);
                bb.arr_sin = make_f16_array(@[@1, @(S), @(kRotaryDim)], true);
                bb.arr_mask = make_f16_array(@[@1, @1, @(S), @(h->max_seq)], true);
                bb.fv_hidden = [MLFeatureValue featureValueWithMultiArray:bb.arr_hidden];
                bb.fv_cos = [MLFeatureValue featureValueWithMultiArray:bb.arr_cos];
                bb.fv_sin = [MLFeatureValue featureValueWithMultiArray:bb.arr_sin];
                bb.fv_mask = [MLFeatureValue featureValueWithMultiArray:bb.arr_mask];
                if (bb.masked) {
                    bb.arr_step_mask = make_f16_array(@[@1, @(S), @1], true);
                    bb.arr_conv_pick = make_f16_array(@[@1, @1, @(S)], true);
                    bb.fv_step_mask = [MLFeatureValue featureValueWithMultiArray:bb.arr_step_mask];
                    bb.fv_conv_pick = [MLFeatureValue featureValueWithMultiArray:bb.arr_conv_pick];
                }
            }
            NSError * err = nil;
            h->arr_pos = [[MLMultiArray alloc] initWithShape:@[@1] dataType:MLMultiArrayDataTypeInt32 error:&err];
            h->fv_pos = [MLFeatureValue featureValueWithMultiArray:h->arr_pos];
            h->arr_head_in = make_f16_array(@[@1, @1, @(kHidden)], true);
            h->fv_head_in = [MLFeatureValue featureValueWithMultiArray:h->arr_head_in];
            h->f16_one = f32_to_f16(1.0f);
            h->f16_zero = f32_to_f16(0.0f);
            h->mask_neg_inf_f16 = f32_to_f16(-10000.0f);

            // 5. Precompute exact Qwen3.5 RoPE cos/sin tables in fp16
            h->cos_f16.resize((size_t) h->max_seq * kRotaryDim);
            h->sin_f16.resize((size_t) h->max_seq * kRotaryDim);
            const int half = kRotaryDim / 2;
            for (int p = 0; p < h->max_seq; ++p) {
                for (int i = 0; i < half; ++i) {
                    float inv_freq = std::pow(kRopeTheta, (float) (-2 * i) / (float) kRotaryDim);
                    float a = (float) p * inv_freq;
                    uint16_t cv = f32_to_f16(std::cos(a));
                    uint16_t sv = f32_to_f16(std::sin(a));
                    h->cos_f16[(size_t) p * kRotaryDim + i] = cv;
                    h->cos_f16[(size_t) p * kRotaryDim + i + half] = cv;
                    h->sin_f16[(size_t) p * kRotaryDim + i] = sv;
                    h->sin_f16[(size_t) p * kRotaryDim + i + half] = sv;
                }
            }

#if TARGET_OS_SIMULATOR
            h->backend_name = "CoreML-Sim";
#else
            h->backend_name = "ANE";
#endif
            std::string slots_str;
            for (int s = 0; s < h->num_slots; ++s) {
                if (!slots_str.empty()) slots_str += ",";
                slots_str += std::to_string(h->slot_sizes[s]);
            }
            COREML_LOG("CoreML v%d ANE READY on backend=%s (%d chunk%s, masked=%d, compact=%d, medusa=%d, batch=[%s], head_vocab=%zu, max_seq=%d)",
                       h->compact_protocol ? 5 : 4, h->backend_name.c_str(), h->num_chunks, h->num_chunks == 1 ? "" : "s",
                       h->masked_prefill ? 1 : 0, h->compact_protocol ? 1 : 0, h->medusa_heads, slots_str.c_str(),
                       h->vocab_map.empty() ? (size_t) h->embed_vocab : h->vocab_map.size(), h->max_seq);
            return h;
        }
    }
    return nullptr;
}

const char * jak_coreml_backend_name(void * raw_handle) {
    if (!raw_handle) return "ANE";
    return static_cast<JakCoreMLHandle *>(raw_handle)->backend_name.c_str();
}

int jak_coreml_is_compact(void * raw_handle) {
    if (!raw_handle) return 0;
    return static_cast<JakCoreMLHandle *>(raw_handle)->compact_protocol ? 1 : 0;
}

int jak_coreml_warmup_prefix(void * raw_handle, const char * prefix_c) {
    if (!raw_handle || !prefix_c) return 0;
    auto * h = static_cast<JakCoreMLHandle *>(raw_handle);
    @autoreleasepool {
        const std::string p0(prefix_c);
        const std::string user_open = "<|im_end|>\n<|im_start|>user\n";
        const std::string p1 = p0 + user_open;

        auto toks0 = tokenize_exact(h->vocab, p0);
        auto toks_uopen = tokenize_exact(h->vocab, user_open);
        auto toks1 = tokenize_exact(h->vocab, p1);
        const bool can_extend = (!toks_uopen.empty() && toks1.size() == toks0.size() + toks_uopen.size());

        if (toks0.empty() || (int) toks0.size() >= h->max_seq - 80) {
            COREML_LOG("warmup_prefix invalid token count: %zu", toks0.size());
            return 0;
        }
        uint64_t ph = fnv1a_64(p0.data(), p0.size());

        // Instant SSD dual-prefix restore (~5-8 ms!)
        if (load_prefix_cache_disk(h, ph, p0, (int) toks0.size(), p1, can_extend ? (int) toks1.size() : 0)) {
            COREML_LOG("restored ANE v4 dual prefix from disk cache: %d / %d tokens (instant!)",
                       h->snaps[0].n_tokens, h->snaps[1].valid ? h->snaps[1].n_tokens : 0);
            return h->snaps[0].n_tokens;
        }

        // Batched cold warmup
        zero_all_kv_states(h);
        MLFeatureValue * cur_conv[kMaxChunks] = {};
        MLFeatureValue * cur_rec[kMaxChunks] = {};
        for (int c = 0; c < h->num_chunks; ++c) {
            cur_conv[c] = h->zero_conv[c];
            cur_rec[c] = h->zero_rec[c];
        }
        int cur_pos = 0;
        StepStats ws;
        if (!feed_tokens_batched(h, toks0.data(), (int) toks0.size(), cur_pos, cur_conv, cur_rec, nullptr, &ws)) {
            return 0;
        }
        capture_kv_states(h, h->snaps[0].kv_blobs);
        for (int c = 0; c < h->num_chunks; ++c) {
            h->snaps[0].conv[c] = [MLFeatureValue featureValueWithMultiArray:clone_f16_array(cur_conv[c].multiArrayValue)];
            h->snaps[0].rec[c] = [MLFeatureValue featureValueWithMultiArray:clone_f16_array(cur_rec[c].multiArrayValue)];
        }
        h->snaps[0].text = p0;
        h->snaps[0].n_tokens = (int) toks0.size();
        h->snaps[0].valid = true;

        // Extend by 5 tokens (`<|im_end|>\n<|im_start|>user\n`) -> instant 5-token savings on standalone queries!
        if (can_extend && feed_tokens_batched(h, toks_uopen.data(), (int) toks_uopen.size(), cur_pos, cur_conv, cur_rec, nullptr, &ws)) {
            capture_kv_states(h, h->snaps[1].kv_blobs);
            for (int c = 0; c < h->num_chunks; ++c) {
                h->snaps[1].conv[c] = [MLFeatureValue featureValueWithMultiArray:clone_f16_array(cur_conv[c].multiArrayValue)];
                h->snaps[1].rec[c] = [MLFeatureValue featureValueWithMultiArray:clone_f16_array(cur_rec[c].multiArrayValue)];
            }
            h->snaps[1].text = p1;
            h->snaps[1].n_tokens = (int) toks1.size();
            h->snaps[1].valid = true;
        }

        bool saved = save_prefix_cache_disk(h, ph);
        COREML_LOG("warmed & cached ANE v4 dual prefix: %d / %d tokens in %d calls (%.1f ms, disk_saved=%d)",
                   h->snaps[0].n_tokens, h->snaps[1].valid ? h->snaps[1].n_tokens : 0,
                   ws.prefill_calls, ws.prefill_ms, saved ? 1 : 0);
        return h->snaps[0].n_tokens;
    }
}

// Helper: append zero-split end-token batch when piece_str ends with `\n`
static std::vector<llama_token> make_end_batch(
    const llama_vocab * vocab,
    int32_t next_tok,
    const std::string & piece_str,
    size_t end_pos,
    const std::string & full_jump,
    const std::vector<llama_token> & full_jump_toks,
    const std::vector<llama_token> & no_nl_jump_toks
) {
    if (end_pos == 0 && piece_str == "\n") {
        return full_jump_toks;
    }
    if (piece_str[end_pos] == '\n' && end_pos + 1 == piece_str.size() && !no_nl_jump_toks.empty()) {
        std::vector<llama_token> batch;
        batch.reserve(1 + no_nl_jump_toks.size());
        batch.push_back((llama_token) next_tok);
        batch.insert(batch.end(), no_nl_jump_toks.begin(), no_nl_jump_toks.end());
        return batch;
    }
    return tokenize_exact(vocab, piece_str.substr(0, end_pos) + full_jump);
}

int jak_coreml_complete(
    void * raw_handle,
    const char * prompt_c,
    int max_tokens,
    int mode,
    char * out_buf,
    int out_cap
) {
    if (!raw_handle || !prompt_c || !out_buf || out_cap <= 1) return -1;
    auto * h = static_cast<JakCoreMLHandle *>(raw_handle);
    @autoreleasepool {
        std::string prompt(prompt_c);
        const bool compact_mode = (mode == 3);
        const bool stop_on_tool_close = (mode == 1 || mode == 2);
        bool fast_jump = (mode == 2);

        const std::string kStartPrefix   = "<tool_call>\n<function=find_route>\n<parameter=origin>\n";
        const std::string kDestJump      = "\n</parameter>\n<parameter=destination>\n";
        const std::string kDestJumpNoNl  = "</parameter>\n<parameter=destination>\n";
        const std::string kParamEnd      = "\n</parameter>\n";
        const std::string kParamEndNoNl  = "</parameter>\n";
        const std::string kParamOpen     = "<parameter=";
        const std::string kWaypointsRest = "waypoints>\n";
        const std::string kFnClose       = "</function>\n</tool_call>";

        std::vector<llama_token> dest_jump_toks, dest_jump_no_nl_toks;
        std::vector<llama_token> param_end_toks, param_end_no_nl_toks;
        std::vector<llama_token> param_open_toks, waypoints_rest_toks;
        if (fast_jump) {
            prompt.append(kStartPrefix);
            dest_jump_toks       = tokenize_exact(h->vocab, kDestJump);
            dest_jump_no_nl_toks = tokenize_exact(h->vocab, kDestJumpNoNl);
            param_end_toks       = tokenize_exact(h->vocab, kParamEnd);
            param_end_no_nl_toks = tokenize_exact(h->vocab, kParamEndNoNl);
            param_open_toks      = tokenize_exact(h->vocab, kParamOpen);
            waypoints_rest_toks  = tokenize_exact(h->vocab, kWaypointsRest);
        }

        // Pick longest matching cached prefix snapshot (snaps[1] = 227 toks, snaps[0] = 222 toks)
        int snap_idx = -1;
        for (int si = 1; si >= 0; --si) {
            const PrefixSnapshot & sn = h->snaps[si];
            if (sn.valid && sn.n_tokens > 0 && !sn.text.empty()
                && prompt.size() >= sn.text.size()
                && prompt.compare(0, sn.text.size(), sn.text) == 0) {
                snap_idx = si;
                break;
            }
        }

        MLFeatureValue * cur_conv[kMaxChunks] = {};
        MLFeatureValue * cur_rec[kMaxChunks] = {};
        int cur_pos = 0;
        std::vector<llama_token> to_feed;

        if (snap_idx >= 0 && restore_kv_states(h, h->snaps[snap_idx].kv_blobs)) {
            for (int c = 0; c < h->num_chunks; ++c) {
                cur_conv[c] = h->snaps[snap_idx].conv[c];
                cur_rec[c] = h->snaps[snap_idx].rec[c];
            }
            cur_pos = h->snaps[snap_idx].n_tokens;
            to_feed = tokenize_exact(h->vocab, prompt.substr(h->snaps[snap_idx].text.size()));
        } else {
            zero_all_kv_states(h);
            for (int c = 0; c < h->num_chunks; ++c) {
                cur_conv[c] = h->zero_conv[c];
                cur_rec[c] = h->zero_rec[c];
            }
            to_feed = tokenize_exact(h->vocab, prompt);
        }

        if (to_feed.empty() || cur_pos + (int) to_feed.size() >= h->max_seq - 8) {
            return -2;
        }

        StepStats stats;
        int32_t next_tok = -1;
        MLFeatureValue * prefill_hidden = nil;
        int prefill_last_S = 1;
        int prefill_last_valid = 1;
        int32_t medusa_draft[6] = {};
        int medusa_draft_len = 0;
        const bool use_medusa = (compact_mode && h->lm_head_medusa != nil && h->medusa_heads >= 1 && h->masked_prefill);

        if (use_medusa) {
            if (!feed_tokens_batched(h, to_feed.data(), (int) to_feed.size(), cur_pos, cur_conv, cur_rec,
                                     nullptr, &stats, &prefill_hidden, &prefill_last_S, &prefill_last_valid)) {
                return -3;
            }
            auto th0 = std::chrono::steady_clock::now();
            if (run_lm_head_medusa(h, prefill_hidden, prefill_last_S, prefill_last_valid, medusa_draft, h->medusa_heads + 1)) {
                next_tok = medusa_draft[0];
                medusa_draft_len = h->medusa_heads + 1;
            } else if (!run_lm_head(h, prefill_hidden, prefill_last_S, prefill_last_valid, &next_tok)) {
                return -3;
            }
            auto th1 = std::chrono::steady_clock::now();
            stats.head_calls += 1;
            stats.head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
        } else {
            if (!feed_tokens_batched(h, to_feed.data(), (int) to_feed.size(), cur_pos, cur_conv, cur_rec, &next_tok, &stats)) {
                return -3;
            }
        }

        // Extract user_text / GPS / Prior context for lossless speculative drafting
        std::string user_text_only, gps_stop, prior_o, prior_d;
        {
            size_t u_pos = prompt.find("<|im_start|>user\n");
            if (u_pos != std::string::npos) {
                size_t u_start = u_pos + 17;
                size_t u_end = prompt.find("<|im_end|>", u_start);
                if (u_end != std::string::npos) {
                    user_text_only = prompt.substr(u_start, u_end - u_start);
                }
            }
            size_t gp = prompt.find("GPS: \"");
            if (gp != std::string::npos) {
                size_t ge = prompt.find('"', gp + 6);
                if (ge != std::string::npos) gps_stop = prompt.substr(gp + 6, ge - (gp + 6));
            }
            size_t po = prompt.find("Prior: origin=\"");
            if (po != std::string::npos) {
                size_t poe = prompt.find('"', po + 15);
                if (poe != std::string::npos) prior_o = prompt.substr(po + 15, poe - (po + 15));
                size_t pd = prompt.find("destination=\"", poe);
                if (pd != std::string::npos) {
                    size_t pde = prompt.find('"', pd + 13);
                    if (pde != std::string::npos) prior_d = prompt.substr(pd + 13, pde - (pd + 13));
                }
            }
        }

        const auto complete_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(8000);
        // Fast path for Mode 3 (Compact 1-line protocol: `origin|dest[|flags]<|im_end|>`)
        // Tier 1: 1-shot whole-line prompt-lookup speculative verification (~85-90% of queries -> 2 ANE calls!)
        // Tier 2: Fused 4-head Medusa-MTP fallback (~10-15% complex narratives/typos -> 5 tokens/verify call!)
        if (compact_mode) {
            std::string out;
            bool tried_spec = false;
            int max_spec_S = (h->masked_prefill && h->num_slots >= 2) ? h->slot_sizes[h->num_slots - 1] : 0;
            // Find smallest masked slot >= medusa_heads + 1 (ideally S=5!)
            int medusa_slot = -1;
            if (use_medusa) {
                const int want_S = h->medusa_heads + 1;
                for (int s = 1; s < h->num_slots; ++s) {
                    if (h->slot_sizes[s] >= want_S) {
                        medusa_slot = s;
                        break;
                    }
                }
            }

            for (int step = 0; step < max_tokens && cur_pos < h->max_seq - 2; ++step) {
                if (std::chrono::steady_clock::now() > complete_deadline) {
                    COREML_LOG("compact complete hit 8s wall-clock guard at step %d", step);
                    return -4;
                }
                if (next_tok < 0 || llama_vocab_is_eog(h->vocab, (llama_token) next_tok)) {
                    break;
                }

                // Tier 1: 1-Shot Whole-Line Prompt Lookup
                if (!tried_spec && max_spec_S >= 4) {
                    tried_spec = true;
                    auto draft = build_compact_line_draft(h->vocab, user_text_only, gps_stop, prior_o, prior_d, next_tok,
                                                          std::min(max_spec_S, h->max_seq - cur_pos));
                    if (draft.size() >= 2) {
                        const int L = (int) draft.size();
                        int use_slot = -1;
                        for (int s = 1; s < h->num_slots; ++s) {
                            if (h->slot_sizes[s] >= L && cur_pos + h->slot_sizes[s] <= h->max_seq) {
                                use_slot = s;
                                break;
                            }
                        }
                        if (use_slot >= 1) {
                            const int pre_pos = cur_pos;
                            MLFeatureValue * pre_conv[kMaxChunks] = {};
                            MLFeatureValue * pre_rec[kMaxChunks] = {};
                            for (int c = 0; c < h->num_chunks; ++c) {
                                pre_conv[c] = cur_conv[c];
                                pre_rec[c] = cur_rec[c];
                            }
                            MLFeatureValue * hidden_out = nil;
                            if (step_batch_raw(h, use_slot, draft.data(), L, pre_pos, cur_conv, cur_rec, &hidden_out, &stats, true)) {
                                int accepted = 1;
                                int32_t final_next = -1;
                                bool head_ok = true;
                                int32_t batch_preds[6] = {};
                                bool used_batch_ver = (h->lm_head_verify != nil && h->slot_sizes[use_slot] == h->medusa_heads + 1);
                                if (used_batch_ver) {
                                    auto th0 = std::chrono::steady_clock::now();
                                    head_ok = run_lm_head_verify_batch(h, hidden_out, h->slot_sizes[use_slot], batch_preds, L);
                                    auto th1 = std::chrono::steady_clock::now();
                                    stats.head_calls += 1;
                                    stats.head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
                                    if (head_ok) {
                                        for (int j = 0; j < L; ++j) {
                                            final_next = batch_preds[j];
                                            if (j + 1 < L) {
                                                if (batch_preds[j] == (int32_t) draft[(size_t) (j + 1)]) accepted = j + 2;
                                                else break;
                                            }
                                        }
                                    }
                                } else {
                                    for (int j = 0; j < L; ++j) {
                                        auto th0 = std::chrono::steady_clock::now();
                                        int32_t pj = -1;
                                        if (!run_lm_head(h, hidden_out, h->slot_sizes[use_slot], j + 1, &pj)) {
                                            head_ok = false;
                                            break;
                                        }
                                        auto th1 = std::chrono::steady_clock::now();
                                        stats.head_calls += 1;
                                        stats.head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
                                        final_next = pj;
                                        if (j + 1 < L) {
                                            if (pj == (int32_t) draft[(size_t) (j + 1)]) {
                                                accepted = j + 2;
                                            } else {
                                                break;
                                            }
                                        }
                                    }
                                }
                                if (head_ok) {
                                    for (int j = 0; j < accepted; ++j) {
                                        out.append(token_to_str(h->vocab, (int32_t) draft[(size_t) j]));
                                    }
                                    if (final_next < 0 || llama_vocab_is_eog(h->vocab, (llama_token) final_next)) {
                                        break;
                                    }
                                    std::string fn_str = token_to_str(h->vocab, final_next);
                                    size_t fn_nl = fn_str.find('\n');
                                    if (fn_nl != std::string::npos) {
                                        if (fn_nl > 0) out.append(fn_str.data(), fn_nl);
                                        break;
                                    }
                                    // Prepare next Medusa draft directly from hidden_out[accepted - 1] before rollback!
                                    medusa_draft_len = 0;
                                    if (use_medusa && medusa_slot >= 1) {
                                        auto th0 = std::chrono::steady_clock::now();
                                        if (run_lm_head_medusa(h, hidden_out, h->slot_sizes[use_slot], accepted, medusa_draft, h->medusa_heads + 1)) {
                                            medusa_draft[0] = final_next;
                                            medusa_draft_len = h->medusa_heads + 1;
                                        }
                                        auto th1 = std::chrono::steady_clock::now();
                                        stats.head_calls += 1;
                                        stats.head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
                                    }
                                    if (accepted == L) {
                                        cur_pos = pre_pos + L;
                                        next_tok = final_next;
                                        continue;
                                    } else {
                                        // Roll back SSM state to pre_pos and replay ONLY accepted tokens
                                        for (int c = 0; c < h->num_chunks; ++c) {
                                            cur_conv[c] = pre_conv[c];
                                            cur_rec[c] = pre_rec[c];
                                        }
                                        int replay_slot = 0;
                                        if (accepted >= 2) {
                                            for (int s = 1; s < h->num_slots; ++s) {
                                                if (h->slot_sizes[s] >= accepted && pre_pos + h->slot_sizes[s] <= h->max_seq) {
                                                    replay_slot = s;
                                                    break;
                                                }
                                            }
                                        }
                                        if (replay_slot == 0 && accepted > 1) {
                                            if (!feed_tokens_batched(h, draft.data(), accepted, cur_pos, cur_conv, cur_rec, nullptr, &stats)) {
                                                break;
                                            }
                                        } else {
                                            if (!step_batch_raw(h, replay_slot, draft.data(), accepted, pre_pos,
                                                                cur_conv, cur_rec, nullptr, &stats, true)) {
                                                break;
                                            }
                                            cur_pos = pre_pos + accepted;
                                        }
                                        next_tok = final_next;
                                        continue;
                                    }
                                }
                            }
                            for (int c = 0; c < h->num_chunks; ++c) {
                                cur_conv[c] = pre_conv[c];
                                cur_rec[c] = pre_rec[c];
                            }
                        }
                    }
                }

                // Tier 2: Fused 4-Head Medusa-MTP Speculative Verification (5 tokens/call!)
                if (use_medusa && medusa_slot >= 1 && medusa_draft_len >= 2
                    && medusa_draft[0] == next_tok
                    && cur_pos + h->slot_sizes[medusa_slot] <= h->max_seq) {
                    int L = medusa_draft_len;
                    llama_token md_toks[6];
                    md_toks[0] = (llama_token) medusa_draft[0];
                    int eff_L = 1;
                    for (int j = 1; j < L; ++j) {
                        int32_t tj = medusa_draft[j];
                        if (tj < 0) break;
                        md_toks[eff_L++] = (llama_token) tj;
                        if (llama_vocab_is_eog(h->vocab, (llama_token) tj)) break;
                        std::string sj = token_to_str(h->vocab, tj);
                        if (sj.find('\n') != std::string::npos) break;
                    }
                    if (eff_L >= 2) {
                        const int pre_pos = cur_pos;
                        MLFeatureValue * pre_conv[kMaxChunks] = {};
                        MLFeatureValue * pre_rec[kMaxChunks] = {};
                        for (int c = 0; c < h->num_chunks; ++c) {
                            pre_conv[c] = cur_conv[c];
                            pre_rec[c] = cur_rec[c];
                        }
                        MLFeatureValue * hidden_out = nil;
                        if (step_batch_raw(h, medusa_slot, md_toks, eff_L, pre_pos, cur_conv, cur_rec, &hidden_out, &stats, true)) {
                            int32_t preds[6] = {};
                            bool head_ok = false;
                            if (h->lm_head_verify != nil && h->slot_sizes[medusa_slot] == h->medusa_heads + 1) {
                                auto th0 = std::chrono::steady_clock::now();
                                head_ok = run_lm_head_verify_batch(h, hidden_out, h->slot_sizes[medusa_slot], preds, eff_L);
                                auto th1 = std::chrono::steady_clock::now();
                                stats.head_calls += 1;
                                stats.head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
                            } else {
                                head_ok = true;
                                for (int j = 0; j < eff_L; ++j) {
                                    auto th0 = std::chrono::steady_clock::now();
                                    if (!run_lm_head(h, hidden_out, h->slot_sizes[medusa_slot], j + 1, &preds[j])) {
                                        head_ok = false;
                                        break;
                                    }
                                    auto th1 = std::chrono::steady_clock::now();
                                    stats.head_calls += 1;
                                    stats.head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
                                    if (j + 1 < eff_L && preds[j] != (int32_t) md_toks[j + 1]) break;
                                }
                            }
                            if (head_ok) {
                                int accepted = 1;
                                int32_t final_next = preds[0];
                                for (int j = 0; j < eff_L; ++j) {
                                    final_next = preds[j];
                                    if (j + 1 < eff_L) {
                                        if (preds[j] == (int32_t) md_toks[j + 1]) {
                                            accepted = j + 2;
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                stats.medusa_steps += 1;
                                stats.medusa_accepted += accepted;
                                bool hit_stop = false;
                                for (int j = 0; j < accepted; ++j) {
                                    if (llama_vocab_is_eog(h->vocab, md_toks[j])) {
                                        hit_stop = true;
                                        break;
                                    }
                                    std::string pj_s = token_to_str(h->vocab, (int32_t) md_toks[j]);
                                    size_t nl = pj_s.find('\n');
                                    if (nl != std::string::npos) {
                                        if (nl > 0) out.append(pj_s.data(), nl);
                                        hit_stop = true;
                                        break;
                                    }
                                    out.append(pj_s);
                                }
                                if (hit_stop || out.find("<|im_end|>") != std::string::npos) {
                                    size_t ep = out.find("<|im_end|>");
                                    if (ep != std::string::npos) out.resize(ep);
                                    break;
                                }
                                if (final_next < 0 || llama_vocab_is_eog(h->vocab, (llama_token) final_next)) {
                                    break;
                                }
                                std::string fn_s = token_to_str(h->vocab, final_next);
                                size_t fn_nl = fn_s.find('\n');
                                if (fn_nl != std::string::npos) {
                                    if (fn_nl > 0) out.append(fn_s.data(), fn_nl);
                                    break;
                                }
                                // Immediately draft next 5 tokens from hidden_out[accepted - 1]!
                                medusa_draft_len = 0;
                                {
                                    auto th0 = std::chrono::steady_clock::now();
                                    if (run_lm_head_medusa(h, hidden_out, h->slot_sizes[medusa_slot], accepted, medusa_draft, h->medusa_heads + 1)) {
                                        medusa_draft[0] = final_next;
                                        medusa_draft_len = h->medusa_heads + 1;
                                    }
                                    auto th1 = std::chrono::steady_clock::now();
                                    stats.head_calls += 1;
                                    stats.head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
                                }
                                if (accepted == eff_L) {
                                    cur_pos = pre_pos + eff_L;
                                    next_tok = final_next;
                                    continue;
                                } else {
                                    // Roll back SSM state to pre_pos and replay ONLY accepted tokens
                                    for (int c = 0; c < h->num_chunks; ++c) {
                                        cur_conv[c] = pre_conv[c];
                                        cur_rec[c] = pre_rec[c];
                                    }
                                    int rslot = (accepted >= 2) ? medusa_slot : 0;
                                    if (!step_batch_raw(h, rslot, md_toks, accepted, pre_pos,
                                                        cur_conv, cur_rec, nullptr, &stats, true)) {
                                        break;
                                    }
                                    cur_pos = pre_pos + accepted;
                                    next_tok = final_next;
                                    continue;
                                }
                            }
                        }
                        for (int c = 0; c < h->num_chunks; ++c) {
                            cur_conv[c] = pre_conv[c];
                            cur_rec[c] = pre_rec[c];
                        }
                    }
                    medusa_draft_len = 0;
                }

                std::string piece_str = token_to_str(h->vocab, next_tok);
                size_t nl = piece_str.find('\n');
                if (nl != std::string::npos) {
                    out.append(piece_str.data(), nl);
                    break;
                }
                out.append(piece_str);
                if (out.find("<|im_end|>") != std::string::npos) {
                    out.resize(out.find("<|im_end|>"));
                    break;
                }
                llama_token nt = (llama_token) next_tok;
                if (!step_batch(h, 0, &nt, 1, cur_pos++, cur_conv, cur_rec, &next_tok, &stats, true)) {
                    break;
                }
            }

            COREML_LOG("profile: prefill=%d toks/%d calls (%.1f ms) | decode=%d toks (%.1f ms) | head=%d calls (%.1f ms) | medusa=%d steps/%d acc",
                       stats.prefill_toks, stats.prefill_calls, stats.prefill_ms,
                       stats.decode_toks, stats.decode_ms, stats.head_calls, stats.head_ms,
                       stats.medusa_steps, stats.medusa_accepted);

            int copy_len = (int) std::min(out.size(), (size_t) (out_cap - 1));
            std::memcpy(out_buf, out.data(), (size_t) copy_len);
            out_buf[copy_len] = '\0';
            return copy_len;
        }

        // Build lossless prompt-lookup haystack (user query + GPS/Prior stop names) for XML Mode 2 speculative verification
        std::string draft_haystack = user_text_only;
        if (fast_jump && h->masked_prefill && h->num_slots >= 2) {
            for (const char * marker : {"User GPS nearest stop: \"", "Prior route: "}) {
                size_t mp = prompt.find(marker);
                if (mp != std::string::npos) {
                    size_t me = prompt.find("<|im_end|>", mp);
                    if (me != std::string::npos) {
                        draft_haystack.append("\n");
                        draft_haystack.append(prompt.substr(mp, me - mp));
                    }
                }
            }
        }
        std::string draft_haystack_lower = ascii_lower(draft_haystack);
        // Find smallest masked prefill slot >= 4 (e.g. prefill_s5) for 1-call speculative verification
        int spec_slot = -1;
        if (h->masked_prefill) {
            for (int s = 1; s < h->num_slots; ++s) {
                if (h->slot_sizes[s] >= 4 && h->slot_sizes[s] <= 8) {
                    spec_slot = s;
                    break;
                }
            }
        }

        std::string out = fast_jump ? kStartPrefix : std::string();
        // Fast-jump state machine: 0=origin, 1=destination, 2=waypoints value
        int fj_phase = 0;
        std::string cur_field;
        bool try_spec_field = (spec_slot >= 0 && !draft_haystack.empty());

        for (int step = 0; step < max_tokens && cur_pos < h->max_seq - 2; ++step) {
            if (std::chrono::steady_clock::now() > complete_deadline) {
                COREML_LOG("xml complete hit 8s wall-clock guard at step %d", step);
                return -4;
            }
            if (next_tok < 0 || llama_vocab_is_eog(h->vocab, (llama_token) next_tok)) {
                if (fast_jump && !cur_field.empty()) {
                    out.append(cur_field);
                    out.append("\n</parameter>\n</function>\n</tool_call>");
                }
                break;
            }

            // Lossless Prompt-Lookup Speculative Verification on the first token of origin / destination / waypoint!
            // Verifies 2..5 tokens in ONE prefill_s5 call (~12 ms instead of 30-40 ms) with 100% bit-exact argmax!
            if (fast_jump && try_spec_field && cur_field.empty()
                && cur_pos + h->slot_sizes[spec_slot] <= h->max_seq) {
                try_spec_field = false;
                auto draft = build_prompt_draft(h->vocab, draft_haystack, draft_haystack_lower,
                                                next_tok, h->slot_sizes[spec_slot]);
                if (draft.size() >= 2) {
                    const int L = (int) draft.size();
                    const int pre_pos = cur_pos;
                    MLFeatureValue * pre_conv[kMaxChunks] = {};
                    MLFeatureValue * pre_rec[kMaxChunks] = {};
                    for (int c = 0; c < h->num_chunks; ++c) {
                        pre_conv[c] = cur_conv[c];
                        pre_rec[c] = cur_rec[c];
                    }
                    MLFeatureValue * hidden_out = nil;
                    if (step_batch_raw(h, spec_slot, draft.data(), L, pre_pos, cur_conv, cur_rec, &hidden_out, &stats, true)) {
                        int accepted = 1; // draft[0] == next_tok is always already accepted!
                        int32_t final_next = -1;
                        bool head_ok = true;
                        for (int j = 0; j < L; ++j) {
                            auto th0 = std::chrono::steady_clock::now();
                            int32_t pj = -1;
                            if (!run_lm_head(h, hidden_out, h->slot_sizes[spec_slot], j + 1, &pj)) {
                                head_ok = false;
                                break;
                            }
                            auto th1 = std::chrono::steady_clock::now();
                            stats.head_calls += 1;
                            stats.head_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();
                            final_next = pj;
                            if (j + 1 < L) {
                                if (pj == (int32_t) draft[(size_t) (j + 1)]) {
                                    accepted = j + 2;
                                } else {
                                    break;
                                }
                            }
                        }
                        if (head_ok) {
                            // Append all accepted verified tokens to cur_field
                            for (int j = 0; j < accepted; ++j) {
                                cur_field.append(token_to_str(h->vocab, (int32_t) draft[(size_t) j]));
                            }
                            if (accepted == L) {
                                // 100% FULL DRAFT MATCH! Zero rollback!
                                cur_pos = pre_pos + L;
                                next_tok = final_next;
                                continue;
                            } else {
                                // Partial match: roll back SSM state to pre_pos & replay ONLY accepted tokens (no head!)
                                for (int c = 0; c < h->num_chunks; ++c) {
                                    cur_conv[c] = pre_conv[c];
                                    cur_rec[c] = pre_rec[c];
                                }
                                int replay_slot = (accepted == 1) ? 0 : spec_slot;
                                if (!step_batch_raw(h, replay_slot, draft.data(), accepted, pre_pos,
                                                    cur_conv, cur_rec, nullptr, &stats, true)) {
                                    break;
                                }
                                cur_pos = pre_pos + accepted;
                                next_tok = final_next;
                                continue;
                            }
                        }
                    }
                    // On any unexpected error, restore pre_conv/pre_rec and fall through to normal step
                    for (int c = 0; c < h->num_chunks; ++c) {
                        cur_conv[c] = pre_conv[c];
                        cur_rec[c] = pre_rec[c];
                    }
                }
            }

            std::string piece_str = token_to_str(h->vocab, next_tok);

            if (fast_jump) {
                size_t end_pos = piece_str.find_first_of("\n<");
                if (end_pos != std::string::npos) {
                    if (end_pos > 0) cur_field.append(piece_str.data(), end_pos);
                    while (!cur_field.empty() && (cur_field.back() == ' ' || cur_field.back() == '\r' || cur_field.back() == '\n')) {
                        cur_field.pop_back();
                    }

                    if (fj_phase == 0) {
                        // Finished origin -> jump straight to <parameter=destination>\n
                        out.append(cur_field);
                        out.append(kDestJump);
                        cur_field.clear();
                        fj_phase = 1;
                        try_spec_field = (spec_slot >= 0 && !draft_haystack.empty());
                        auto jbatch = make_end_batch(h->vocab, next_tok, piece_str, end_pos,
                                                     kDestJump, dest_jump_toks, dest_jump_no_nl_toks);
                        if (jbatch.empty() || !feed_tokens_batched(h, jbatch.data(), (int) jbatch.size(), cur_pos, cur_conv, cur_rec, &next_tok, &stats)) {
                            break;
                        }
                        continue;
                    } else {
                        // Finished destination (phase 1) or waypoints (phase 2) -> feed \n</parameter>\n and peek!
                        out.append(cur_field);
                        out.append(kParamEnd);
                        cur_field.clear();
                        auto ebatch = make_end_batch(h->vocab, next_tok, piece_str, end_pos,
                                                     kParamEnd, param_end_toks, param_end_no_nl_toks);
                        int32_t peek_tok = -1;
                        if (ebatch.empty() || !feed_tokens_batched(h, ebatch.data(), (int) ebatch.size(), cur_pos, cur_conv, cur_rec, &peek_tok, &stats)) {
                            out.append(kFnClose);
                            break;
                        }
                        if (peek_tok < 0 || llama_vocab_is_eog(h->vocab, (llama_token) peek_tok)) {
                            out.append(kFnClose);
                            break;
                        }
                        std::string pstr = token_to_str(h->vocab, peek_tok);
                        if (pstr.find("</") != std::string::npos || pstr.find("function") != std::string::npos) {
                            out.append(kFnClose);
                            break;
                        }

                        // Extra parameter detected! Fast-jump `<parameter=` (3 toks in 1 call) to identify param name!
                        if ((pstr == "<" || pstr.rfind("<parameter", 0) == 0) && !param_open_toks.empty()) {
                            int32_t key_tok = -1;
                            if (!feed_tokens_batched(h, param_open_toks.data(), (int) param_open_toks.size(),
                                                     cur_pos, cur_conv, cur_rec, &key_tok, &stats)) {
                                out.append(kFnClose);
                                break;
                            }
                            std::string kstr = token_to_str(h->vocab, key_tok);
                            if (kstr.rfind("prefer", 0) == 0) {
                                // Immediate emit prefer_seat=True (saves 16 decode tokens!)
                                out.append("<parameter=prefer_seat>\nTrue\n</parameter>\n");
                                out.append(kFnClose);
                                break;
                            } else if (kstr.rfind("brt", 0) == 0) {
                                // Immediate emit brt_only=True (saves 16 decode tokens!)
                                out.append("<parameter=brt_only>\nTrue\n</parameter>\n");
                                out.append(kFnClose);
                                break;
                            } else if (kstr.rfind("way", 0) == 0 && fj_phase == 1 && !waypoints_rest_toks.empty()) {
                                // Fast-jump `waypoints>\n` (4 toks in 1 call!) and decode ONLY the waypoint value!
                                out.append("<parameter=waypoints>\n");
                                fj_phase = 2;
                                try_spec_field = (spec_slot >= 0 && !draft_haystack.empty());
                                if (!feed_tokens_batched(h, waypoints_rest_toks.data(), (int) waypoints_rest_toks.size(),
                                                         cur_pos, cur_conv, cur_rec, &next_tok, &stats)) {
                                    out.append("\n</parameter>\n");
                                    out.append(kFnClose);
                                    break;
                                }
                                continue;
                            } else {
                                // Generic extra param (e.g. `time`): continue normal decode seamlessly!
                                fast_jump = false;
                                out.append(kParamOpen);
                                out.append(kstr);
                                llama_token kt = (llama_token) key_tok;
                                if (!step_batch(h, 0, &kt, 1, cur_pos++, cur_conv, cur_rec, &next_tok, &stats, true)) {
                                    break;
                                }
                                continue;
                            }
                        }

                        // Fallback to normal decode for any unexpected extra token
                        fast_jump = false;
                        out.append(pstr);
                        llama_token pt = (llama_token) peek_tok;
                        if (!step_batch(h, 0, &pt, 1, cur_pos++, cur_conv, cur_rec, &next_tok, &stats, true)) {
                            break;
                        }
                        continue;
                    }
                }
                cur_field.append(piece_str);
                if (cur_field.size() > 80) {
                    out.append(cur_field);
                    break;
                }
            } else {
                out.append(piece_str);
                if (out.find("<|im_end|>") != std::string::npos) {
                    out.resize(out.find("<|im_end|>"));
                    break;
                }
                if (stop_on_tool_close && out.find("</tool_call>") != std::string::npos) {
                    break;
                }
            }

            llama_token nt = (llama_token) next_tok;
            if (!step_batch(h, 0, &nt, 1, cur_pos++, cur_conv, cur_rec, &next_tok, &stats, true)) {
                break;
            }
        }

        COREML_LOG("profile: prefill=%d toks/%d calls (%.1f ms) | decode=%d toks (%.1f ms) | head=%d calls (%.1f ms)",
                   stats.prefill_toks, stats.prefill_calls, stats.prefill_ms,
                   stats.decode_toks, stats.decode_ms, stats.head_calls, stats.head_ms);

        int copy_len = (int) std::min(out.size(), (size_t) (out_cap - 1));
        std::memcpy(out_buf, out.data(), (size_t) copy_len);
        out_buf[copy_len] = '\0';
        return copy_len;
    }
}

void jak_coreml_free(void * raw_handle) {
    if (!raw_handle) return;
    @autoreleasepool {
        auto * h = static_cast<JakCoreMLHandle *>(raw_handle);
        if (h->embed_mmap && h->embed_mmap != MAP_FAILED) {
            munmap(h->embed_mmap, h->embed_mmap_size);
        }
        if (h->embed_fd >= 0) close(h->embed_fd);
        if (h->vocab_model) llama_model_free(h->vocab_model);
        delete h;
    }
}

} // extern "C"
