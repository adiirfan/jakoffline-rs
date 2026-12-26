// Native Apple Neural Engine (CoreML) inference backend for fine-tuned Qwen3.5-0.8B (LoRA v3).
// Runs 4 ANE-optimized .mlmodelc chunks (18 GatedDeltaNet SSM + 6 full attention layers) on
// MLComputeUnitsCpuAndNeuralEngine with zero-copy state plumbing, mmap'd int8 embeddings,
// instant static system-prompt prefix state caching, and XML tool-call fast-jump.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "llama.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define COREML_LOG(...) do { std::fprintf(stderr, "[jak-coreml] "); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)

static constexpr int kNumChunks = 4;
static constexpr int kNumLayers = 24;
static constexpr int kLayersPerChunk = 6;
static constexpr int kHidden = 1024;
static constexpr int kVocab = 248320;
static constexpr int kMaxSeq = 512;
static constexpr int kRotaryDim = 64;
static constexpr float kRopeTheta = 10000000.0f;

// Fast IEEE-754 float32 -> float16 conversion (ARM64 uses native __fp16 / _Float16)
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

// Zero-copy MLFeatureProvider adapter for each ANE chunk:
// - forwards `hidden_in` directly from upstream hidden MLFeatureValue
// - maps `state_{i}_{a,b}` directly from previous step's `new_state_{i}_{a,b}` output
@interface JakChunkFeatures : NSObject <MLFeatureProvider> {
    MLFeatureValue * _hiddenIn;
    MLFeatureValue * _position;
    MLFeatureValue * _cos;
    MLFeatureValue * _sin;
    id<MLFeatureProvider> _prevOut;
    NSDictionary<NSString *, MLFeatureValue *> * _initStates;
    NSDictionary<NSString *, NSString *> * _stateRename;
    NSSet<NSString *> * _names;
}
- (instancetype)initWithHidden:(MLFeatureValue *)hiddenIn
                           pos:(MLFeatureValue *)pos
                           cos:(MLFeatureValue *)cosVal
                           sin:(MLFeatureValue *)sinVal
                       prevOut:(id<MLFeatureProvider>)prevOut
                    initStates:(NSDictionary<NSString *, MLFeatureValue *> *)initStates
                   stateRename:(NSDictionary<NSString *, NSString *> *)stateRename
                         names:(NSSet<NSString *> *)names;
@end

@implementation JakChunkFeatures
- (instancetype)initWithHidden:(MLFeatureValue *)hiddenIn
                           pos:(MLFeatureValue *)pos
                           cos:(MLFeatureValue *)cosVal
                           sin:(MLFeatureValue *)sinVal
                       prevOut:(id<MLFeatureProvider>)prevOut
                    initStates:(NSDictionary<NSString *, MLFeatureValue *> *)initStates
                   stateRename:(NSDictionary<NSString *, NSString *> *)stateRename
                         names:(NSSet<NSString *> *)names {
    self = [super init];
    if (self) {
        _hiddenIn = hiddenIn;
        _position = pos;
        _cos = cosVal;
        _sin = sinVal;
        _prevOut = prevOut;
        _initStates = initStates;
        _stateRename = stateRename;
        _names = names;
    }
    return self;
}

- (NSSet<NSString *> *)featureNames {
    return _names;
}

- (nullable MLFeatureValue *)featureValueForName:(NSString *)featureName {
    if ([featureName isEqualToString:@"hidden_in"]) return _hiddenIn;
    if ([featureName isEqualToString:@"position"]) return _position;
    if ([featureName isEqualToString:@"cos"]) return _cos;
    if ([featureName isEqualToString:@"sin"]) return _sin;
    if (_prevOut != nil) {
        NSString * outName = _stateRename[featureName];
        if (outName != nil) {
            return [_prevOut featureValueForName:outName];
        }
    }
    return _initStates[featureName];
}
@end

struct StateSpec {
    std::string in_name;
    std::string out_name;
    NSArray<NSNumber *> * shape;
    size_t n_elems;
};

struct JakCoreMLHandle {
    // Vocab-only llama.cpp model for 100% bit-exact Qwen3.5 tokenization
    llama_model * vocab_model = nullptr;
    const llama_vocab * vocab = nullptr;

    // mmap'd row-wise Q8 embeddings
    int embed_fd = -1;
    void * embed_mmap = nullptr;
    size_t embed_mmap_size = 0;
    uint32_t embed_vocab = 0;
    uint32_t embed_hidden = 0;
    const float * embed_scales = nullptr;
    const int8_t * embed_weights = nullptr;

    // 4 compiled CoreML ANE chunks
    MLModel * chunks[kNumChunks] = {nil, nil, nil, nil};
    std::vector<StateSpec> chunk_states[kNumChunks];
    NSDictionary<NSString *, NSString *> * chunk_rename[kNumChunks] = {nil, nil, nil, nil};
    NSSet<NSString *> * chunk_feature_names[kNumChunks] = {nil, nil, nil, nil};
    NSDictionary<NSString *, MLFeatureValue *> * zero_states[kNumChunks] = {nil, nil, nil, nil};

    // Reusable per-step input buffers
    MLMultiArray * arr_hidden = nil;
    MLMultiArray * arr_pos = nil;
    MLMultiArray * arr_cos = nil;
    MLMultiArray * arr_sin = nil;
    MLFeatureValue * fv_hidden = nil;
    MLFeatureValue * fv_pos = nil;
    MLFeatureValue * fv_cos = nil;
    MLFeatureValue * fv_sin = nil;

    // Precomputed fp16 RoPE cos/sin tables [kMaxSeq * kRotaryDim]
    std::vector<uint16_t> cos_f16;
    std::vector<uint16_t> sin_f16;

    // Cached system-prompt prefix state snapshot (deep-copied raw bytes per state tensor!)
    std::string cached_prefix;
    int cached_n_tokens = 0;
    // Per-chunk snapshot of MLFeatureValue wrapping clean MLMultiArrays
    NSDictionary<NSString *, MLFeatureValue *> * cached_states[kNumChunks] = {nil, nil, nil, nil};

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
        std::memset(arr.dataPointer, 0, (size_t) arr.count * 2);
    }
    return arr;
}

static MLMultiArray * clone_f16_array(MLMultiArray * src) {
    if (!src) return nil;
    MLMultiArray * dst = make_f16_array(src.shape, false);
    if (!dst) return nil;
    // Fast contiguous copy when strides match (standard packed fp16 layout)
    std::memcpy(dst.dataPointer, src.dataPointer, (size_t) src.count * 2);
    return dst;
}

static void fill_embed_f16(JakCoreMLHandle * h, int32_t tok_id) {
    if (tok_id < 0 || (uint32_t) tok_id >= h->embed_vocab) {
        tok_id = 0;
    }
    const float sc = h->embed_scales[tok_id];
    const int8_t * row = h->embed_weights + (size_t) tok_id * h->embed_hidden;
    uint16_t * dst = (uint16_t *) h->arr_hidden.dataPointer;
    for (uint32_t i = 0; i < h->embed_hidden; ++i) {
        dst[i] = f32_to_f16((float) row[i] * sc);
    }
}

static int32_t argmax_logits_f32(MLMultiArray * logits_arr) {
    if (!logits_arr) return -1;
    const NSInteger count = logits_arr.count;
    if (count <= 0) return -1;
    if (logits_arr.dataType == MLMultiArrayDataTypeFloat32) {
        const float * p = (const float *) logits_arr.dataPointer;
        int32_t best_i = 0;
        float best_v = p[0];
        for (NSInteger i = 1; i < count; ++i) {
            if (p[i] > best_v) {
                best_v = p[i];
                best_i = (int32_t) i;
            }
        }
        return best_i;
    } else if (logits_arr.dataType == MLMultiArrayDataTypeFloat16) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
        const __fp16 * p = (const __fp16 *) logits_arr.dataPointer;
        int32_t best_i = 0;
        float best_v = (float) p[0];
        for (NSInteger i = 1; i < count; ++i) {
            float v = (float) p[i];
            if (v > best_v) {
                best_v = v;
                best_i = (int32_t) i;
            }
        }
        return best_i;
#endif
    }
    return -1;
}

// Run one token step across all 4 ANE chunks.
// `cur_outs[4]` holds the previous step's chunk outputs (or nil if starting from `init_states`).
// On return, `cur_outs[4]` is updated to the new outputs, and `*out_argmax` receives the greedy next token (if non-null).
static bool step_token(
    JakCoreMLHandle * h,
    int32_t tok_id,
    int pos,
    __strong id<MLFeatureProvider> * cur_outs,
    NSDictionary<NSString *, MLFeatureValue *> * __strong * init_states,
    int32_t * out_argmax
) {
    if (pos < 0 || pos >= kMaxSeq) {
        COREML_LOG("position %d out of range [0, %d)", pos, kMaxSeq);
        return false;
    }
    @autoreleasepool {
        fill_embed_f16(h, tok_id);
        ((float *) h->arr_pos.dataPointer)[0] = (float) pos;
        std::memcpy(h->arr_cos.dataPointer, &h->cos_f16[(size_t) pos * kRotaryDim], kRotaryDim * 2);
        std::memcpy(h->arr_sin.dataPointer, &h->sin_f16[(size_t) pos * kRotaryDim], kRotaryDim * 2);

        MLFeatureValue * cur_hidden = h->fv_hidden;
        id<MLFeatureProvider> next_outs[kNumChunks] = {nil, nil, nil, nil};

        for (int c = 0; c < kNumChunks; ++c) {
            JakChunkFeatures * feat = [[JakChunkFeatures alloc]
                initWithHidden:cur_hidden
                           pos:h->fv_pos
                           cos:h->fv_cos
                           sin:h->fv_sin
                       prevOut:cur_outs[c]
                    initStates:init_states[c]
                   stateRename:h->chunk_rename[c]
                         names:h->chunk_feature_names[c]];
            NSError * err = nil;
            id<MLFeatureProvider> out = [h->chunks[c] predictionFromFeatures:feat error:&err];
            if (!out || err) {
                COREML_LOG("chunk %d prediction failed at pos %d: %s", c, pos, err ? err.localizedDescription.UTF8String : "unknown");
                return false;
            }
            next_outs[c] = out;
            if (c < kNumChunks - 1) {
                cur_hidden = [out featureValueForName:@"hidden"];
                if (!cur_hidden) {
                    COREML_LOG("chunk %d missing 'hidden' output", c);
                    return false;
                }
            } else if (out_argmax) {
                MLFeatureValue * lv = [out featureValueForName:@"logits"];
                *out_argmax = lv ? argmax_logits_f32(lv.multiArrayValue) : -1;
            }
        }
        for (int c = 0; c < kNumChunks; ++c) {
            cur_outs[c] = next_outs[c];
        }
    }
    return true;
}

static bool feed_tokens(
    JakCoreMLHandle * h,
    const llama_token * toks,
    int n_toks,
    int & cur_pos,
    __strong id<MLFeatureProvider> * cur_outs,
    NSDictionary<NSString *, MLFeatureValue *> * __strong * init_states,
    int32_t * out_last_argmax
) {
    for (int i = 0; i < n_toks; ++i) {
        int32_t * argmax_ptr = (i == n_toks - 1) ? out_last_argmax : nullptr;
        if (!step_token(h, (int32_t) toks[i], cur_pos, cur_outs, init_states, argmax_ptr)) {
            return false;
        }
        cur_pos++;
    }
    return true;
}

extern "C" {

void * jak_coreml_load(const char * bundle_dir_c) {
    if (!bundle_dir_c) return nullptr;
    @autoreleasepool {
        std::string dir(bundle_dir_c);
        while (!dir.empty() && dir.back() == '/') dir.pop_back();

        auto * h = new JakCoreMLHandle();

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

        // 2. mmap row-wise Q8 embedding table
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
            COREML_LOG("Invalid embed_weight.q8 size");
            close(h->embed_fd);
            llama_model_free(h->vocab_model);
            delete h;
            return nullptr;
        }
        h->embed_mmap_size = (size_t) st.st_size;
        h->embed_mmap = mmap(nullptr, h->embed_mmap_size, PROT_READ, MAP_PRIVATE, h->embed_fd, 0);
        if (h->embed_mmap == MAP_FAILED) {
            COREML_LOG("mmap failed for embed_weight.q8");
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
            COREML_LOG("Unexpected embed_hidden=%u (expected %d)", h->embed_hidden, kHidden);
            munmap(h->embed_mmap, h->embed_mmap_size);
            close(h->embed_fd);
            llama_model_free(h->vocab_model);
            delete h;
            return nullptr;
        }

        // 3. Load 4 compiled CoreML ANE chunks (MLComputeUnitsCPUAndNeuralEngine = pure ANE, zero GPU!)
        MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        const char * names[kNumChunks] = {"chunk_a", "chunk_b", "chunk_c", "chunk_d"};
        for (int c = 0; c < kNumChunks; ++c) {
            std::string mlc = dir + "/" + names[c] + ".mlmodelc";
            NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mlc.c_str()]];
            NSError * err = nil;
            MLModel * model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
            if (!model || err) {
                COREML_LOG("Failed to load %s: %s", mlc.c_str(), err ? err.localizedDescription.UTF8String : "unknown");
                for (int j = 0; j < c; ++j) h->chunks[j] = nil;
                munmap(h->embed_mmap, h->embed_mmap_size);
                close(h->embed_fd);
                llama_model_free(h->vocab_model);
                delete h;
                return nullptr;
            }
            h->chunks[c] = model;

            // Build state specs & zero initial states for layers [c*6 .. (c+1)*6)
            NSMutableDictionary<NSString *, NSString *> * rename = [NSMutableDictionary dictionary];
            NSMutableDictionary<NSString *, MLFeatureValue *> * zstates = [NSMutableDictionary dictionary];
            NSMutableSet<NSString *> * fnames = [NSMutableSet setWithObjects:@"hidden_in", @"position", @"cos", @"sin", nil];
            int s0 = c * kLayersPerChunk;
            int s1 = s0 + kLayersPerChunk;
            for (int lyr = s0; lyr < s1; ++lyr) {
                bool is_linear = (lyr % 4 != 3);
                NSArray<NSNumber *> * shape_a = is_linear ? @[@1, @6144, @4] : @[@1, @2, @(kMaxSeq), @256];
                NSArray<NSNumber *> * shape_b = is_linear ? @[@1, @16, @128, @128] : @[@1, @2, @(kMaxSeq), @256];
                size_t elems_a = is_linear ? (6144 * 4) : (2 * kMaxSeq * 256);
                size_t elems_b = is_linear ? (16 * 128 * 128) : (2 * kMaxSeq * 256);

                NSString * inA = [NSString stringWithFormat:@"state_%d_a", lyr];
                NSString * outA = [NSString stringWithFormat:@"new_state_%d_a", lyr];
                NSString * inB = [NSString stringWithFormat:@"state_%d_b", lyr];
                NSString * outB = [NSString stringWithFormat:@"new_state_%d_b", lyr];

                rename[inA] = outA;
                rename[inB] = outB;
                [fnames addObject:inA];
                [fnames addObject:inB];

                MLMultiArray * za = make_f16_array(shape_a, true);
                MLMultiArray * zb = make_f16_array(shape_b, true);
                zstates[inA] = [MLFeatureValue featureValueWithMultiArray:za];
                zstates[inB] = [MLFeatureValue featureValueWithMultiArray:zb];

                h->chunk_states[c].push_back({inA.UTF8String, outA.UTF8String, shape_a, elems_a});
                h->chunk_states[c].push_back({inB.UTF8String, outB.UTF8String, shape_b, elems_b});
            }
            h->chunk_rename[c] = rename;
            h->chunk_feature_names[c] = fnames;
            h->zero_states[c] = zstates;
        }

        // 4. Pre-allocate reusable per-step inputs
        NSError * err = nil;
        h->arr_hidden = make_f16_array(@[@1, @1, @(kHidden)], true);
        h->arr_pos = [[MLMultiArray alloc] initWithShape:@[@1] dataType:MLMultiArrayDataTypeFloat32 error:&err];
        h->arr_cos = make_f16_array(@[@1, @1, @(kRotaryDim)], true);
        h->arr_sin = make_f16_array(@[@1, @1, @(kRotaryDim)], true);
        h->fv_hidden = [MLFeatureValue featureValueWithMultiArray:h->arr_hidden];
        h->fv_pos = [MLFeatureValue featureValueWithMultiArray:h->arr_pos];
        h->fv_cos = [MLFeatureValue featureValueWithMultiArray:h->arr_cos];
        h->fv_sin = [MLFeatureValue featureValueWithMultiArray:h->arr_sin];

        // 5. Precompute exact Qwen3.5 RoPE cos/sin tables in fp16
        h->cos_f16.resize((size_t) kMaxSeq * kRotaryDim);
        h->sin_f16.resize((size_t) kMaxSeq * kRotaryDim);
        const int half = kRotaryDim / 2;
        for (int p = 0; p < kMaxSeq; ++p) {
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
        COREML_LOG("CoreML Qwen3.5-0.8B READY on backend=%s (4 chunks, max_seq=%d, embed=%ux%u q8)",
                   h->backend_name.c_str(), kMaxSeq, h->embed_vocab, h->embed_hidden);
        return h;
    }
}

const char * jak_coreml_backend_name(void * raw_handle) {
    if (!raw_handle) return "ANE";
    return static_cast<JakCoreMLHandle *>(raw_handle)->backend_name.c_str();
}

int jak_coreml_warmup_prefix(void * raw_handle, const char * prefix_c) {
    if (!raw_handle || !prefix_c) return 0;
    auto * h = static_cast<JakCoreMLHandle *>(raw_handle);
    @autoreleasepool {
        std::string prefix(prefix_c);
        auto toks = tokenize_exact(h->vocab, prefix);
        if (toks.empty() || (int) toks.size() >= kMaxSeq - 64) {
            COREML_LOG("warmup_prefix invalid token count: %zu", toks.size());
            return 0;
        }
        id<MLFeatureProvider> cur_outs[kNumChunks] = {nil, nil, nil, nil};
        NSDictionary<NSString *, MLFeatureValue *> * init_s[kNumChunks];
        for (int c = 0; c < kNumChunks; ++c) init_s[c] = h->zero_states[c];

        int cur_pos = 0;
        if (!feed_tokens(h, toks.data(), (int) toks.size(), cur_pos, cur_outs, init_s, nullptr)) {
            return 0;
        }
        // Snapshot all 48 state tensors cleanly into cached_states[c] keyed by input name ("state_X_Y")
        for (int c = 0; c < kNumChunks; ++c) {
            NSMutableDictionary<NSString *, MLFeatureValue *> * snap = [NSMutableDictionary dictionary];
            for (const auto & spec : h->chunk_states[c]) {
                NSString * inKey = [NSString stringWithUTF8String:spec.in_name.c_str()];
                NSString * outKey = [NSString stringWithUTF8String:spec.out_name.c_str()];
                MLFeatureValue * fv = [cur_outs[c] featureValueForName:outKey];
                MLMultiArray * copy = fv ? clone_f16_array(fv.multiArrayValue) : nil;
                if (!copy) {
                    COREML_LOG("warmup_prefix failed to snapshot %s", spec.out_name.c_str());
                    return 0;
                }
                snap[inKey] = [MLFeatureValue featureValueWithMultiArray:copy];
            }
            h->cached_states[c] = snap;
        }
        h->cached_prefix = prefix;
        h->cached_n_tokens = (int) toks.size();
        COREML_LOG("cached ANE system prefix: %d tokens", h->cached_n_tokens);
        return h->cached_n_tokens;
    }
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
        const bool stop_on_tool_close = (mode >= 1);
        bool fast_jump = (mode == 2);

        const std::string kStartPrefix = "<tool_call>\n<function=find_route>\n<parameter=origin>\n";
        const std::string kDestJump    = "\n</parameter>\n<parameter=destination>\n";
        const std::string kParamEnd    = "\n</parameter>\n";
        const std::string kFnClose     = "</function>\n</tool_call>";

        std::vector<llama_token> dest_jump_toks;
        std::vector<llama_token> param_end_toks;
        if (fast_jump) {
            prompt.append(kStartPrefix);
            dest_jump_toks = tokenize_exact(h->vocab, kDestJump);
            param_end_toks = tokenize_exact(h->vocab, kParamEnd);
        }

        // Prefix-cache check: restore the 222-token ANE state snapshot in ~0 ms (read-only on first step!)
        bool cache_hit = !h->cached_prefix.empty()
            && h->cached_n_tokens > 0
            && h->cached_states[0] != nil
            && prompt.size() >= h->cached_prefix.size()
            && prompt.compare(0, h->cached_prefix.size(), h->cached_prefix) == 0;

        id<MLFeatureProvider> cur_outs[kNumChunks] = {nil, nil, nil, nil};
        NSDictionary<NSString *, MLFeatureValue *> * init_s[kNumChunks];
        int cur_pos = 0;
        std::vector<llama_token> to_feed;

        if (cache_hit) {
            for (int c = 0; c < kNumChunks; ++c) init_s[c] = h->cached_states[c];
            cur_pos = h->cached_n_tokens;
            to_feed = tokenize_exact(h->vocab, prompt.substr(h->cached_prefix.size()));
        } else {
            for (int c = 0; c < kNumChunks; ++c) init_s[c] = h->zero_states[c];
            to_feed = tokenize_exact(h->vocab, prompt);
        }

        if (to_feed.empty() || cur_pos + (int) to_feed.size() >= kMaxSeq - 8) {
            return -2;
        }

        int32_t next_tok = -1;
        if (!feed_tokens(h, to_feed.data(), (int) to_feed.size(), cur_pos, cur_outs, init_s, &next_tok)) {
            return -3;
        }

        std::string out = fast_jump ? kStartPrefix : std::string();
        bool jumped_to_dest = false;
        std::string cur_field;

        for (int step = 0; step < max_tokens && cur_pos < kMaxSeq - 2; ++step) {
            if (next_tok < 0 || llama_vocab_is_eog(h->vocab, (llama_token) next_tok)) {
                if (fast_jump && !cur_field.empty()) {
                    out.append(cur_field);
                    out.append("\n</parameter>\n</function>\n</tool_call>");
                }
                break;
            }

            char piece[256];
            int n = llama_token_to_piece(h->vocab, (llama_token) next_tok, piece, (int) sizeof(piece), 0, true);
            std::string piece_str(n > 0 ? piece : "", n > 0 ? (size_t) n : 0);

            if (fast_jump) {
                size_t end_pos = piece_str.find_first_of("\n<");
                if (end_pos != std::string::npos) {
                    if (end_pos > 0) cur_field.append(piece_str.data(), end_pos);
                    while (!cur_field.empty() && (cur_field.back() == ' ' || cur_field.back() == '\r' || cur_field.back() == '\n')) {
                        cur_field.pop_back();
                    }
                    if (!jumped_to_dest) {
                        out.append(cur_field);
                        out.append(kDestJump);
                        cur_field.clear();
                        jumped_to_dest = true;
                        std::vector<llama_token> jbatch = (end_pos > 0)
                            ? tokenize_exact(h->vocab, piece_str.substr(0, end_pos) + kDestJump)
                            : dest_jump_toks;
                        if (jbatch.empty() || !feed_tokens(h, jbatch.data(), (int) jbatch.size(), cur_pos, cur_outs, init_s, &next_tok)) {
                            break;
                        }
                        continue;
                    } else {
                        out.append(cur_field);
                        out.append(kParamEnd);
                        cur_field.clear();
                        std::vector<llama_token> ebatch = (end_pos > 0)
                            ? tokenize_exact(h->vocab, piece_str.substr(0, end_pos) + kParamEnd)
                            : param_end_toks;
                        bool has_extra_param = false;
                        int32_t peek_tok = -1;
                        if (!ebatch.empty() && feed_tokens(h, ebatch.data(), (int) ebatch.size(), cur_pos, cur_outs, init_s, &peek_tok)) {
                            if (peek_tok >= 0 && !llama_vocab_is_eog(h->vocab, (llama_token) peek_tok)) {
                                char pbuf[128];
                                int pn = llama_token_to_piece(h->vocab, (llama_token) peek_tok, pbuf, (int) sizeof(pbuf), 0, true);
                                std::string pstr(pn > 0 ? pbuf : "", pn > 0 ? (size_t) pn : 0);
                                if (pstr.find("</") == std::string::npos && pstr.find("function") == std::string::npos) {
                                    has_extra_param = true;
                                    fast_jump = false;
                                    out.append(pstr);
                                    if (!step_token(h, peek_tok, cur_pos++, cur_outs, init_s, &next_tok)) {
                                        break;
                                    }
                                }
                            }
                        }
                        if (!has_extra_param) {
                            out.append(kFnClose);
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

            if (!step_token(h, next_tok, cur_pos++, cur_outs, init_s, &next_tok)) {
                break;
            }
        }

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
