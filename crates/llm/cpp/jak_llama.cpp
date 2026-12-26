#include "llama.h"

#if defined(__ANDROID__)
#include <android/log.h>
#include <cstdlib>
#include <sys/stat.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#define JAK_LOG(...) __android_log_print(ANDROID_LOG_INFO, "JakOffline", __VA_ARGS__)
#else
#define JAK_LOG(...) do { std::fprintf(stderr, "[jak-llama] "); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

struct JakLlamaHandle {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_sampler * smpl = nullptr;
    int n_ctx = 2048;
    int n_batch = 512;
    std::string backend_name = "CPU";
    // Cached system-prompt KV + recurrent state snapshot for instant follow-up turns
    std::string cached_prefix;
    int cached_n_tokens = 0;
    std::vector<uint8_t> cached_state;
};

static std::once_flag g_backend_once;

static void silent_log_cb(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) text;
    (void) user_data;
}

static bool android_has_vulkan_1_2() {
#if defined(__ANDROID__)
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !inst) {
        return false;
    }
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, nullptr);
    bool ok = false;
    if (count > 0) {
        std::vector<VkPhysicalDevice> devs(count);
        if (vkEnumeratePhysicalDevices(inst, &count, devs.data()) == VK_SUCCESS) {
            for (auto d : devs) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(d, &props);
                if (props.apiVersion >= VK_API_VERSION_1_2) {
                    ok = true;
                    break;
                }
            }
        }
    }
    vkDestroyInstance(inst, nullptr);
    return ok;
#else
    return true;
#endif
}

struct GpuCandidate {
    ggml_backend_dev_t dev;
    std::string label;
};

static std::vector<GpuCandidate> collect_safe_gpus() {
    std::vector<GpuCandidate> vulkan_devs;
    std::vector<GpuCandidate> opencl_devs;
    std::vector<GpuCandidate> other_devs;
    const bool vk_ok = android_has_vulkan_1_2();
    size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        enum ggml_backend_dev_type ty = ggml_backend_dev_type(dev);
        if (ty != GGML_BACKEND_DEVICE_TYPE_GPU && ty != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        const char * name = ggml_backend_dev_name(dev);
        const char * desc = ggml_backend_dev_description(dev);
        JAK_LOG("backend dev[%zu]: name=%s desc=%s type=%d vk12=%d", i, name ? name : "?", desc ? desc : "?", (int) ty, (int) vk_ok);
        if (!name) continue;
        if (std::strstr(name, "Vulkan")) {
            if (!vk_ok) {
                JAK_LOG("skipping Vulkan (physical device < Vulkan 1.2)");
                continue; // Avoid crash on Vulkan 1.1 drivers (e.g. Adreno 630 V@415)
            }
            vulkan_devs.push_back({dev, "Vulkan"});
        } else if (std::strstr(name, "Metal") || std::strstr(name, "MTL")) {
            other_devs.push_back({dev, "Metal"});
        } else if (std::strstr(name, "OpenCL") || std::strstr(name, "GPUOpenCL")) {
            opencl_devs.push_back({dev, "OpenCL"});
        } else if (std::strstr(name, "CUDA")) {
            other_devs.push_back({dev, "CUDA"});
        } else if (std::strstr(name, "ROCm")) {
            other_devs.push_back({dev, "ROCm"});
        } else {
            other_devs.push_back({dev, std::string(name)});
        }
    }
    // Priority: Vulkan (>=1.2) / Metal / CUDA / ROCm first, then OpenCL (Adreno 630 / Vulkan 1.1), then CPU.
    std::vector<GpuCandidate> out;
    out.insert(out.end(), other_devs.begin(), other_devs.end());
    out.insert(out.end(), vulkan_devs.begin(), vulkan_devs.end());
    out.insert(out.end(), opencl_devs.begin(), opencl_devs.end());
    return out;
}

static bool has_blas_backend() {
    size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const char * name = ggml_backend_dev_name(dev);
        if (name && std::strstr(name, "BLAS")) return true;
    }
    return false;
}

extern "C" {

void * jak_llama_load(const char * model_path, int n_ctx, int n_threads) {
    if (!model_path || model_path[0] == '\0') {
        return nullptr;
    }

#if defined(__ANDROID__)
    // Persist compiled OpenCL Adreno kernel binaries alongside the model so subsequent launches load in seconds.
    if (!std::getenv("GGML_OPENCL_KERNEL_CACHE_DIR")) {
        std::string mp(model_path);
        size_t slash = mp.find_last_of('/');
        if (slash != std::string::npos) {
            std::string cache_dir = mp.substr(0, slash) + "/ocl_cache";
            ::mkdir(cache_dir.c_str(), 0755);
            ::setenv("GGML_OPENCL_KERNEL_CACHE_DIR", cache_dir.c_str(), 0);
            JAK_LOG("OpenCL kernel cache dir: %s", cache_dir.c_str());
        }
    }
#endif

    std::call_once(g_backend_once, []() {
        llama_log_set(silent_log_cb, nullptr);
        ggml_backend_load_all();
        llama_backend_init();
    });

    int ctx_sz = n_ctx > 256 ? n_ctx : 2048;
    int threads = n_threads > 0 ? n_threads : 4;

    struct Attempt {
        ggml_backend_dev_t dev; // nullptr = CPU only
        int ngl;
        std::string label;
    };
    std::vector<Attempt> attempts;
    for (auto & g : collect_safe_gpus()) {
        attempts.push_back({g.dev, 99, g.label});
    }
#if defined(__ANDROID__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    attempts.push_back({nullptr, 0, "CPU+FP16"});
#else
    attempts.push_back({nullptr, 0, has_blas_backend() ? "BLAS" : "CPU"});
#endif

    for (const auto & att : attempts) {
        JAK_LOG("trying llama_model_load backend=%s ngl=%d", att.label.c_str(), att.ngl);
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = att.ngl;
        ggml_backend_dev_t dev_list[2] = { att.dev, nullptr };
        if (att.dev) {
            mparams.devices = dev_list;
        } else {
            // Force strictly CPU device on CPU fallback so Vulkan/OpenCL are never touched
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (cpu_dev) {
                dev_list[0] = cpu_dev;
                dev_list[1] = nullptr;
                mparams.devices = dev_list;
            }
        }

        llama_model * model = llama_model_load_from_file(model_path, mparams);
        if (!model) {
            JAK_LOG("llama_model_load_from_file FAILED for backend=%s", att.label.c_str());
            continue;
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = (uint32_t) ctx_sz;
        cparams.n_batch = 512;
        cparams.n_ubatch = (att.label == "OpenCL") ? 128 : 256;
        cparams.n_threads = threads;
        cparams.n_threads_batch = threads;
        cparams.no_perf = true;
        if (att.label == "OpenCL") {
            // Adreno 6xx Flash Attention (DK=256) triggers KGSL cmdbuf aborts; standard attention is fast & rock-solid.
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            if (cparams.n_ctx > 1024) {
                cparams.n_ctx = 1024;
            }
        }

        llama_context * ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            JAK_LOG("llama_init_from_model FAILED for backend=%s", att.label.c_str());
            llama_model_free(model);
            continue;
        }

        auto sparams = llama_sampler_chain_default_params();
        sparams.no_perf = true;
        llama_sampler * smpl = llama_sampler_chain_init(sparams);
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

        auto * h = new JakLlamaHandle();
        h->model = model;
        h->ctx = ctx;
        h->smpl = smpl;
        h->n_ctx = (int) cparams.n_ctx;
        h->n_batch = (int) cparams.n_batch;
        h->backend_name = att.label;
        JAK_LOG("llama READY on backend=%s (n_ctx=%d threads=%d)", att.label.c_str(), h->n_ctx, threads);
        return h;
    }

    return nullptr;
}

const char * jak_llama_backend_name(void * raw_handle) {
    if (!raw_handle) return "CPU";
    return static_cast<JakLlamaHandle *>(raw_handle)->backend_name.c_str();
}

int jak_llama_is_compact(void * raw_handle) {
    if (!raw_handle) return 0;
    auto * h = static_cast<JakLlamaHandle *>(raw_handle);
    if (!h->model) return 0;
    char buf[256] = {};
    int n = llama_model_meta_val_str(h->model, "general.name", buf, sizeof(buf));
    if (n > 0) {
        std::string s(buf);
        for (char & c : s) {
            if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
        }
        if (s.find("compact") != std::string::npos || s.find("v4") != std::string::npos) {
            return 1;
        }
    }
    return 0;
}

static bool decode_tokens_at(llama_context * ctx, int n_batch, const llama_token * toks, int n_toks, int start_pos) {
    if (n_toks <= 0) return true;
    int chunk_cap = std::min(n_batch, n_toks);
    llama_batch batch = llama_batch_init(chunk_cap, 0, 1);
    for (int i = 0; i < n_toks; i += chunk_cap) {
        int chunk = std::min(chunk_cap, n_toks - i);
        batch.n_tokens = chunk;
        for (int j = 0; j < chunk; ++j) {
            batch.token[j]     = toks[i + j];
            batch.pos[j]       = start_pos + i + j;
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j]    = (i + j == n_toks - 1) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) {
            llama_batch_free(batch);
            return false;
        }
    }
    llama_batch_free(batch);
    return true;
}

static bool decode_tokens_all_logits(
    llama_context * ctx,
    const llama_token * toks,
    int n_toks,
    int pos0
) {
    if (n_toks <= 0) return true;
    llama_batch batch = llama_batch_init(n_toks, 0, 1);
    batch.n_tokens = n_toks;
    for (int j = 0; j < n_toks; ++j) {
        batch.token[j]     = toks[j];
        batch.pos[j]       = pos0 + j;
        batch.n_seq_id[j]  = 1;
        batch.seq_id[j][0] = 0;
        batch.logits[j]    = 1;
    }
    bool ok = (llama_decode(ctx, batch) == 0);
    llama_batch_free(batch);
    return ok;
}

static llama_token greedy_argmax_ith(llama_context * ctx, int n_vocab, int idx) {
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (!logits || n_vocab <= 0) return -1;
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return (llama_token) best;
}

static std::string ll_ascii_lower(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    }
    return out;
}

static std::string ll_trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n'
                     || s[b - 1] == '?' || s[b - 1] == '.' || s[b - 1] == ',')) --b;
    return s.substr(a, b - a);
}

static std::string ll_strip_tail(const std::string & s) {
    std::string low = ll_ascii_lower(s);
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
    return ll_trim(s.substr(0, cut));
}

static std::string ll_strip_lead(const std::string & s) {
    std::string t = ll_trim(s);
    std::string low = ll_ascii_lower(t);
    static const char * kLeads[] = {
        "mau pergi dari ", "mau ke ", "pergi dari ", "saya dari ", "aku dari ", "gua dari ", "gue dari ",
        "i am from ", "i'm from ", "im from ", "i'm at ", "im at ", "from ", "dari ", "di "
    };
    for (const char * l : kLeads) {
        size_t n = std::strlen(l);
        if (low.size() > n && low.compare(0, n, l) == 0) {
            return ll_trim(t.substr(n));
        }
    }
    return t;
}

static std::vector<llama_token> ll_tokenize(const llama_vocab * vocab, const std::string & text) {
    int n = -llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, false, true);
    if (n <= 0) return {};
    std::vector<llama_token> toks((size_t) n);
    int n2 = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), n, false, true);
    if (n2 < 0) return {};
    toks.resize((size_t) n2);
    return toks;
}

static std::string ll_tok_str(const llama_vocab * vocab, llama_token tok) {
    if (tok < 0) return {};
    char buf[256];
    int n = llama_token_to_piece(vocab, tok, buf, (int) sizeof(buf), 0, true);
    return (n > 0) ? std::string(buf, (size_t) n) : std::string();
}

static std::vector<llama_token> build_compact_line_draft_ll(
    const llama_vocab * vocab,
    const std::string & user_text,
    const std::string & gps_stop,
    const std::string & prior_o,
    const std::string & prior_d,
    llama_token first_tok,
    int max_len
) {
    if (max_len < 2 || user_text.empty() || first_tok < 0) return {};
    std::string p0 = ll_tok_str(vocab, first_tok);
    if (p0.empty() || p0.find('\n') != std::string::npos) return {};

    std::string u_clean = ll_trim(user_text);
    std::string u_low = ll_ascii_lower(u_clean);

    bool want_seat = (u_low.find("duduk") != std::string::npos || u_low.find("kursi") != std::string::npos
                      || u_low.find("seat") != std::string::npos || u_low.find("sacrifice") != std::string::npos);
    bool want_brt = (u_low.find("brt aja") != std::string::npos || u_low.find("bus only") != std::string::npos
                     || u_low.find("koridor aja") != std::string::npos || u_low.find("tanpa krl") != std::string::npos);

    std::string flags;
    if (want_brt) flags += "|B";
    if (want_seat) flags += "|S";

    std::vector<std::string> candidates;

    // 1. Multi-stop chains (`terus ke`, `lalu ke`, `terus`, `lalu`)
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
                segs.push_back(ll_trim(u_clean.substr(pos)));
                break;
            }
            segs.push_back(ll_trim(u_clean.substr(pos, next_p - pos)));
            pos = next_p + sep_len;
        }
        if (segs.size() >= 2) {
            std::vector<std::string> stops;
            std::string s0 = ll_strip_lead(segs[0]);
            std::string s0_low = ll_ascii_lower(s0);
            size_t split_p = s0_low.find(" ke ");
            if (split_p == std::string::npos) split_p = s0_low.find(" to ");
            if (split_p != std::string::npos) {
                stops.push_back(ll_trim(s0.substr(0, split_p)));
                stops.push_back(ll_trim(s0.substr(split_p + 4)));
            } else {
                stops.push_back(s0);
            }
            for (size_t i = 1; i < segs.size(); ++i) {
                std::string si = ll_strip_tail(segs[i]);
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
            std::string left = ll_strip_lead(u_clean.substr(0, p));
            std::string right = ll_strip_tail(u_clean.substr(p + std::strlen(sep)));
            size_t comma = left.find(',');
            if (comma != std::string::npos) left = ll_trim(left.substr(0, comma));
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
                std::string dst = ll_strip_tail(u_clean.substr(p + std::strlen(pref)));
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

    std::string p0_low = ll_ascii_lower(p0);
    for (const std::string & raw_c : candidates) {
        std::vector<std::string> variants = {raw_c};
        std::string c_low = ll_ascii_lower(raw_c);
        if (c_low.size() >= p0_low.size() && c_low.compare(0, p0_low.size(), p0_low) == 0) {
            variants.insert(variants.begin(), p0 + raw_c.substr(p0_low.size()));
        }
        variants.push_back(c_low);
        for (const std::string & v : variants) {
            auto toks = ll_tokenize(vocab, v);
            if (toks.size() >= 2 && toks[0] == first_tok) {
                if ((int) toks.size() > max_len) toks.resize((size_t) max_len);
                return toks;
            }
        }
    }
    return {};
}

static bool ensure_prefix_cached(JakLlamaHandle * h, const char * prefix_ptr, size_t prefix_bytes) {
    if (!h || !prefix_ptr || prefix_bytes == 0) return false;
    if (h->cached_prefix.size() == prefix_bytes &&
        std::memcmp(h->cached_prefix.data(), prefix_ptr, prefix_bytes) == 0 &&
        !h->cached_state.empty()) {
        return true;
    }
    const llama_vocab * vocab = llama_model_get_vocab(h->model);
    int np = -llama_tokenize(vocab, prefix_ptr, (int32_t) prefix_bytes, nullptr, 0, false, true);
    if (np <= 0 || np >= h->n_ctx - 64) return false;
    std::vector<llama_token> ptoks((size_t) np);
    if (llama_tokenize(vocab, prefix_ptr, (int32_t) prefix_bytes, ptoks.data(), np, false, true) < 0) return false;
    llama_memory_clear(llama_get_memory(h->ctx), true);
    if (!decode_tokens_at(h->ctx, h->n_batch, ptoks.data(), np, 0)) return false;
    size_t sz = llama_state_seq_get_size(h->ctx, 0);
    if (sz == 0 || sz > 64u * 1024u * 1024u) return false;
    std::vector<uint8_t> snap(sz);
    size_t got = llama_state_seq_get_data(h->ctx, snap.data(), snap.size(), 0);
    if (got == 0) return false;
    snap.resize(got);
    h->cached_prefix.assign(prefix_ptr, prefix_bytes);
    h->cached_n_tokens = np;
    h->cached_state = std::move(snap);
    JAK_LOG("cached system prefix: %d tokens (%.1f MiB)", np, got / (1024.0 * 1024.0));
    return true;
}

int jak_llama_warmup_prefix(void * raw_handle, const char * prefix) {
    if (!raw_handle || !prefix || prefix[0] == '\0') return 0;
    auto * h = static_cast<JakLlamaHandle *>(raw_handle);
    return ensure_prefix_cached(h, prefix, std::strlen(prefix)) ? 1 : 0;
}

int jak_llama_complete(
    void * raw_handle,
    const char * prompt,
    int max_tokens,
    int stop_on_tool_close,
    char * out_buf,
    int out_cap
) {
    if (!raw_handle || !prompt || !out_buf || out_cap <= 1) {
        return -1;
    }
    auto * h = static_cast<JakLlamaHandle *>(raw_handle);
    const llama_vocab * vocab = llama_model_get_vocab(h->model);

    llama_sampler_reset(h->smpl);

    // stop_on_tool_close: 2 = ultra-fast tool boilerplate jump mode (prefill <parameter=origin>\n,
    // jump directly to <parameter=destination>\n after origin newline, then peek 1 token after
    // destination: stop immediately if </function>, or continue decoding if <parameter=waypoints>/time/brt_only!).
    bool fast_jump = (stop_on_tool_close == 2);
    static const char * kOriginPrefix = "<tool_call>\n<function=find_route>\n<parameter=origin>\n";
    static const char * kDestJump     = "\n</parameter>\n<parameter=destination>\n";
    static const char * kParamEnd     = "\n</parameter>\n";
    static const char * kFnClose      = "</function>\n</tool_call>";

    std::string full_prompt(prompt);
    if (fast_jump) {
        full_prompt.append(kOriginPrefix);
    }
    const char * prompt_cstr = full_prompt.c_str();
    const size_t prompt_len = full_prompt.size();
    int n_prompt = 0;
    bool used_prefix_cache = false;
    std::vector<llama_token> fed_tokens_after_cache;

    // Cache the 100% static system+tools prefix (everything through "follow-ups.") so EVERY turn
    // (including Turn 1 after background warmup!) gets a 100% cache hit!
    const char * static_end = std::strstr(prompt_cstr, "follow-ups.");
    size_t static_prefix_bytes = 0;
    if (static_end != nullptr) {
        static_prefix_bytes = (size_t) (static_end - prompt_cstr) + 11; // include "follow-ups."
    } else if (const char * sys_end = std::strstr(prompt_cstr, "<|im_end|>\n")) {
        static_prefix_bytes = (size_t) (sys_end - prompt_cstr) + 11;
    }
    if (static_prefix_bytes > 32 && static_prefix_bytes < prompt_len) {
        if (ensure_prefix_cached(h, prompt_cstr, static_prefix_bytes)) {
            const char * suffix = prompt_cstr + static_prefix_bytes;
            size_t suffix_bytes = prompt_len - static_prefix_bytes;
            int ns = -llama_tokenize(vocab, suffix, (int32_t) suffix_bytes, nullptr, 0, false, true);
            if (ns > 0 && h->cached_n_tokens + ns < h->n_ctx - 16) {
                std::vector<llama_token> stoks((size_t) ns);
                if (llama_tokenize(vocab, suffix, (int32_t) suffix_bytes, stoks.data(), ns, false, true) >= 0) {
                    llama_memory_clear(llama_get_memory(h->ctx), true);
                    if (llama_state_seq_set_data(h->ctx, h->cached_state.data(), h->cached_state.size(), 0) > 0) {
                        if (decode_tokens_at(h->ctx, h->n_batch, stoks.data(), ns, h->cached_n_tokens)) {
                            n_prompt = h->cached_n_tokens + ns;
                            used_prefix_cache = true;
                            fed_tokens_after_cache = std::move(stoks);
                        }
                    }
                }
            }
        }
    }

    if (!used_prefix_cache) {
        llama_memory_clear(llama_get_memory(h->ctx), true);
        n_prompt = -llama_tokenize(vocab, prompt_cstr, (int32_t) prompt_len, nullptr, 0, false, true);
        if (n_prompt <= 0) {
            return -2;
        }
        if (n_prompt >= h->n_ctx - 16) {
            return -3;
        }

        std::vector<llama_token> tokens((size_t) n_prompt);
        if (llama_tokenize(vocab, prompt_cstr, (int32_t) prompt_len, tokens.data(), (int32_t) tokens.size(), false, true) < 0) {
            return -4;
        }

        if (!decode_tokens_at(h->ctx, h->n_batch, tokens.data(), n_prompt, 0)) {
            return -5;
        }
        fed_tokens_after_cache = std::move(tokens);
    }

    // Mode 3 (Compact 1-line protocol): 1-Shot Lossless Prompt-Lookup Speculative Verification!
    // Verifies the entire `origin|dest[|flags]` line in ONE batched llama_decode (2-3x faster on CPU+FP16!)
    // with 100% bit-exact greedy argmax rollback via h->cached_state on any mismatch.
    if (stop_on_tool_close == 3) {
        std::string user_text_only, gps_stop, prior_o, prior_d;
        size_t u_pos = full_prompt.find("<|im_start|>user\n");
        if (u_pos != std::string::npos) {
            size_t u_start = u_pos + 17;
            size_t u_end = full_prompt.find("<|im_end|>", u_start);
            if (u_end != std::string::npos) user_text_only = full_prompt.substr(u_start, u_end - u_start);
        }
        size_t gp = full_prompt.find("GPS: \"");
        if (gp != std::string::npos) {
            size_t ge = full_prompt.find('"', gp + 6);
            if (ge != std::string::npos) gps_stop = full_prompt.substr(gp + 6, ge - (gp + 6));
        }
        size_t po = full_prompt.find("Prior: origin=\"");
        if (po != std::string::npos) {
            size_t poe = full_prompt.find('"', po + 15);
            if (poe != std::string::npos) prior_o = full_prompt.substr(po + 15, poe - (po + 15));
            size_t pd = full_prompt.find("destination=\"", poe);
            if (pd != std::string::npos) {
                size_t pde = full_prompt.find('"', pd + 13);
                if (pde != std::string::npos) prior_d = full_prompt.substr(pd + 13, pde - (pd + 13));
            }
        }

        std::string out;
        out.reserve(128);
        int limit = std::min(max_tokens > 0 ? max_tokens : 40, h->n_ctx - n_prompt - 4);
        int cur_pos = n_prompt;
        const int n_vocab = llama_vocab_n_tokens(vocab);
        llama_token cur_tok = llama_sampler_sample(h->smpl, h->ctx, -1);

        if (cur_tok >= 0 && !llama_vocab_is_eog(vocab, cur_tok)) {
            auto draft = build_compact_line_draft_ll(vocab, user_text_only, gps_stop, prior_o, prior_d, cur_tok,
                                                     std::min(limit, 24));
            if (draft.size() >= 2 && cur_pos + (int) draft.size() < h->n_ctx - 4) {
                const int L = (int) draft.size();
                if (decode_tokens_all_logits(h->ctx, draft.data(), L, cur_pos)) {
                    int accepted = 1;
                    llama_token next_tok = -1;
                    for (int j = 0; j < L; ++j) {
                        llama_token pj = greedy_argmax_ith(h->ctx, n_vocab, j);
                        next_tok = pj;
                        if (j + 1 < L) {
                            if (pj == draft[(size_t) (j + 1)]) {
                                accepted = j + 2;
                            } else {
                                break;
                            }
                        }
                    }
                    for (int j = 0; j < accepted; ++j) {
                        out.append(ll_tok_str(vocab, draft[(size_t) j]));
                    }
                    bool done_now = (next_tok < 0 || llama_vocab_is_eog(vocab, next_tok));
                    if (!done_now) {
                        std::string ns = ll_tok_str(vocab, next_tok);
                        size_t nl = ns.find('\n');
                        if (nl != std::string::npos) {
                            if (nl > 0) out.append(ns.data(), nl);
                            done_now = true;
                        }
                    }
                    JAK_LOG("spec draft=%d accepted=%d done=%d", L, accepted, done_now ? 1 : 0);
                    if (done_now) {
                        cur_tok = -1; // 100% done in 2 batched llama_decode calls!
                    } else if (accepted == L) {
                        cur_pos += L;
                        cur_tok = next_tok;
                    } else {
                        // Partial mismatch with remaining tokens: restore clean prefix snapshot and replay exact accepted prefix!
                        int base_pos = 0;
                        bool restored = false;
                        if (used_prefix_cache && !h->cached_state.empty()) {
                            llama_memory_clear(llama_get_memory(h->ctx), true);
                            if (llama_state_seq_set_data(h->ctx, h->cached_state.data(), h->cached_state.size(), 0) > 0) {
                                base_pos = h->cached_n_tokens;
                                restored = true;
                            }
                        }
                        if (!restored) {
                            llama_memory_clear(llama_get_memory(h->ctx), true);
                            base_pos = 0;
                        }
                        std::vector<llama_token> replay;
                        replay.reserve(fed_tokens_after_cache.size() + (size_t) accepted);
                        replay.insert(replay.end(), fed_tokens_after_cache.begin(), fed_tokens_after_cache.end());
                        replay.insert(replay.end(), draft.begin(), draft.begin() + accepted);
                        if (decode_tokens_at(h->ctx, h->n_batch, replay.data(), (int) replay.size(), base_pos)) {
                            cur_pos = base_pos + (int) replay.size();
                            cur_tok = next_tok;
                        } else {
                            cur_tok = -1;
                        }
                    }
                }
            }
        }

        llama_batch next = llama_batch_init(1, 0, 1);
        for (int step = 0; step < limit && cur_tok >= 0 && cur_pos < h->n_ctx - 2; ++step) {
            if (llama_vocab_is_eog(vocab, cur_tok)) break;
            std::string piece_str = ll_tok_str(vocab, cur_tok);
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
            next.n_tokens = 1;
            next.token[0] = cur_tok;
            next.pos[0] = cur_pos++;
            next.n_seq_id[0] = 1;
            next.seq_id[0][0] = 0;
            next.logits[0] = 1;
            if (llama_decode(h->ctx, next) != 0) break;
            cur_tok = llama_sampler_sample(h->smpl, h->ctx, -1);
        }
        llama_batch_free(next);

        int copy_len = (int) std::min(out.size(), (size_t) (out_cap - 1));
        std::memcpy(out_buf, out.data(), (size_t) copy_len);
        out_buf[copy_len] = '\0';
        return copy_len;
    }

    std::string out;
    out.reserve(512);
    if (fast_jump) {
        out.append(kOriginPrefix);
    }
    int limit = std::min(max_tokens > 0 ? max_tokens : 96, h->n_ctx - n_prompt - 4);
    int cur_pos = n_prompt;
    bool jumped_to_dest = false;
    std::string cur_field;
    cur_field.reserve(64);

    std::vector<llama_token> dest_jump_toks;
    std::vector<llama_token> param_end_toks;
    if (fast_jump) {
        int nj = -llama_tokenize(vocab, kDestJump, (int32_t) std::strlen(kDestJump), nullptr, 0, false, true);
        if (nj > 0) {
            dest_jump_toks.resize((size_t) nj);
            llama_tokenize(vocab, kDestJump, (int32_t) std::strlen(kDestJump), dest_jump_toks.data(), nj, false, true);
        }
        int ne = -llama_tokenize(vocab, kParamEnd, (int32_t) std::strlen(kParamEnd), nullptr, 0, false, true);
        if (ne > 0) {
            param_end_toks.resize((size_t) ne);
            llama_tokenize(vocab, kParamEnd, (int32_t) std::strlen(kParamEnd), param_end_toks.data(), ne, false, true);
        }
    }

    llama_batch next = llama_batch_init(1, 0, 1);
    for (int step = 0; step < limit; ++step) {
        llama_token tok = llama_sampler_sample(h->smpl, h->ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }
        char piece[256];
        int n = llama_token_to_piece(vocab, tok, piece, (int) sizeof(piece), 0, true);
        std::string piece_str(n > 0 ? piece : "", n > 0 ? (size_t) n : 0);

        if (fast_jump) {
            // Check if the current parameter value ended (newline or '<' starting </parameter>)
            size_t end_pos = piece_str.find_first_of("\n<");
            if (end_pos != std::string::npos) {
                if (end_pos > 0) {
                    cur_field.append(piece_str.data(), end_pos);
                }
                // Trim trailing whitespace from field
                while (!cur_field.empty() && (cur_field.back() == ' ' || cur_field.back() == '\r' || cur_field.back() == '\n')) {
                    cur_field.pop_back();
                }
                if (!jumped_to_dest) {
                    out.append(cur_field);
                    out.append(kDestJump);
                    cur_field.clear();
                    jumped_to_dest = true;
                    // Batch-decode the closing + next parameter tag in one parallel call!
                    std::vector<llama_token> jbatch;
                    if (end_pos > 0) {
                        // Also feed the partial value token before the jump tag
                        std::string partial = piece_str.substr(0, end_pos) + kDestJump;
                        int npj = -llama_tokenize(vocab, partial.c_str(), (int32_t) partial.size(), nullptr, 0, false, true);
                        if (npj > 0) {
                            jbatch.resize((size_t) npj);
                            llama_tokenize(vocab, partial.c_str(), (int32_t) partial.size(), jbatch.data(), npj, false, true);
                        }
                    } else {
                        jbatch = dest_jump_toks;
                    }
                    if (!jbatch.empty()) {
                        if (!decode_tokens_at(h->ctx, h->n_batch, jbatch.data(), (int) jbatch.size(), cur_pos)) {
                            break;
                        }
                        cur_pos += (int) jbatch.size();
                    }
                    continue;
                } else {
                    // Destination finished — batch-decode "\n</parameter>\n" and peek 1 token:
                    // if next token closes </function>, stop immediately (same speed as v1!);
                    // if next token starts another <parameter=... (e.g. waypoints/time/brt_only), switch to normal decode!
                    out.append(cur_field);
                    out.append(kParamEnd);
                    cur_field.clear();

                    std::vector<llama_token> ebatch;
                    if (end_pos > 0) {
                        std::string partial = piece_str.substr(0, end_pos) + kParamEnd;
                        int npe = -llama_tokenize(vocab, partial.c_str(), (int32_t) partial.size(), nullptr, 0, false, true);
                        if (npe > 0) {
                            ebatch.resize((size_t) npe);
                            llama_tokenize(vocab, partial.c_str(), (int32_t) partial.size(), ebatch.data(), npe, false, true);
                        }
                    } else {
                        ebatch = param_end_toks;
                    }
                    bool has_extra_param = false;
                    if (!ebatch.empty() && decode_tokens_at(h->ctx, h->n_batch, ebatch.data(), (int) ebatch.size(), cur_pos)) {
                        cur_pos += (int) ebatch.size();
                        llama_token peek_tok = llama_sampler_sample(h->smpl, h->ctx, -1);
                        if (!llama_vocab_is_eog(vocab, peek_tok)) {
                            char pbuf[128];
                            int pn = llama_token_to_piece(vocab, peek_tok, pbuf, (int) sizeof(pbuf), 0, true);
                            std::string pstr(pn > 0 ? pbuf : "", pn > 0 ? (size_t) pn : 0);
                            if (pstr.find("</") == std::string::npos && pstr.find("function") == std::string::npos) {
                                // Model wants to emit an extra parameter (e.g. <parameter=waypoints>)!
                                has_extra_param = true;
                                fast_jump = false;
                                out.append(pstr);
                                next.n_tokens = 1;
                                next.token[0] = peek_tok;
                                next.pos[0] = cur_pos++;
                                next.n_seq_id[0] = 1;
                                next.seq_id[0][0] = 0;
                                next.logits[0] = 1;
                                if (llama_decode(h->ctx, next) != 0) {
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
            // Safety cap: if a single parameter runs past 14 tokens without newline, let normal flow finish
            if (cur_field.size() > 80) {
                out.append(cur_field);
                break;
            }
        } else {
            out.append(piece_str);
            if (out.find("<|im_end|>") != std::string::npos) {
                size_t pos = out.find("<|im_end|>");
                out.resize(pos);
                break;
            }
            if (stop_on_tool_close == 3 && out.find('\n') != std::string::npos) {
                size_t pos = out.find('\n');
                out.resize(pos);
                break;
            }
            if (stop_on_tool_close == 1 && out.find("</tool_call>") != std::string::npos) {
                break;
            }
        }

        next.n_tokens = 1;
        next.token[0] = tok;
        next.pos[0] = cur_pos++;
        next.n_seq_id[0] = 1;
        next.seq_id[0][0] = 0;
        next.logits[0] = 1;
        if (llama_decode(h->ctx, next) != 0) {
            break;
        }
    }
    llama_batch_free(next);

    int copy_len = (int) std::min(out.size(), (size_t) (out_cap - 1));
    std::memcpy(out_buf, out.data(), (size_t) copy_len);
    out_buf[copy_len] = '\0';
    return copy_len;
}

void jak_llama_free(void * raw_handle) {
    if (!raw_handle) {
        return;
    }
    auto * h = static_cast<JakLlamaHandle *>(raw_handle);
    if (h->smpl) llama_sampler_free(h->smpl);
    if (h->ctx) llama_free(h->ctx);
    if (h->model) llama_model_free(h->model);
    delete h;
}

} // extern "C"
