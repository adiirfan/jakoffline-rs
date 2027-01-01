use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(jak_has_llama)");
    println!("cargo::rustc-check-cfg=cfg(jak_has_coreml)");
    println!("cargo:rerun-if-changed=cpp/jak_llama.cpp");
    println!("cargo:rerun-if-changed=cpp/jak_coreml.mm");
    println!("cargo:rerun-if-env-changed=JAK_LLAMA_SRC");
    println!("cargo:rerun-if-env-changed=JAK_LLAMA_BUILD");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target = env::var("TARGET").unwrap_or_default();
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let ws_root = manifest_dir.parent().unwrap().parent().unwrap().to_path_buf();

    let llama_src = env::var("JAK_LLAMA_SRC")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let mac_src = PathBuf::from(env::var("HOME").unwrap_or_default()).join("src/llama.cpp-latest");
            if mac_src.is_dir() {
                mac_src
            } else {
                PathBuf::from("/home/debian/llama.cpp-latest")
            }
        });

    let default_build_name = match target_os.as_str() {
        "android" => "llama-build-android",
        "ios" => {
            if target.contains("sim") {
                "llama-build-ios-sim"
            } else {
                "llama-build-ios-device"
            }
        }
        "linux" => "llama-build-linux",
        _ => "llama-build-host",
    };

    let llama_build = env::var("JAK_LLAMA_BUILD")
        .map(PathBuf::from)
        .unwrap_or_else(|_| ws_root.join("third_party").join(default_build_name));

    let lib_llama = llama_build.join("src/libllama.a");
    println!("cargo:rerun-if-changed={}", lib_llama.display());
    if !lib_llama.exists() || !llama_src.join("include/llama.h").exists() {
        println!(
            "cargo:warning=jak-llm: embedded llama.cpp not found at {} (src {}); building without in-process GGUF",
            lib_llama.display(),
            llama_src.display()
        );
        return;
    }

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("cpp/jak_llama.cpp")
        .include(llama_src.join("include"))
        .include(llama_src.join("ggml/include"))
        .flag_if_supported("-std=c++17")
        .warnings(false);

    if target_os == "android" {
        build.cpp_set_stdlib(None);
        build.flag_if_supported("-march=armv8.2-a+fp16");
    }
    build.compile("jak_llama_bridge");

    if target_os == "ios" || target_os == "macos" {
        let mut cm = cc::Build::new();
        cm.cpp(true)
            .file("cpp/jak_coreml.mm")
            .include(llama_src.join("include"))
            .include(llama_src.join("ggml/include"))
            .flag("-std=c++17")
            .flag("-fobjc-arc")
            .warnings(false);
        cm.compile("jak_coreml_bridge");
        println!("cargo:rustc-cfg=jak_has_coreml");
    }

    println!("cargo:rustc-cfg=jak_has_llama");
    println!("cargo:rustc-link-search=native={}", llama_build.join("src").display());
    println!("cargo:rustc-link-search=native={}", llama_build.join("ggml/src").display());

    let vulkan_dir = llama_build.join("ggml/src/ggml-vulkan");
    let has_vulkan = vulkan_dir.join("libggml-vulkan.a").exists();
    if has_vulkan {
        println!("cargo:rustc-link-search=native={}", vulkan_dir.display());
    }

    let opencl_dir = llama_build.join("ggml/src/ggml-opencl");
    let has_opencl = opencl_dir.join("libggml-opencl.a").exists();
    let opencl_dl_dir = ws_root.join("third_party/opencl-dl-lib");
    let has_opencl_dl = opencl_dl_dir.join("libopencl_dl.a").exists();
    if has_opencl {
        println!("cargo:rustc-link-search=native={}", opencl_dir.display());
        if has_opencl_dl {
            println!("cargo:rustc-link-search=native={}", opencl_dl_dir.display());
        } else {
            println!("cargo:rustc-link-search=native=/home/debian/llamacpp-android/opencl/lib");
        }
    }

    let metal_dir = llama_build.join("ggml/src/ggml-metal");
    let has_metal = metal_dir.join("libggml-metal.a").exists();
    if has_metal {
        println!("cargo:rustc-link-search=native={}", metal_dir.display());
    }

    let blas_dir = llama_build.join("ggml/src/ggml-blas");
    let has_blas = blas_dir.join("libggml-blas.a").exists();
    if has_blas {
        println!("cargo:rustc-link-search=native={}", blas_dir.display());
    }

    println!("cargo:rustc-link-lib=static=llama");
    println!("cargo:rustc-link-lib=static=ggml");
    if has_vulkan {
        println!("cargo:rustc-link-lib=static=ggml-vulkan");
    }
    if has_opencl {
        println!("cargo:rustc-link-lib=static=ggml-opencl");
    }
    if has_metal {
        println!("cargo:rustc-link-lib=static=ggml-metal");
    }
    if has_blas {
        println!("cargo:rustc-link-lib=static=ggml-blas");
    }
    println!("cargo:rustc-link-lib=static=ggml-cpu");
    println!("cargo:rustc-link-lib=static=ggml-base");

    match target_os.as_str() {
        "android" => {
            if has_vulkan {
                println!("cargo:rustc-link-lib=vulkan");
            }
            if has_opencl {
                if has_opencl_dl {
                    println!("cargo:rustc-link-lib=static=opencl_dl");
                } else {
                    println!("cargo:rustc-link-lib=OpenCL");
                }
            }
            println!("cargo:rustc-link-lib=c++_static");
            println!("cargo:rustc-link-lib=c++abi");
            println!("cargo:rustc-link-lib=log");
        }
        "ios" | "macos" => {
            println!("cargo:rustc-link-lib=c++");
            if has_metal {
                println!("cargo:rustc-link-lib=framework=Metal");
                println!("cargo:rustc-link-lib=framework=MetalKit");
            }
            println!("cargo:rustc-link-lib=framework=CoreML");
            println!("cargo:rustc-link-lib=framework=Accelerate");
            println!("cargo:rustc-link-lib=framework=Foundation");
        }
        "linux" => {
            if has_vulkan {
                println!("cargo:rustc-link-lib=vulkan");
            }
            println!("cargo:rustc-link-lib=stdc++");
            println!("cargo:rustc-link-lib=pthread");
            println!("cargo:rustc-link-lib=dl");
            println!("cargo:rustc-link-lib=m");
        }
        _ => {}
    }
}
