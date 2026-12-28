//! Safe Rust FFI wrapper over our in-process `jak_llama.cpp` (`llama.cpp`) and
//! `jak_coreml.mm` (Apple Neural Engine CoreML) backends.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;

#[cfg(jak_has_llama)]
unsafe extern "C" {
    fn jak_llama_load(model_path: *const c_char, n_ctx: c_int, n_threads: c_int) -> *mut c_void;
    fn jak_llama_backend_name(handle: *mut c_void) -> *const c_char;
    fn jak_llama_is_compact(handle: *mut c_void) -> c_int;
    fn jak_llama_has_lora(handle: *mut c_void) -> c_int;
    fn jak_llama_lora_version(handle: *mut c_void) -> *const c_char;
    fn jak_llama_reload_lora(handle: *mut c_void, lora_path: *const c_char, medusa_path: *const c_char) -> c_int;
    fn jak_llama_warmup_prefix(handle: *mut c_void, prefix: *const c_char) -> c_int;
    fn jak_llama_complete(
        handle: *mut c_void,
        prompt: *const c_char,
        max_tokens: c_int,
        stop_on_tool_close: c_int,
        out_buf: *mut c_char,
        out_cap: c_int,
    ) -> c_int;
    fn jak_llama_free(handle: *mut c_void);
}

#[cfg(jak_has_coreml)]
unsafe extern "C" {
    fn jak_coreml_load(bundle_dir: *const c_char) -> *mut c_void;
    fn jak_coreml_backend_name(handle: *mut c_void) -> *const c_char;
    fn jak_coreml_is_compact(handle: *mut c_void) -> c_int;
    fn jak_coreml_warmup_prefix(handle: *mut c_void, prefix: *const c_char) -> c_int;
    fn jak_coreml_complete(
        handle: *mut c_void,
        prompt: *const c_char,
        max_tokens: c_int,
        mode: c_int,
        out_buf: *mut c_char,
        out_cap: c_int,
    ) -> c_int;
    fn jak_coreml_free(handle: *mut c_void);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackendKind {
    #[cfg(jak_has_llama)]
    Llama,
    #[cfg(jak_has_coreml)]
    CoreMl,
    #[cfg(not(any(jak_has_llama, jak_has_coreml)))]
    None,
}

pub struct EmbeddedLlm {
    #[cfg(any(jak_has_llama, jak_has_coreml))]
    ptr: *mut c_void,
    #[allow(dead_code)]
    kind: BackendKind,
    pub model_name: String,
    pub backend_name: String,
    pub is_compact: bool,
    pub has_lora: bool,
    pub lora_version: String,
}

unsafe impl Send for EmbeddedLlm {}

impl EmbeddedLlm {
    pub fn compiled_in() -> bool {
        cfg!(any(jak_has_llama, jak_has_coreml))
    }

    #[cfg(any(jak_has_llama, jak_has_coreml))]
    pub fn load(model_path: &Path, n_ctx: i32, n_threads: i32) -> Result<Self, String> {
        let model_name = model_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Qwen3.5-0.8B")
            .to_string();

        #[cfg(jak_has_coreml)]
        if model_path.is_dir() && model_path.join("chunk_a.mlmodelc").exists() {
            let c_path = CString::new(model_path.to_string_lossy().as_bytes())
                .map_err(|e| format!("invalid path: {e}"))?;
            let ptr = unsafe { jak_coreml_load(c_path.as_ptr()) };
            if ptr.is_null() {
                return Err(format!("jak_coreml_load failed for {}", model_path.display()));
            }
            let backend_name = unsafe {
                let p = jak_coreml_backend_name(ptr);
                if p.is_null() {
                    "ANE".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            let is_compact = unsafe { jak_coreml_is_compact(ptr) != 0 };
            return Ok(Self {
                ptr,
                kind: BackendKind::CoreMl,
                model_name,
                backend_name,
                is_compact,
                has_lora: false,
                lora_version: String::new(),
            });
        }

        #[cfg(jak_has_llama)]
        {
            if !model_path.is_file() {
                return Err(format!("GGUF not found: {}", model_path.display()));
            }
            let c_path = CString::new(model_path.to_string_lossy().as_bytes())
                .map_err(|e| format!("invalid path: {e}"))?;
            let ptr = unsafe { jak_llama_load(c_path.as_ptr(), n_ctx, n_threads) };
            if ptr.is_null() {
                return Err(format!("llama_model_load_from_file failed for {}", model_path.display()));
            }
            let backend_name = unsafe {
                let p = jak_llama_backend_name(ptr);
                if p.is_null() {
                    "CPU".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            let is_compact = unsafe { jak_llama_is_compact(ptr) != 0 };
            let has_lora = unsafe { jak_llama_has_lora(ptr) != 0 };
            let lora_version = unsafe {
                let p = jak_llama_lora_version(ptr);
                if p.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Ok(Self {
                ptr,
                kind: BackendKind::Llama,
                model_name,
                backend_name,
                is_compact,
                has_lora,
                lora_version,
            });
        }

        #[allow(unreachable_code)]
        Err(format!("No compiled LLM backend supports {}", model_path.display()))
    }

    #[cfg(not(any(jak_has_llama, jak_has_coreml)))]
    pub fn load(_model_path: &Path, _n_ctx: i32, _n_threads: i32) -> Result<Self, String> {
        Err("jak-llm built without embedded llama.cpp or CoreML".to_string())
    }

    #[cfg(any(jak_has_llama, jak_has_coreml))]
    pub fn reload_lora(&mut self, lora_path: &Path, medusa_path: Option<&Path>) -> bool {
        match self.kind {
            #[cfg(jak_has_llama)]
            BackendKind::Llama => {
                let Ok(c_lora) = CString::new(lora_path.to_string_lossy().as_bytes()) else {
                    return false;
                };
                let c_med = medusa_path
                    .and_then(|p| CString::new(p.to_string_lossy().as_bytes()).ok());
                let med_ptr = c_med.as_ref().map(|c| c.as_ptr()).unwrap_or(std::ptr::null());
                let ok = unsafe { jak_llama_reload_lora(self.ptr, c_lora.as_ptr(), med_ptr) != 0 };
                if ok {
                    self.is_compact = unsafe { jak_llama_is_compact(self.ptr) != 0 };
                    self.has_lora = unsafe { jak_llama_has_lora(self.ptr) != 0 };
                    self.lora_version = unsafe {
                        let p = jak_llama_lora_version(self.ptr);
                        if p.is_null() {
                            String::new()
                        } else {
                            CStr::from_ptr(p).to_string_lossy().into_owned()
                        }
                    };
                }
                ok
            }
            #[cfg(jak_has_coreml)]
            BackendKind::CoreMl => false,
        }
    }

    #[cfg(not(any(jak_has_llama, jak_has_coreml)))]
    pub fn reload_lora(&mut self, _lora_path: &Path, _medusa_path: Option<&Path>) -> bool {
        false
    }

    #[cfg(any(jak_has_llama, jak_has_coreml))]
    pub fn warmup_prefix(&mut self, prefix: &str) -> bool {
        let Ok(c_prefix) = CString::new(prefix) else {
            return false;
        };
        match self.kind {
            #[cfg(jak_has_llama)]
            BackendKind::Llama => unsafe { jak_llama_warmup_prefix(self.ptr, c_prefix.as_ptr()) != 0 },
            #[cfg(jak_has_coreml)]
            BackendKind::CoreMl => unsafe { jak_coreml_warmup_prefix(self.ptr, c_prefix.as_ptr()) != 0 },
        }
    }

    #[cfg(not(any(jak_has_llama, jak_has_coreml)))]
    pub fn warmup_prefix(&mut self, _prefix: &str) -> bool {
        false
    }

    #[cfg(any(jak_has_llama, jak_has_coreml))]
    pub fn complete_mode(&mut self, prompt: &str, max_tokens: i32, mode: i32) -> Result<String, String> {
        let c_prompt = CString::new(prompt).map_err(|e| format!("prompt NUL: {e}"))?;
        let mut buf = vec![0u8; 8192];
        let n = match self.kind {
            #[cfg(jak_has_llama)]
            BackendKind::Llama => unsafe {
                jak_llama_complete(
                    self.ptr,
                    c_prompt.as_ptr(),
                    max_tokens,
                    mode,
                    buf.as_mut_ptr() as *mut c_char,
                    buf.len() as c_int,
                )
            },
            #[cfg(jak_has_coreml)]
            BackendKind::CoreMl => unsafe {
                jak_coreml_complete(
                    self.ptr,
                    c_prompt.as_ptr(),
                    max_tokens,
                    mode,
                    buf.as_mut_ptr() as *mut c_char,
                    buf.len() as c_int,
                )
            },
        };
        if n < 0 {
            return Err(format!("embedded LLM complete failed (code {n})"));
        }
        buf.truncate(n as usize);
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    #[cfg(any(jak_has_llama, jak_has_coreml))]
    pub fn complete(&mut self, prompt: &str, max_tokens: i32, stop_on_tool_close: bool) -> Result<String, String> {
        self.complete_mode(prompt, max_tokens, if stop_on_tool_close { 1 } else { 0 })
    }

    #[cfg(not(any(jak_has_llama, jak_has_coreml)))]
    pub fn complete_mode(&mut self, _prompt: &str, _max_tokens: i32, _mode: i32) -> Result<String, String> {
        Err("jak-llm built without embedded LLM".to_string())
    }

    #[cfg(not(any(jak_has_llama, jak_has_coreml)))]
    pub fn complete(&mut self, _prompt: &str, _max_tokens: i32, _stop_on_tool_close: bool) -> Result<String, String> {
        Err("jak-llm built without embedded LLM".to_string())
    }
}

#[cfg(any(jak_has_llama, jak_has_coreml))]
impl Drop for EmbeddedLlm {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            match self.kind {
                #[cfg(jak_has_llama)]
                BackendKind::Llama => unsafe { jak_llama_free(self.ptr) },
                #[cfg(jak_has_coreml)]
                BackendKind::CoreMl => unsafe { jak_coreml_free(self.ptr) },
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}
