//! Safe Rust FFI wrapper over our in-process `jak_llama.cpp` static `llama.cpp` bridge.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;

#[cfg(jak_has_llama)]
unsafe extern "C" {
    fn jak_llama_load(model_path: *const c_char, n_ctx: c_int, n_threads: c_int) -> *mut c_void;
    fn jak_llama_backend_name(handle: *mut c_void) -> *const c_char;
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

pub struct EmbeddedLlm {
    #[cfg(jak_has_llama)]
    ptr: *mut c_void,
    pub model_name: String,
    pub backend_name: String,
}

unsafe impl Send for EmbeddedLlm {}

impl EmbeddedLlm {
    pub fn compiled_in() -> bool {
        cfg!(jak_has_llama)
    }

    #[cfg(jak_has_llama)]
    pub fn load(model_path: &Path, n_ctx: i32, n_threads: i32) -> Result<Self, String> {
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
        let model_name = model_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Qwen3.5-0.8B")
            .to_string();
        Ok(Self {
            ptr,
            model_name,
            backend_name,
        })
    }

    #[cfg(not(jak_has_llama))]
    pub fn load(_model_path: &Path, _n_ctx: i32, _n_threads: i32) -> Result<Self, String> {
        Err("jak-llm built without embedded llama.cpp".to_string())
    }

    #[cfg(jak_has_llama)]
    pub fn warmup_prefix(&mut self, prefix: &str) -> bool {
        let Ok(c_prefix) = CString::new(prefix) else {
            return false;
        };
        unsafe { jak_llama_warmup_prefix(self.ptr, c_prefix.as_ptr()) != 0 }
    }

    #[cfg(not(jak_has_llama))]
    pub fn warmup_prefix(&mut self, _prefix: &str) -> bool {
        false
    }

    #[cfg(jak_has_llama)]
    pub fn complete_mode(&mut self, prompt: &str, max_tokens: i32, mode: i32) -> Result<String, String> {
        let c_prompt = CString::new(prompt).map_err(|e| format!("prompt NUL: {e}"))?;
        let mut buf = vec![0u8; 8192];
        let n = unsafe {
            jak_llama_complete(
                self.ptr,
                c_prompt.as_ptr(),
                max_tokens,
                mode,
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as c_int,
            )
        };
        if n < 0 {
            return Err(format!("jak_llama_complete failed (code {n})"));
        }
        buf.truncate(n as usize);
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    #[cfg(jak_has_llama)]
    pub fn complete(&mut self, prompt: &str, max_tokens: i32, stop_on_tool_close: bool) -> Result<String, String> {
        self.complete_mode(prompt, max_tokens, if stop_on_tool_close { 1 } else { 0 })
    }

    #[cfg(not(jak_has_llama))]
    pub fn complete_mode(&mut self, _prompt: &str, _max_tokens: i32, _mode: i32) -> Result<String, String> {
        Err("jak-llm built without embedded llama.cpp".to_string())
    }

    #[cfg(not(jak_has_llama))]
    pub fn complete(&mut self, _prompt: &str, _max_tokens: i32, _stop_on_tool_close: bool) -> Result<String, String> {
        Err("jak-llm built without embedded llama.cpp".to_string())
    }
}

#[cfg(jak_has_llama)]
impl Drop for EmbeddedLlm {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { jak_llama_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
