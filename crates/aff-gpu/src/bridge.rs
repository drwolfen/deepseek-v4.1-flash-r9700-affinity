//! Safe RAII bridge wrappers for C++ `AffReader`, `Codebook`, `HostExpertPool`,
//! GPU instrumentation counters, route trace, xrank check, and UI log bridge.

use crate::sys::{
    cbuf_to_string, global_api, AffCppCodebook, AffCppHostPool, AffCppReader, AffHostPoolStats,
    AffUiSinkFn, AffUiTeardownFn, GpuApi,
};
use crate::GpuError;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::NonNull;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpsLayoutSizes {
    pub dense_ops: usize,
    pub batch_ops: usize,
    pub compress_args: usize,
    pub index_args: usize,
    pub pos_draw: usize,
}

pub fn ops_layout_sizes() -> Result<OpsLayoutSizes, GpuError> {
    let api = global_api().ok_or(GpuError::NotLinked)?;
    let mut out = OpsLayoutSizes::default();
    unsafe {
        (api.ops_layout_sizes)(
            &mut out.dense_ops,
            &mut out.batch_ops,
            &mut out.compress_args,
            &mut out.index_args,
            &mut out.pos_draw,
        );
    }
    Ok(out)
}

pub fn xrank_compared() -> u64 {
    global_api().map_or(0, |api| unsafe { (api.xrank_compared)() })
}

pub fn block_timed() -> bool {
    global_api().map_or_else(aff_core::block_timed, |api| unsafe { (api.block_timed)() })
}

pub fn drain_ns_now() -> u64 {
    global_api().map_or_else(aff_core::drain_ns_now, |api| unsafe { (api.drain_ns_now)() })
}

pub fn drain_count() -> u64 {
    global_api().map_or_else(
        || aff_core::drain_count().load(std::sync::atomic::Ordering::Relaxed),
        |api| unsafe { (api.drain_count)() },
    )
}

pub fn drain_max_ns() -> u64 {
    global_api().map_or_else(
        || aff_core::drain_max_ns().load(std::sync::atomic::Ordering::Relaxed),
        |api| unsafe { (api.drain_max_ns)() },
    )
}

pub fn drain_slow() -> u64 {
    global_api().map_or_else(
        || aff_core::drain_slow().load(std::sync::atomic::Ordering::Relaxed),
        |api| unsafe { (api.drain_slow)() },
    )
}

pub fn drain_max_at() -> u64 {
    global_api().map_or_else(
        || aff_core::drain_max_at().load(std::sync::atomic::Ordering::Relaxed),
        |api| unsafe { (api.drain_max_at)() },
    )
}

pub fn drain_reset_peaks() {
    if let Some(api) = global_api() {
        unsafe { (api.drain_reset_peaks)() };
    }
}

pub fn block_site_count() -> usize {
    global_api().map_or(0, |api| unsafe { (api.block_site_count)() })
}

pub fn block_site_read(idx: usize, reset_max: bool) -> (String, u64, u64, u64) {
    let Some(api) = global_api() else {
        return (String::new(), 0, 0, 0);
    };
    let mut ct = 0u64;
    let mut ns = 0u64;
    let mut mx = 0u64;
    let name_ptr = unsafe { (api.block_site_read)(idx, &mut ct, &mut ns, &mut mx, reset_max) };
    let name = if name_ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(name_ptr) }
            .to_string_lossy()
            .into_owned()
    };
    (name, ct, ns, mx)
}

pub fn route_trace_open(path: &str, n_layer: u32, n_expert: u32, k: u32) -> Result<bool, GpuError> {
    let api = global_api().ok_or(GpuError::NotLinked)?;
    let cp = CString::new(path).map_err(|_| GpuError::InvalidArg("nul in path".into()))?;
    Ok(unsafe { (api.route_trace_open)(cp.as_ptr(), n_layer, n_expert, k) })
}

pub fn route_trace_resident(layer: u32, experts: &[u32]) {
    if let Some(api) = global_api() {
        unsafe { (api.route_trace_resident)(layer, experts.as_ptr(), experts.len() as u32) };
    }
}

pub fn ui_set_bridge(sink: Option<AffUiSinkFn>, teardown: Option<AffUiTeardownFn>) {
    if let Some(api) = global_api() {
        unsafe { (api.ui_set_bridge)(sink, teardown) };
    }
}

pub fn env_cache_freeze(on: bool) {
    if let Some(api) = global_api() {
        unsafe { (api.env_cache_freeze)(on) };
    }
}

pub struct CppReaderHandle {
    ptr: NonNull<AffCppReader>,
    api: &'static GpuApi,
}

unsafe impl Send for CppReaderHandle {}
unsafe impl Sync for CppReaderHandle {}

impl CppReaderHandle {
    pub fn open(path: &str) -> Result<Self, GpuError> {
        let api = global_api().ok_or(GpuError::NotLinked)?;
        Self::open_with_api(api, path)
    }

    pub fn open_with_api(api: &'static GpuApi, path: &str) -> Result<Self, GpuError> {
        let cp = CString::new(path).map_err(|_| GpuError::InvalidArg("nul in path".into()))?;
        let mut err = [0 as c_char; 512];
        let raw = unsafe { (api.reader_open)(cp.as_ptr(), err.as_mut_ptr(), err.len()) };
        match NonNull::new(raw) {
            Some(ptr) => Ok(Self { ptr, api }),
            None => Err(GpuError::Api(cbuf_to_string(&err))),
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const AffCppReader {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_cpp_ptr(&self) -> *const c_void {
        unsafe { (self.api.reader_as_cpp)(self.ptr.as_ptr()) }
    }

    pub fn set_profile_override(&mut self, prof: &[f32]) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = unsafe {
            (self.api.reader_set_profile_override)(
                self.ptr.as_ptr(),
                prof.as_ptr(),
                prof.len() as u64,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn release_cache(&self) -> u64 {
        unsafe { (self.api.reader_release_cache)(self.ptr.as_ptr()) }
    }
}

impl Drop for CppReaderHandle {
    fn drop(&mut self) {
        unsafe { (self.api.reader_free)(self.ptr.as_ptr()) };
    }
}

pub struct CppCodebookHandle {
    ptr: NonNull<AffCppCodebook>,
    api: &'static GpuApi,
}

unsafe impl Send for CppCodebookHandle {}
unsafe impl Sync for CppCodebookHandle {}

impl CppCodebookHandle {
    pub fn new(variants: u32, k: u32, pair: u32, values: &[f32]) -> Result<Self, GpuError> {
        let api = global_api().ok_or(GpuError::NotLinked)?;
        let raw = unsafe { (api.codebook_new)(variants, k, pair, values.as_ptr(), values.len()) };
        let ptr = NonNull::new(raw).ok_or(GpuError::NullHandle)?;
        Ok(Self { ptr, api })
    }

    #[inline]
    pub fn as_cpp_ptr(&self) -> *const c_void {
        unsafe { (self.api.codebook_as_cpp)(self.ptr.as_ptr()) }
    }
}

impl Drop for CppCodebookHandle {
    fn drop(&mut self) {
        unsafe { (self.api.codebook_free)(self.ptr.as_ptr()) };
    }
}

pub struct CppHostPoolHandle {
    ptr: NonNull<AffCppHostPool>,
    api: &'static GpuApi,
}

unsafe impl Send for CppHostPoolHandle {}

impl CppHostPoolHandle {
    pub fn new() -> Result<Self, GpuError> {
        let api = global_api().ok_or(GpuError::NotLinked)?;
        let raw = unsafe { (api.host_pool_new)() };
        let ptr = NonNull::new(raw).ok_or(GpuError::NullHandle)?;
        Ok(Self { ptr, api })
    }

    /// # Safety
    /// `wanted_ctx` and `tf_ctx` must remain valid during `init`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn init(
        &mut self,
        reader: &CppReaderHandle,
        budget_bytes: u64,
        wanted: Option<unsafe extern "C" fn(*mut c_void, u32, u32) -> bool>,
        wanted_ctx: *mut c_void,
        n_layer: u32,
        n_expert: u32,
        tf: Option<unsafe extern "C" fn(*mut c_void, u32, *const u8, *mut u8)>,
        tf_ctx: *mut c_void,
        out_stride: u64,
        n_stage: u64,
        reserve_bytes: u64,
    ) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 512];
        let ok = (self.api.host_pool_init)(
            self.ptr.as_ptr(),
            reader.as_ptr(),
            budget_bytes,
            wanted,
            wanted_ctx,
            n_layer,
            n_expert,
            tf,
            tf_ctx,
            out_stride,
            n_stage,
            reserve_bytes,
            err.as_mut_ptr(),
            err.len(),
        );
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn enabled(&self) -> bool {
        unsafe { (self.api.host_pool_enabled)(self.ptr.as_ptr()) }
    }

    pub fn stats(&self) -> AffHostPoolStats {
        let mut out = AffHostPoolStats::default();
        unsafe {
            let _ = (self.api.host_pool_stats)(self.ptr.as_ptr(), &mut out);
        }
        out
    }

    #[inline]
    pub fn as_cpp_ptr(&self) -> *const c_void {
        unsafe { (self.api.host_pool_as_cpp)(self.ptr.as_ptr()) }
    }

    #[inline]
    pub fn as_cpp_mut_ptr(&mut self) -> *mut c_void {
        unsafe { (self.api.host_pool_as_cpp_mut)(self.ptr.as_ptr()) }
    }
}

impl Drop for CppHostPoolHandle {
    fn drop(&mut self) {
        unsafe { (self.api.host_pool_free)(self.ptr.as_ptr()) };
    }
}
