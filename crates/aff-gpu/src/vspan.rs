//! Safe RAII wrapper for `AffVirtualSpan*` (HIP VMM reserve / commit / decommit).

use crate::sys::{cbuf_to_string, global_api, AffVirtualSpan, GpuApi};
use crate::GpuError;
use std::ffi::{c_char, c_void};
use std::ptr::NonNull;

pub struct VirtualSpanHandle {
    ptr: NonNull<AffVirtualSpan>,
    api: &'static GpuApi,
}

unsafe impl Send for VirtualSpanHandle {}

impl VirtualSpanHandle {
    pub fn new() -> Result<Self, GpuError> {
        let api = global_api().ok_or(GpuError::NotLinked)?;
        Self::new_with_api(api)
    }

    pub fn new_with_api(api: &'static GpuApi) -> Result<Self, GpuError> {
        let raw = unsafe { (api.vspan_new)() };
        let ptr = NonNull::new(raw).ok_or(GpuError::NullHandle)?;
        Ok(Self { ptr, api })
    }

    pub fn granularity_for(dev: i32) -> Result<usize, GpuError> {
        let api = global_api().ok_or(GpuError::NotLinked)?;
        Self::granularity_for_with(api, dev)
    }

    pub fn granularity_for_with(api: &GpuApi, dev: i32) -> Result<usize, GpuError> {
        let mut out = 0usize;
        let mut err = [0 as c_char; 256];
        let ok = unsafe { (api.vspan_granularity)(dev, &mut out, err.as_mut_ptr(), err.len()) };
        if ok {
            Ok(out)
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn reserve(&mut self, dev: i32, bytes: usize) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 256];
        let ok = unsafe {
            (self.api.vspan_reserve)(self.ptr.as_ptr(), dev, bytes, err.as_mut_ptr(), err.len())
        };
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    /// # Safety
    /// `zero_stream` must be null or a valid non-blocking `hipStream_t` on the span's device.
    pub unsafe fn commit_to(&mut self, bytes: usize, zero_stream: *mut c_void) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 256];
        let ok = (self.api.vspan_commit_to)(
            self.ptr.as_ptr(),
            bytes,
            zero_stream,
            err.as_mut_ptr(),
            err.len(),
        );
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    /// # Safety
    /// `zero_stream` must be null or a valid non-blocking `hipStream_t` on the span's device.
    pub unsafe fn commit_segments(
        &mut self,
        target_bytes: usize,
        seg_bytes: usize,
        zero_stream: *mut c_void,
    ) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 256];
        let ok = (self.api.vspan_commit_segments)(
            self.ptr.as_ptr(),
            target_bytes,
            seg_bytes,
            zero_stream,
            err.as_mut_ptr(),
            err.len(),
        );
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn decommit_to(&mut self, bytes: usize) -> Result<(), GpuError> {
        let mut err = [0 as c_char; 256];
        let ok = unsafe {
            (self.api.vspan_decommit_to)(self.ptr.as_ptr(), bytes, err.as_mut_ptr(), err.len())
        };
        if ok {
            Ok(())
        } else {
            Err(GpuError::Api(cbuf_to_string(&err)))
        }
    }

    pub fn ptr(&self) -> *mut c_void {
        unsafe { (self.api.vspan_ptr)(self.ptr.as_ptr()) }
    }

    pub fn reserved(&self) -> usize {
        unsafe { (self.api.vspan_reserved)(self.ptr.as_ptr()) }
    }

    pub fn committed(&self) -> usize {
        unsafe { (self.api.vspan_committed)(self.ptr.as_ptr()) }
    }

    pub fn granularity(&self) -> usize {
        unsafe { (self.api.vspan_granularity_bytes)(self.ptr.as_ptr()) }
    }

    pub fn segment_count(&self) -> usize {
        unsafe { (self.api.vspan_segment_count)(self.ptr.as_ptr()) }
    }

    pub fn release(&mut self) {
        unsafe { (self.api.vspan_release)(self.ptr.as_ptr()) }
    }
}

impl Drop for VirtualSpanHandle {
    fn drop(&mut self) {
        unsafe {
            (self.api.vspan_free)(self.ptr.as_ptr());
        }
    }
}
