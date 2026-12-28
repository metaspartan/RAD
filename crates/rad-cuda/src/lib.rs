#![allow(non_camel_case_types)]

pub mod comm;

include!(concat!(env!("OUT_DIR"), "/cuda_ffi.rs"));

extern "C" {
    pub fn cudaDeviceGetStreamPriorityRange(least: *mut i32, greatest: *mut i32) -> CudaError;
    pub fn cudaStreamCreateWithPriority(s: *mut CudaStream, flags: u32, priority: i32) -> CudaError;
}

#[derive(Debug)]
pub struct CudaFail(pub CudaError);

impl std::fmt::Display for CudaFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cuda error rc={}", self.0)
    }
}

impl std::error::Error for CudaFail {}

impl From<CudaError> for CudaFail {
    fn from(e: CudaError) -> Self {
        CudaFail(e)
    }
}

pub struct CudaBuf {
    pub ptr: *mut core::ffi::c_void,
    pub len: usize,
}
unsafe impl Send for CudaBuf {}
unsafe impl Sync for CudaBuf {}

impl CudaBuf {
    pub fn new(bytes: usize) -> Result<Self, CudaError> {
        let alloc_bytes = bytes.max(16);
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { cudaMalloc(&mut ptr, alloc_bytes) };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        Ok(Self { ptr, len: alloc_bytes })
    }

    pub fn new_managed(bytes: usize) -> Result<Self, CudaError> {
        let alloc_bytes = bytes.max(16);
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { cudaMallocManaged(&mut ptr, alloc_bytes, CUDA_MEM_ATTACH_GLOBAL) };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        Ok(Self { ptr, len: alloc_bytes })
    }

    pub fn copy_from(&mut self, host: &[u8], stream: Option<CudaStream>) -> Result<(), CudaError> {
        self.copy_from_offset(0, host, stream)
    }

    pub fn copy_from_offset(&mut self, byte_off: usize, host: &[u8], stream: Option<CudaStream>) -> Result<(), CudaError> {
        assert!(byte_off + host.len() <= self.len);
        let dst = unsafe { (self.ptr as *mut u8).add(byte_off) as *mut core::ffi::c_void };
        let rc = match stream {
            Some(s) => unsafe {
                cudaMemcpyAsync(dst, host.as_ptr() as _, host.len(), CUDA_MEMCPY_HOST_TO_DEVICE, s)
            },
            None => unsafe {
                cudaMemcpy(dst, host.as_ptr() as _, host.len(), CUDA_MEMCPY_HOST_TO_DEVICE)
            },
        };
        if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
    }

    pub fn copy_to_host(&self, out: &mut [u8]) -> Result<(), CudaError> {
        assert!(out.len() <= self.len);
        let rc = unsafe {
            cudaMemcpy(out.as_mut_ptr() as _, self.ptr, out.len(), CUDA_MEMCPY_DEVICE_TO_HOST)
        };
        if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
    }

    pub fn zero_async(&mut self, stream: CudaStream) -> Result<(), CudaError> {
        let rc = unsafe { cudaMemsetAsync(self.ptr, 0, self.len, stream) };
        if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
    }
}

impl Drop for CudaBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { cudaFree(self.ptr) };
        }
    }
}

pub struct CudaPinnedBuf {
    pub ptr: *mut core::ffi::c_void,
    pub len: usize,
}
unsafe impl Send for CudaPinnedBuf {}
unsafe impl Sync for CudaPinnedBuf {}

impl CudaPinnedBuf {
    pub fn new(bytes: usize) -> Result<Self, CudaError> {
        let alloc_bytes = bytes.max(16);
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { cudaHostAlloc(&mut ptr, alloc_bytes, CUDA_HOST_ALLOC_MAPPED) };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        Ok(Self { ptr, len: alloc_bytes })
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }

    pub fn as_f32_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, self.len / 4) }
    }

    pub fn as_f32_slice_mut(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.len / 4) }
    }
}

impl Drop for CudaPinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { cudaFreeHost(self.ptr) };
        }
    }
}

pub struct CudaCapturedGraph {
    pub exec: *mut core::ffi::c_void,
    pub stream: CudaStream,
}
unsafe impl Send for CudaCapturedGraph {}

impl CudaCapturedGraph {
    pub unsafe fn capture(f: impl FnOnce(CudaStream)) -> Result<Self, CudaError> {
        let _ = cudaDeviceSynchronize();
        let mut s = std::ptr::null_mut();
        let rc = cudaStreamCreateWithFlags(&mut s, CUDA_STREAM_NON_BLOCKING);
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        let rc = cudaStreamBeginCapture(s, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL);
        if rc != CUDA_SUCCESS {
            cudaStreamDestroy(s);
            return Err(rc);
        }
        f(s);
        let mut g = std::ptr::null_mut();
        let rc = cudaStreamEndCapture(s, &mut g);
        if rc != CUDA_SUCCESS {
            cudaStreamDestroy(s);
            return Err(rc);
        }
        let mut exec = std::ptr::null_mut();
        let rc = cudaGraphInstantiateWithFlags(&mut exec, g, 0);
        cudaGraphDestroy(g);
        cudaStreamDestroy(s);
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        Ok(Self { exec, stream: std::ptr::null_mut() })
    }

    pub fn launch(&self) -> Result<(), CudaError> {
        let rc = unsafe { cudaGraphLaunch(self.exec, self.stream) };
        if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
    }

    pub fn launch_on(&self, stream: CudaStream) -> Result<(), CudaError> {
        let rc = unsafe { cudaGraphLaunch(self.exec, stream) };
        if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
    }

    pub fn sync(&self) -> Result<(), CudaError> {
        let rc = unsafe { cudaStreamSynchronize(self.stream) };
        if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
    }
}

impl Drop for CudaCapturedGraph {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                cudaGraphExecDestroy(self.exec);
            }
            if !self.stream.is_null() {
                cudaStreamDestroy(self.stream);
            }
        }
    }
}

pub struct CudaAuxStream {
    pub stream: CudaStream,
    ev_fork: CudaEvent,
    ev_join: CudaEvent,
}
unsafe impl Send for CudaAuxStream {}
unsafe impl Sync for CudaAuxStream {}

impl CudaAuxStream {
    pub fn new() -> Result<Self, CudaError> {
        let mut stream = std::ptr::null_mut();
        let hi_prio = std::env::var("RAD_AUX_HI_PRIO").map(|v| v == "1").unwrap_or(false);
        let rc = if hi_prio {
            let mut lo: i32 = 0;
            let mut hi: i32 = 0;
            let prc = unsafe { cudaDeviceGetStreamPriorityRange(&mut lo, &mut hi) };
            if prc == CUDA_SUCCESS && hi != lo {
                let r = unsafe { cudaStreamCreateWithPriority(&mut stream, CUDA_STREAM_NON_BLOCKING, hi) };
                if r == CUDA_SUCCESS {
                    r
                } else {
                    unsafe { cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING) }
                }
            } else {
                unsafe { cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING) }
            }
        } else {
            unsafe { cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING) }
        };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        let mut ev_fork = std::ptr::null_mut();
        let rc = unsafe { cudaEventCreateWithFlags(&mut ev_fork, CUDA_EVENT_DISABLE_TIMING) };
        if rc != CUDA_SUCCESS {
            unsafe { cudaStreamDestroy(stream) };
            return Err(rc);
        }
        let mut ev_join = std::ptr::null_mut();
        let rc = unsafe { cudaEventCreateWithFlags(&mut ev_join, CUDA_EVENT_DISABLE_TIMING) };
        if rc != CUDA_SUCCESS {
            unsafe {
                cudaEventDestroy(ev_fork);
                cudaStreamDestroy(stream);
            }
            return Err(rc);
        }
        Ok(Self { stream, ev_fork, ev_join })
    }

    pub unsafe fn fork(&self, main_stream: CudaStream) {
        cudaEventRecord(self.ev_fork, main_stream);
        cudaStreamWaitEvent(self.stream, self.ev_fork, 0);
    }

    pub unsafe fn join(&self, main_stream: CudaStream) {
        cudaEventRecord(self.ev_join, self.stream);
        cudaStreamWaitEvent(main_stream, self.ev_join, 0);
    }

    pub unsafe fn record_join_event(&self) -> *mut core::ffi::c_void {
        cudaEventRecord(self.ev_join, self.stream);
        self.ev_join
    }
}

impl Drop for CudaAuxStream {
    fn drop(&mut self) {
        unsafe {
            if !self.ev_join.is_null() {
                cudaEventDestroy(self.ev_join);
            }
            if !self.ev_fork.is_null() {
                cudaEventDestroy(self.ev_fork);
            }
            if !self.stream.is_null() {
                cudaStreamDestroy(self.stream);
            }
        }
    }
}

pub fn device_count() -> Result<i32, CudaError> {
    let mut n = 0i32;
    let rc = unsafe { cudaGetDeviceCount(&mut n) };
    if rc == CUDA_SUCCESS { Ok(n) } else { Err(rc) }
}

pub fn set_device(dev: i32) -> Result<(), CudaError> {
    let _ = unsafe { cudaSetDeviceFlags(CUDA_DEVICE_SCHEDULE_SPIN | CUDA_DEVICE_MAP_HOST) };
    let rc = unsafe { cudaSetDevice(dev) };
    if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
}

pub fn sync_stream(stream: CudaStream) -> Result<(), CudaError> {
    let rc = unsafe { cudaStreamSynchronize(stream) };
    if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
}

pub fn sync_device() -> Result<(), CudaError> {
    let rc = unsafe { cudaDeviceSynchronize() };
    if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
}

pub unsafe fn copy_d2d_async(
    dst: *mut core::ffi::c_void,
    src: *const core::ffi::c_void,
    bytes: usize,
    stream: CudaStream,
) -> Result<(), CudaError> {
    if bytes == 0 {
        return Ok(());
    }
    let rc = cudaMemcpyAsync(dst, src, bytes, 3, stream);
    if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
}

pub fn mem_info() -> Result<(usize, usize), CudaError> {
    let mut free = 0usize;
    let mut total = 0usize;
    let rc = unsafe { cudaMemGetInfo(&mut free, &mut total) };
    if rc == CUDA_SUCCESS { Ok((free, total)) } else { Err(rc) }
}
