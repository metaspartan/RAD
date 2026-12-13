use anyhow::{bail, Result};
use rad_hip::{
    hipMemcpy, hipMemcpyAsync, hipStreamCreate, hipStreamSynchronize, DevBuf, HipStream,
    HIP_MEMCPY_DEVICE_TO_DEVICE, HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_SUCCESS,
};

pub fn dev_alloc(bytes: usize) -> Result<DevBuf> {
    DevBuf::new(bytes.max(16)).map_err(|e| anyhow::anyhow!("hipMalloc({bytes}) rc={e}"))
}

pub fn create_stream() -> Result<HipStream> {
    let mut s: HipStream = std::ptr::null_mut();
    let rc = unsafe { hipStreamCreate(&mut s) };
    if rc != HIP_SUCCESS {
        bail!("hipStreamCreate rc={rc}");
    }
    Ok(s)
}

pub fn hip_stream_sync(s: HipStream) -> Result<()> {
    let rc = unsafe { hipStreamSynchronize(s) };
    if rc != HIP_SUCCESS {
        bail!("hipStreamSynchronize rc={rc}");
    }
    Ok(())
}

pub fn hip_memcpy_h2d(dst: *mut core::ffi::c_void, src: *const u8, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let rc = unsafe { hipMemcpy(dst, src as *const core::ffi::c_void, bytes, HIP_MEMCPY_HOST_TO_DEVICE) };
    if rc != HIP_SUCCESS {
        bail!("hipMemcpy H2D rc={rc}");
    }
    Ok(())
}

pub fn hip_memcpy_d2h(dst: *mut u8, src: *const core::ffi::c_void, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let rc = unsafe { hipMemcpy(dst as *mut core::ffi::c_void, src, bytes, HIP_MEMCPY_DEVICE_TO_HOST) };
    if rc != HIP_SUCCESS {
        bail!("hipMemcpy D2H rc={rc}");
    }
    Ok(())
}

pub fn hip_memcpy_d2d(
    stream: HipStream,
    dst: *mut core::ffi::c_void,
    src: *const core::ffi::c_void,
    bytes: usize,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let rc = unsafe { hipMemcpyAsync(dst, src, bytes, HIP_MEMCPY_DEVICE_TO_DEVICE, stream) };
    if rc != HIP_SUCCESS {
        bail!("hipMemcpyAsync D2D rc={rc}");
    }
    Ok(())
}

pub fn matmul_chunked(
    lin: &rad_core::weights::GpuLinear,
    stream: HipStream,
    x: *const f32,
    q8: *mut core::ffi::c_void,
    y: *mut f32,
    n_rows: usize,
) -> Result<()> {
    let chunk = 32768usize;
    let mut off = 0usize;
    while off < n_rows {
        let take = (n_rows - off).min(chunk);
        let xp = unsafe { x.add(off * lin.n_in) };
        let yp = unsafe { y.add(off * lin.n_out) };
        lin.matmul(stream, xp, q8, yp, take)?;
        off += take;
    }
    Ok(())
}
