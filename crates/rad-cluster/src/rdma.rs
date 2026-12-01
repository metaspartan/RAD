use anyhow::{anyhow, Result};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RdmaEndpointInfo {
    pub qpn: u32,
    pub psn: u32,
    pub rkey: u32,
    pub addr: u64,
    pub gid: [u8; 16],
}

impl RdmaEndpointInfo {
    pub fn to_bytes(&self) -> [u8; 36] {
        let mut out = [0u8; 36];
        out[0..4].copy_from_slice(&self.qpn.to_le_bytes());
        out[4..8].copy_from_slice(&self.psn.to_le_bytes());
        out[8..12].copy_from_slice(&self.rkey.to_le_bytes());
        out[12..20].copy_from_slice(&self.addr.to_le_bytes());
        out[20..36].copy_from_slice(&self.gid);
        out
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        if b.len() < 36 {
            return Err(anyhow!("short rdma handshake info"));
        }
        let mut gid = [0u8; 16];
        gid.copy_from_slice(&b[20..36]);
        Ok(Self {
            qpn: u32::from_le_bytes(b[0..4].try_into().unwrap()),
            psn: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            rkey: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            addr: u64::from_le_bytes(b[12..20].try_into().unwrap()),
            gid,
        })
    }
}

#[cfg(rad_has_ibverbs)]
mod sys {
    use super::RdmaEndpointInfo;
    use std::ffi::c_void;

    extern "C" {
        pub fn rad_cluster_rdma_init(
            local_ipv4: *const u8,
            buf_bytes: usize,
            out_info: *mut RdmaEndpointInfo,
        ) -> *mut c_void;
        pub fn rad_cluster_rdma_connect(
            handle: *mut c_void,
            remote_info: *const RdmaEndpointInfo,
        ) -> i32;
        pub fn rad_cluster_rdma_exchange(
            handle: *mut c_void,
            n_bytes: u32,
            tag: u32,
            out_imm: *mut u32,
        ) -> i32;
        pub fn rad_cluster_rdma_send_ptr(handle: *mut c_void) -> *mut u8;
        pub fn rad_cluster_rdma_recv_ptr(handle: *mut c_void) -> *mut u8;
        pub fn rad_cluster_rdma_close(handle: *mut c_void);
    }
}

pub struct RdmaChannel {
    #[cfg(rad_has_ibverbs)]
    handle: *mut std::ffi::c_void,
    buf_bytes: usize,
    pub local_info: RdmaEndpointInfo,
}

unsafe impl Send for RdmaChannel {}

impl RdmaChannel {
    pub fn is_compiled() -> bool {
        if std::env::var("RAD_CLUSTER_NO_RDMA")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
        {
            return false;
        }
        cfg!(rad_has_ibverbs)
    }

    #[cfg(rad_has_ibverbs)]
    pub fn init(local_ipv4: Option<[u8; 4]>, buf_bytes: usize) -> Option<Self> {
        if !Self::is_compiled() {
            return None;
        }
        let mut info = RdmaEndpointInfo::default();
        let ip_ptr = local_ipv4
            .as_ref()
            .map(|a| a.as_ptr())
            .unwrap_or(std::ptr::null());
        let handle = unsafe { sys::rad_cluster_rdma_init(ip_ptr, buf_bytes, &mut info) };
        if handle.is_null() {
            return None;
        }
        Some(Self {
            handle,
            buf_bytes,
            local_info: info,
        })
    }

    #[cfg(not(rad_has_ibverbs))]
    pub fn init(_local_ipv4: Option<[u8; 4]>, _buf_bytes: usize) -> Option<Self> {
        None
    }

    #[cfg(rad_has_ibverbs)]
    pub fn connect(&mut self, remote: &RdmaEndpointInfo) -> Result<()> {
        let rc = unsafe { sys::rad_cluster_rdma_connect(self.handle, remote) };
        if rc != 0 {
            return Err(anyhow!("rad_cluster_rdma_connect failed rc={rc}"));
        }
        Ok(())
    }

    #[cfg(not(rad_has_ibverbs))]
    pub fn connect(&mut self, _remote: &RdmaEndpointInfo) -> Result<()> {
        Err(anyhow!("rdma not compiled"))
    }

    pub fn buf_bytes(&self) -> usize {
        self.buf_bytes
    }

    #[cfg(rad_has_ibverbs)]
    pub fn send_buf_mut(&mut self) -> &mut [u8] {
        unsafe {
            let ptr = sys::rad_cluster_rdma_send_ptr(self.handle);
            std::slice::from_raw_parts_mut(ptr, self.buf_bytes)
        }
    }

    #[cfg(not(rad_has_ibverbs))]
    pub fn send_buf_mut(&mut self) -> &mut [u8] {
        &mut []
    }

    #[cfg(rad_has_ibverbs)]
    pub fn recv_buf(&self) -> &[u8] {
        unsafe {
            let ptr = sys::rad_cluster_rdma_recv_ptr(self.handle);
            std::slice::from_raw_parts(ptr, self.buf_bytes)
        }
    }

    #[cfg(not(rad_has_ibverbs))]
    pub fn recv_buf(&self) -> &[u8] {
        &[]
    }

    #[cfg(rad_has_ibverbs)]
    pub fn exchange(&mut self, n_bytes: usize, tag: u32) -> Result<u32> {
        if n_bytes > self.buf_bytes {
            return Err(anyhow!("rdma payload {n_bytes} exceeds buf {}", self.buf_bytes));
        }
        let mut imm: u32 = 0;
        let rc = unsafe { sys::rad_cluster_rdma_exchange(self.handle, n_bytes as u32, tag, &mut imm) };
        if rc != 0 {
            return Err(anyhow!("rad_cluster_rdma_exchange failed rc={rc}"));
        }
        Ok(imm)
    }

    #[cfg(not(rad_has_ibverbs))]
    pub fn exchange(&mut self, _n_bytes: usize, _tag: u32) -> Result<u32> {
        Err(anyhow!("rdma not compiled"))
    }
}

impl Drop for RdmaChannel {
    fn drop(&mut self) {
        #[cfg(rad_has_ibverbs)]
        unsafe {
            if !self.handle.is_null() {
                sys::rad_cluster_rdma_close(self.handle);
                self.handle = std::ptr::null_mut();
            }
        }
    }
}
