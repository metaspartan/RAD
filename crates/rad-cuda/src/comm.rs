use core::ffi::{c_char, c_void};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RadRdmaInfo {
    qpn: u32,
    psn: u32,
    rkey: u32,
    addr: u64,
    gid: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RadRdmaDualInfo {
    n_rails: u32,
    has_ctrl: u32,
    has_cmd: u32,
    pad0: u32,
    rail: [RadRdmaInfo; 2],
    ctrl_rail: RadRdmaInfo,
    cmd_rail: RadRdmaInfo,
}

extern "C" {
    fn rad_rdma_init_dual(dev0: *const c_char, dev1: *const c_char, buf_bytes: usize, local_info: *mut RadRdmaDualInfo) -> *mut c_void;
    fn rad_rdma_connect_dual(handle: *mut c_void, remote_info: *const RadRdmaDualInfo) -> i32;
    fn rad_rdma_num_rails(handle: *mut c_void) -> i32;
    fn rad_rdma_send_dptr_slot(handle: *mut c_void, slot: i32) -> *mut c_void;
    fn rad_rdma_recv_dptr_slot(handle: *mut c_void, slot: i32) -> *mut c_void;
    fn rad_rdma_send_hptr_slot(handle: *mut c_void, slot: i32) -> *mut c_void;
    fn rad_rdma_recv_hptr_slot(handle: *mut c_void, slot: i32) -> *mut c_void;
    fn rad_rdma_drain_slot(handle: *mut c_void, slot: i32) -> i32;
    fn rad_rdma_exchange_mapped_slot(handle: *mut c_void, n_bytes: i32, slot: i32) -> i32;
    fn rad_rdma_ctrl_send_hptr(handle: *mut c_void, slot: i32) -> *mut c_void;
    fn rad_rdma_ctrl_recv_hptr(handle: *mut c_void, slot: i32) -> *mut c_void;
    fn rad_rdma_ctrl_drain_slot(handle: *mut c_void, slot: i32) -> i32;
    fn rad_rdma_ctrl_exchange_slot(handle: *mut c_void, n_bytes: i32, slot: i32) -> i32;
    fn rad_rdma_cmd_active(handle: *mut c_void) -> i32;
    fn rad_rdma_cmd_write(handle: *mut c_void, data: *const u8, n_bytes: i32) -> i32;
    fn rad_rdma_cmd_recv_chunk(handle: *mut c_void, out_buf: *mut u8, max_bytes: i32) -> i32;
    fn rad_rdma_ring_active(handle: *mut c_void) -> i32;
    fn rad_rdma_ring_enqueue(handle: *mut c_void, slot: i32, n_bytes: i32, stream: crate::CudaStream);
    fn rad_rdma_ring_exchange_inline(
        handle: *mut c_void,
        src_dptr: *const c_void,
        dst_dptr: *mut c_void,
        n_bytes: i32,
        stream: crate::CudaStream,
    );
    fn rad_rdma_close(handle: *mut c_void);
}

pub struct Tp2Comm {
    pub rank: usize,
    pub weights_rank: usize,
    stream: Option<TcpStream>,
    peer_buf: Vec<f32>,
    rdma: *mut c_void,
    arg_seq: usize,
    rs_slot: usize,
    cmd_active: bool,
    cmd_rx_buf: [u8; 4096],
    cmd_rx_pos: usize,
    cmd_rx_len: usize,
}

unsafe impl Send for Tp2Comm {}

impl Drop for Tp2Comm {
    fn drop(&mut self) {
        if !self.rdma.is_null() {
            unsafe { rad_rdma_close(self.rdma) };
            self.rdma = std::ptr::null_mut();
        }
    }
}

impl Tp2Comm {
    pub fn single() -> Self {
        Self {
            rank: 0,
            weights_rank: 0,
            stream: None,
            peer_buf: Vec::new(),
            rdma: std::ptr::null_mut(),
            arg_seq: 0,
            rs_slot: 0,
            cmd_active: false,
            cmd_rx_buf: [0u8; 4096],
            cmd_rx_pos: 0,
            cmd_rx_len: 0,
        }
    }

    pub fn connect(rank: usize, addr: &str) -> std::io::Result<Self> {
        let mut s = if rank == 0 {
            let listener = TcpListener::bind(addr)?;
            let (conn, _) = listener.accept()?;
            conn
        } else {
            let mut last_err = None;
            let mut connected = None;
            for _ in 0..400 {
                match TcpStream::connect(addr) {
                    Ok(c) => {
                        connected = Some(c);
                        break;
                    }
                    Err(e) => {
                        last_err = Some(e);
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            }
            match connected {
                Some(c) => c,
                None => return Err(last_err.unwrap()),
            }
        };
        s.set_nodelay(true)?;

        let mut rdma_handle: *mut c_void = std::ptr::null_mut();
        let dev0 = b"rocep1s0f1\0";
        let dev1 = b"roceP2p1s0f1\0";
        let mut local_info = RadRdmaDualInfo::default();
        let h = unsafe {
            rad_rdma_init_dual(
                dev0.as_ptr() as *const c_char,
                dev1.as_ptr() as *const c_char,
                52 * 1024 * 1024,
                &mut local_info,
            )
        };
        let local_ok: u8 = if h.is_null() { 0 } else { 1 };
        let mut peer_ok = [0u8; 1];
        if rank == 0 {
            s.write_all(&[local_ok])?;
            s.read_exact(&mut peer_ok)?;
        } else {
            s.read_exact(&mut peer_ok)?;
            s.write_all(&[local_ok])?;
        }
        if local_ok == 1 && peer_ok[0] == 1 {
            let info_sz = std::mem::size_of::<RadRdmaDualInfo>();
            let local_bytes = unsafe { std::slice::from_raw_parts(&local_info as *const RadRdmaDualInfo as *const u8, info_sz) };
            let mut remote_info = RadRdmaDualInfo::default();
            let remote_bytes = unsafe { std::slice::from_raw_parts_mut(&mut remote_info as *mut RadRdmaDualInfo as *mut u8, info_sz) };
            if rank == 0 {
                s.write_all(local_bytes)?;
                s.read_exact(remote_bytes)?;
            } else {
                s.read_exact(remote_bytes)?;
                s.write_all(local_bytes)?;
            }
            let rc = unsafe { rad_rdma_connect_dual(h, &remote_info) };
            let ready = [if rc == 0 { 1u8 } else { 0u8 }];
            let mut peer_ready = [0u8; 1];
            if rank == 0 {
                s.write_all(&ready)?;
                s.read_exact(&mut peer_ready)?;
            } else {
                s.read_exact(&mut peer_ready)?;
                s.write_all(&ready)?;
            }
            if ready[0] == 1 && peer_ready[0] == 1 {
                rdma_handle = h;
                let n_rails = unsafe { rad_rdma_num_rails(h) };
                let ring_on = unsafe { rad_rdma_ring_active(h) };
                let ctrl_on = if unsafe { !rad_rdma_ctrl_send_hptr(h, 0).is_null() } { 1 } else { 0 };
                let cmd_on = unsafe { rad_rdma_cmd_active(h) };
                if rank == 0 {
                    if n_rails == 2 {
                        println!("[rdma] ConnectX-7 RoCE v2 connected (dual-rail 200GbE: rocep1s0f1 + roceP2p1s0f1, ring={ring_on}, ctrl={ctrl_on}, cmd={cmd_on})");
                    } else {
                        println!("[rdma] ConnectX-7 RoCE v2 connected (rocep1s0f1, ring={ring_on}, ctrl={ctrl_on}, cmd={cmd_on})");
                    }
                }
            } else {
                unsafe { rad_rdma_close(h) };
            }
        } else if !h.is_null() {
            unsafe { rad_rdma_close(h) };
        }

        let cmd_active = !rdma_handle.is_null() && unsafe { rad_rdma_cmd_active(rdma_handle) != 0 };
        Ok(Self {
            rank,
            weights_rank: 0,
            stream: Some(s),
            peer_buf: Vec::with_capacity(65536),
            rdma: rdma_handle,
            arg_seq: 0,
            rs_slot: 0,
            cmd_active,
            cmd_rx_buf: [0u8; 4096],
            cmd_rx_pos: 0,
            cmd_rx_len: 0,
        })
    }

    pub fn next_rs_slot(&mut self) -> usize {
        let s = self.rs_slot;
        self.rs_slot ^= 1;
        s
    }

    pub fn world_size(&self) -> usize {
        if self.stream.is_some() { 2 } else { 1 }
    }

    pub fn is_weights_owner(&self) -> bool {
        self.world_size() <= 1 || self.rank == self.weights_rank
    }

    pub fn set_weights_rank(&mut self, wr: usize) {
        self.weights_rank = wr.min(self.world_size().saturating_sub(1));
    }

    pub fn set_nodelay(&self, nodelay: bool) {
        if let Some(ref s) = self.stream {
            let _ = s.set_nodelay(nodelay);
        }
    }

    pub fn send_bytes(&mut self, data: &[u8]) -> std::io::Result<()> {
        let Some(ref mut s) = self.stream else {
            return Ok(());
        };
        let len = (data.len() as u64).to_le_bytes();
        s.write_all(&len)?;
        s.write_all(data)?;
        Ok(())
    }

    pub fn recv_bytes(&mut self) -> std::io::Result<Vec<u8>> {
        let Some(ref mut s) = self.stream else {
            return Ok(Vec::new());
        };
        let mut lbuf = [0u8; 8];
        s.read_exact(&mut lbuf)?;
        let len = u64::from_le_bytes(lbuf) as usize;
        let mut out = vec![0u8; len];
        s.read_exact(&mut out)?;
        Ok(out)
    }

    pub fn bcast_bytes_tcp_into(&mut self, src_rank: usize, send_data: Option<&[u8]>, dst: &mut [u8]) -> std::io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if self.world_size() <= 1 {
            if let Some(src) = send_data {
                dst.copy_from_slice(&src[..dst.len()]);
            }
            return Ok(());
        }
        let Some(ref mut s) = self.stream else {
            return Ok(());
        };
        if self.rank == src_rank {
            let src = send_data.unwrap();
            dst.copy_from_slice(&src[..dst.len()]);
            s.write_all(dst)?;
        } else {
            s.read_exact(dst)?;
        }
        Ok(())
    }

    pub fn bcast_small_rdma_into(&mut self, src_rank: usize, send_data: Option<&[u8]>, dst: &mut [u8]) -> std::io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if self.world_size() <= 1 {
            if let Some(src) = send_data {
                dst.copy_from_slice(&src[..dst.len()]);
            }
            return Ok(());
        }
        let n = dst.len();
        if !self.rdma.is_null() && n <= 524288 {
            let slot = self.arg_seq & 1;
            self.arg_seq = self.arg_seq.wrapping_add(1);
            let sh = unsafe { rad_rdma_ctrl_send_hptr(self.rdma, slot as i32) } as *mut u8;
            let rh = unsafe { rad_rdma_ctrl_recv_hptr(self.rdma, slot as i32) } as *const u8;
            if !sh.is_null() && !rh.is_null() {
                unsafe {
                    rad_rdma_ctrl_drain_slot(self.rdma, slot as i32);
                    if self.rank == src_rank {
                        let src = send_data.unwrap();
                        std::ptr::copy_nonoverlapping(src.as_ptr(), sh, n);
                        dst.copy_from_slice(&src[..n]);
                    }
                }
                self.rdma_ctrl_exchange_slot(n, slot)?;
                if self.rank != src_rank {
                    unsafe {
                        std::ptr::copy_nonoverlapping(rh, dst.as_mut_ptr(), n);
                    }
                }
                return Ok(());
            }
        }
        self.bcast_bytes_tcp_into(src_rank, send_data, dst)
    }

    pub fn bcast_small_rdma(&mut self, src_rank: usize, buf: &mut [u8]) -> std::io::Result<()> {
        if self.world_size() <= 1 || buf.is_empty() {
            return Ok(());
        }
        let n = buf.len();
        if !self.rdma.is_null() && n <= 524288 {
            let slot = self.arg_seq & 1;
            self.arg_seq = self.arg_seq.wrapping_add(1);
            let sh = unsafe { rad_rdma_ctrl_send_hptr(self.rdma, slot as i32) } as *mut u8;
            let rh = unsafe { rad_rdma_ctrl_recv_hptr(self.rdma, slot as i32) } as *const u8;
            if !sh.is_null() && !rh.is_null() {
                unsafe {
                    rad_rdma_ctrl_drain_slot(self.rdma, slot as i32);
                    if self.rank == src_rank {
                        std::ptr::copy_nonoverlapping(buf.as_ptr(), sh, n);
                    }
                }
                self.rdma_ctrl_exchange_slot(n, slot)?;
                if self.rank != src_rank {
                    unsafe {
                        std::ptr::copy_nonoverlapping(rh, buf.as_mut_ptr(), n);
                    }
                }
                return Ok(());
            }
        }
        if self.rank == src_rank {
            self.send_bytes(buf)?;
        } else {
            let got = self.recv_bytes()?;
            let cp = got.len().min(n);
            buf[..cp].copy_from_slice(&got[..cp]);
        }
        Ok(())
    }

    pub fn bcast_bytes_rdma(&mut self, src_rank: usize, send_data: Option<&[u8]>, total_bytes: usize) -> std::io::Result<Vec<u8>> {
        if self.world_size() <= 1 || total_bytes == 0 {
            return Ok(Vec::new());
        }
        if !self.rdma.is_null() {
            if total_bytes <= 524288 {
                let slot = self.arg_seq & 1;
                self.arg_seq = self.arg_seq.wrapping_add(1);
                let sh = unsafe { rad_rdma_ctrl_send_hptr(self.rdma, slot as i32) } as *mut u8;
                let rh = unsafe { rad_rdma_ctrl_recv_hptr(self.rdma, slot as i32) } as *const u8;
                if !sh.is_null() && !rh.is_null() {
                    unsafe {
                        rad_rdma_ctrl_drain_slot(self.rdma, slot as i32);
                        if self.rank == src_rank {
                            let src = send_data.unwrap();
                            std::ptr::copy_nonoverlapping(src.as_ptr(), sh, total_bytes);
                        }
                    }
                    self.rdma_ctrl_exchange_slot(total_bytes, slot)?;
                    if self.rank != src_rank {
                        let mut out = vec![0u8; total_bytes];
                        unsafe {
                            std::ptr::copy_nonoverlapping(rh, out.as_mut_ptr(), total_bytes);
                        }
                        return Ok(out);
                    }
                    return Ok(Vec::new());
                }
            } else {
                crate::sync_stream(std::ptr::null_mut())
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda sync: {e:?}")))?;
                let mut out = if self.rank != src_rank { vec![0u8; total_bytes] } else { Vec::new() };
                let chunk_max = 50 * 1024 * 1024usize;
                let mut off = 0usize;
                let mut used_rdma = false;
                while off < total_bytes {
                    let slot = self.next_rs_slot();
                    let sh = unsafe { rad_rdma_send_hptr_slot(self.rdma, slot as i32) } as *mut u8;
                    let rh = unsafe { rad_rdma_recv_hptr_slot(self.rdma, slot as i32) } as *const u8;
                    if sh.is_null() || rh.is_null() {
                        used_rdma = false;
                        break;
                    }
                    used_rdma = true;
                    let ch = (total_bytes - off).min(chunk_max);
                    unsafe {
                        rad_rdma_drain_slot(self.rdma, slot as i32);
                        if self.rank == src_rank {
                            let src = send_data.unwrap();
                            std::ptr::copy_nonoverlapping(src.as_ptr().add(off), sh, ch);
                        }
                    }
                    self.rdma_exchange_mapped_slot(ch, slot)?;
                    if self.rank != src_rank {
                        unsafe {
                            std::ptr::copy_nonoverlapping(rh, out.as_mut_ptr().add(off), ch);
                        }
                    }
                    off += ch;
                }
                if used_rdma {
                    return Ok(out);
                }
            }
        }
        if self.rank == src_rank {
            self.send_bytes(send_data.unwrap())?;
            Ok(Vec::new())
        } else {
            self.recv_bytes()
        }
    }

    pub fn send_u64_slice(&mut self, vals: &[u64]) -> std::io::Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 8) };
        self.send_bytes(bytes)
    }

    pub fn recv_u64_slice(&mut self) -> std::io::Result<Vec<u64>> {
        let bytes = self.recv_bytes()?;
        let n = bytes.len() / 8;
        let mut out = vec![0u64; n];
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, n * 8);
        }
        Ok(out)
    }

    pub fn rdma_ptrs(&self) -> Option<(*mut c_void, *mut c_void)> {
        self.rdma_ptrs_slot(0)
    }

    pub fn rdma_ptrs_slot(&self, slot: usize) -> Option<(*mut c_void, *mut c_void)> {
        if self.rdma.is_null() {
            return None;
        }
        let s = unsafe { rad_rdma_send_dptr_slot(self.rdma, slot as i32) };
        let r = unsafe { rad_rdma_recv_dptr_slot(self.rdma, slot as i32) };
        if s.is_null() || r.is_null() {
            None
        } else {
            Some((s, r))
        }
    }

    pub fn rdma_hptrs_slot(&self, slot: usize) -> Option<(*mut c_void, *mut c_void)> {
        if self.rdma.is_null() {
            return None;
        }
        let s = unsafe { rad_rdma_send_hptr_slot(self.rdma, slot as i32) };
        let r = unsafe { rad_rdma_recv_hptr_slot(self.rdma, slot as i32) };
        if s.is_null() || r.is_null() {
            None
        } else {
            Some((s, r))
        }
    }

    pub fn rdma_drain_slot(&self, slot: usize) {
        if !self.rdma.is_null() {
            unsafe {
                rad_rdma_drain_slot(self.rdma, slot as i32);
            }
        }
    }

    pub fn bcast_bytes_rdma_to_dptr(
        &mut self,
        src_rank: usize,
        send_data: Option<&[u8]>,
        total_bytes: usize,
        stream: crate::CudaStream,
    ) -> std::io::Result<Option<*const c_void>> {
        if self.world_size() != 2 || self.rdma.is_null() || total_bytes == 0 || total_bytes > 50 * 1024 * 1024 {
            return Ok(None);
        }
        let cslot = self.arg_seq & 1;
        let csh = unsafe { rad_rdma_ctrl_send_hptr(self.rdma, cslot as i32) };
        let crh = unsafe { rad_rdma_ctrl_recv_hptr(self.rdma, cslot as i32) };
        if csh.is_null() || crh.is_null() {
            return Ok(None);
        }
        let slot = 1usize;
        let (Some((sd, rd)), Some((sh, _rh))) = (self.rdma_ptrs_slot(slot), self.rdma_hptrs_slot(slot)) else {
            return Ok(None);
        };
        crate::sync_stream(stream)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda sync: {e:?}")))?;
        self.arg_seq = self.arg_seq.wrapping_add(1);
        unsafe {
            rad_rdma_ctrl_drain_slot(self.rdma, cslot as i32);
        }
        self.rdma_ctrl_exchange_slot(4, cslot)?;
        unsafe {
            rad_rdma_drain_slot(self.rdma, slot as i32);
            if self.rank == src_rank {
                let src = send_data.unwrap();
                std::ptr::copy_nonoverlapping(src.as_ptr(), sh as *mut u8, total_bytes);
            }
        }
        self.rdma_exchange_mapped_slot(total_bytes, slot)?;
        unsafe {
            rad_rdma_drain_slot(self.rdma, slot as i32);
        }
        if self.rank == src_rank {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            Ok(Some(sd as *const c_void))
        } else {
            Ok(Some(rd as *const c_void))
        }
    }

    pub fn exchange_half_engram_rdma_dptr(
        &mut self,
        src_rank: usize,
        peer_data: Option<&[u8]>,
        my_data: Option<&[u8]>,
        half_bytes: usize,
        _stream: crate::CudaStream,
    ) -> std::io::Result<Option<*const c_void>> {
        if self.world_size() != 2 || self.rdma.is_null() || half_bytes == 0 || half_bytes > 50 * 1024 * 1024 {
            return Ok(None);
        }
        let slot = self.next_rs_slot();
        let other_slot = slot ^ 1;
        let (Some((_sd, rd)), Some((sh, _rh))) = (self.rdma_ptrs_slot(slot), self.rdma_hptrs_slot(slot)) else {
            return Ok(None);
        };
        let (Some((sd_other, _rd_other)), Some((sh_other, _rh_other))) = (self.rdma_ptrs_slot(other_slot), self.rdma_hptrs_slot(other_slot)) else {
            return Ok(None);
        };
        if self.rank == src_rank {
            let peer_sl = peer_data.unwrap();
            let mine_sl = my_data.unwrap();
            unsafe {
                rad_rdma_drain_slot(self.rdma, slot as i32);
                rad_rdma_drain_slot(self.rdma, other_slot as i32);
                std::ptr::copy_nonoverlapping(peer_sl.as_ptr(), sh as *mut u8, half_bytes);
            }
            let dst_other = sh_other as usize;
            let ex_res = std::thread::scope(|s| {
                s.spawn(move || {
                    unsafe {
                        std::ptr::copy_nonoverlapping(mine_sl.as_ptr(), dst_other as *mut u8, half_bytes);
                    }
                });
                self.rdma_exchange_mapped_slot(half_bytes, slot)
            });
            ex_res?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            Ok(Some(sd_other as *const c_void))
        } else {
            self.rdma_exchange_mapped_slot(half_bytes, slot)?;
            Ok(Some(rd as *const c_void))
        }
    }

    pub fn rdma_ring_active(&self) -> bool {
        !self.rdma.is_null() && unsafe { rad_rdma_ring_active(self.rdma) != 0 }
    }

    pub unsafe fn rdma_ring_enqueue(&self, slot: usize, n_bytes: usize, stream: crate::CudaStream) {
        if !self.rdma.is_null() {
            rad_rdma_ring_enqueue(self.rdma, slot as i32, n_bytes as i32, stream);
        }
    }

    pub unsafe fn rdma_ring_exchange_inline(
        &self,
        src_dptr: *const c_void,
        dst_dptr: *mut c_void,
        n_bytes: usize,
        stream: crate::CudaStream,
    ) {
        if !self.rdma.is_null() {
            rad_rdma_ring_exchange_inline(self.rdma, src_dptr, dst_dptr, n_bytes as i32, stream);
        }
    }

    pub fn rdma_exchange_mapped(&mut self, n_bytes: usize) -> std::io::Result<bool> {
        self.rdma_exchange_mapped_slot(n_bytes, 0)
    }

    pub fn rdma_exchange_mapped_slot(&mut self, n_bytes: usize, slot: usize) -> std::io::Result<bool> {
        if self.rdma.is_null() {
            return Ok(false);
        }
        let rc = unsafe { rad_rdma_exchange_mapped_slot(self.rdma, n_bytes as i32, slot as i32) };
        if rc == 0 {
            Ok(true)
        } else {
            Err(std::io::Error::new(std::io::ErrorKind::Other, format!("rdma exchange failed: {rc}")))
        }
    }

    pub fn rdma_ctrl_exchange_slot(&mut self, n_bytes: usize, slot: usize) -> std::io::Result<bool> {
        if self.rdma.is_null() {
            return Ok(false);
        }
        let rc = unsafe { rad_rdma_ctrl_exchange_slot(self.rdma, n_bytes as i32, slot as i32) };
        if rc == 0 {
            Ok(true)
        } else {
            Err(std::io::Error::new(std::io::ErrorKind::Other, format!("rdma ctrl exchange failed: {rc}")))
        }
    }

    pub fn rdma_exchange_half_f16(
        &mut self,
        full_buf: *const c_void,
        m_loc: usize,
        cols: usize,
        slot: usize,
        stream: crate::CudaStream,
    ) -> std::io::Result<(*const c_void, *const c_void)> {
        let (s_ptr, r_ptr) = self.rdma_ptrs_slot(slot).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::Other, "rdma_exchange_half_f16 requires active RDMA")
        })?;
        let half_bytes = m_loc * cols * 2;
        let peer_off = if self.rank == 0 { half_bytes } else { 0 };
        let my_off = if self.rank == 0 { 0 } else { half_bytes };
        unsafe {
            let src_peer = (full_buf as *const u8).add(peer_off) as *const c_void;
            crate::copy_d2d_async(s_ptr, src_peer, half_bytes, stream)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda d2d: {e:?}")))?;
        }
        crate::sync_stream(stream)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda sync: {e:?}")))?;
        self.rdma_exchange_mapped_slot(half_bytes, slot)?;
        let my_ptr = unsafe { (full_buf as *const u8).add(my_off) as *const c_void };
        Ok((my_ptr, r_ptr as *const c_void))
    }

    pub fn rdma_allgather_bytes(
        &mut self,
        local_src: *const c_void,
        full_dst: *mut c_void,
        local_bytes: usize,
        slot: usize,
        stream: crate::CudaStream,
    ) -> std::io::Result<()> {
        if local_bytes == 0 || self.world_size() <= 1 {
            return Ok(());
        }
        let _ = slot;
        let my_off = if self.rank == 0 { 0 } else { local_bytes };
        let peer_off = if self.rank == 0 { local_bytes } else { 0 };
        let my_dst_base = unsafe { (full_dst as *mut u8).add(my_off) };
        let same_my = (local_src as *const u8) == (my_dst_base as *const u8);
        let max_ch = 50 * 1024 * 1024;
        let mut off = 0usize;
        while off < local_bytes {
            let cur_slot = self.next_rs_slot();
            let (s_ptr, r_ptr) = self.rdma_ptrs_slot(cur_slot).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::Other, "rdma_allgather_bytes requires active RDMA")
            })?;
            let ch = (local_bytes - off).min(max_ch);
            unsafe {
                let src_p = (local_src as *const u8).add(off) as *const c_void;
                crate::copy_d2d_async(s_ptr, src_p, ch, stream)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda d2d: {e:?}")))?;
                if !same_my {
                    let md = my_dst_base.add(off) as *mut c_void;
                    crate::copy_d2d_async(md, src_p, ch, stream)
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda d2d: {e:?}")))?;
                }
            }
            crate::sync_stream(stream)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda sync: {e:?}")))?;
            self.rdma_exchange_mapped_slot(ch, cur_slot)?;
            unsafe {
                let pd = (full_dst as *mut u8).add(peer_off + off) as *mut c_void;
                crate::copy_d2d_async(pd, r_ptr, ch, stream)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda d2d: {e:?}")))?;
            }
            off += ch;
        }
        Ok(())
    }

    pub fn rdma_allgather_multi(
        &mut self,
        items: &[(*const c_void, *mut c_void, usize)],
        stream: crate::CudaStream,
    ) -> std::io::Result<()> {
        if self.world_size() <= 1 || items.is_empty() {
            return Ok(());
        }
        let total_bytes: usize = items.iter().map(|&(_, _, nb)| nb).sum();
        if total_bytes == 0 {
            return Ok(());
        }
        let max_ch = 50 * 1024 * 1024;
        if total_bytes > max_ch {
            for &(local_src, full_dst, nb) in items {
                self.rdma_allgather_bytes(local_src, full_dst, nb, 0, stream)?;
            }
            return Ok(());
        }
        let cur_slot = self.next_rs_slot();
        let (s_ptr, r_ptr) = self.rdma_ptrs_slot(cur_slot).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::Other, "rdma_allgather_multi requires active RDMA")
        })?;
        let mut pack_off = 0usize;
        for &(local_src, full_dst, nb) in items {
            if nb == 0 {
                continue;
            }
            let my_off = if self.rank == 0 { 0 } else { nb };
            unsafe {
                let sp = (s_ptr as *mut u8).add(pack_off) as *mut c_void;
                crate::copy_d2d_async(sp, local_src, nb, stream)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda d2d: {e:?}")))?;
                let md = (full_dst as *mut u8).add(my_off);
                if (local_src as *const u8) != (md as *const u8) {
                    crate::copy_d2d_async(md as *mut c_void, local_src, nb, stream)
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda d2d: {e:?}")))?;
                }
            }
            pack_off += nb;
        }
        crate::sync_stream(stream)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda sync: {e:?}")))?;
        self.rdma_exchange_mapped_slot(total_bytes, cur_slot)?;
        pack_off = 0usize;
        for &(_, full_dst, nb) in items {
            if nb == 0 {
                continue;
            }
            let peer_off = if self.rank == 0 { nb } else { 0 };
            unsafe {
                let rp = (r_ptr as *const u8).add(pack_off) as *const c_void;
                let pd = (full_dst as *mut u8).add(peer_off) as *mut c_void;
                crate::copy_d2d_async(pd, rp, nb, stream)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("cuda d2d: {e:?}")))?;
            }
            pack_off += nb;
        }
        Ok(())
    }

    pub fn all_reduce_sum_f16(&mut self, data: &mut [u16]) -> std::io::Result<()> {
        let Some(ref mut s) = self.stream else {
            return Ok(());
        };
        let n = data.len();
        let n_bytes = n * 2;
        if self.peer_buf.len() * 4 < n_bytes {
            self.peer_buf.resize((n_bytes + 3) / 4, 0.0);
        }
        let send_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, n_bytes) };
        let recv_bytes = unsafe { std::slice::from_raw_parts_mut(self.peer_buf.as_mut_ptr() as *mut u8, n_bytes) };
        if self.rank == 0 {
            s.write_all(send_bytes)?;
            s.read_exact(recv_bytes)?;
        } else {
            s.read_exact(recv_bytes)?;
            s.write_all(send_bytes)?;
        }
        let peer_u16 = unsafe { std::slice::from_raw_parts(self.peer_buf.as_ptr() as *const u16, n) };
        for i in 0..n {
            data[i] = f32_to_f16_fast(f16_to_f32_fast(data[i]) + f16_to_f32_fast(peer_u16[i]));
        }
        Ok(())
    }

    pub fn all_reduce_argmax(&mut self, vals: &mut [f32], ids: &mut [i32]) -> std::io::Result<()> {
        if self.world_size() <= 1 {
            return Ok(());
        }
        let m = vals.len();
        let n_bytes = m * 8;
        if !self.rdma.is_null() && n_bytes > 0 && n_bytes <= 524288 {
            let slot = self.arg_seq & 1;
            self.arg_seq = self.arg_seq.wrapping_add(1);
            let sh = unsafe { rad_rdma_ctrl_send_hptr(self.rdma, slot as i32) } as *mut u8;
            let rh = unsafe { rad_rdma_ctrl_recv_hptr(self.rdma, slot as i32) } as *const u8;
            if !sh.is_null() && !rh.is_null() {
                unsafe {
                    rad_rdma_ctrl_drain_slot(self.rdma, slot as i32);
                    let sbuf = std::slice::from_raw_parts_mut(sh, n_bytes);
                    for i in 0..m {
                        sbuf[i * 8..i * 8 + 4].copy_from_slice(&vals[i].to_le_bytes());
                        sbuf[i * 8 + 4..i * 8 + 8].copy_from_slice(&ids[i].to_le_bytes());
                    }
                }
                self.rdma_ctrl_exchange_slot(n_bytes, slot)?;
                unsafe {
                    let rbuf = std::slice::from_raw_parts(rh, n_bytes);
                    for i in 0..m {
                        let pv = f32::from_le_bytes(rbuf[i * 8..i * 8 + 4].try_into().unwrap());
                        let pi = i32::from_le_bytes(rbuf[i * 8 + 4..i * 8 + 8].try_into().unwrap());
                        if pv > vals[i] {
                            vals[i] = pv;
                            ids[i] = pi;
                        }
                    }
                }
                return Ok(());
            }
        }
        let Some(ref mut s) = self.stream else {
            return Ok(());
        };
        let mut send_buf = vec![0u8; n_bytes];
        let mut recv_buf = vec![0u8; n_bytes];
        for i in 0..m {
            send_buf[i * 8..i * 8 + 4].copy_from_slice(&vals[i].to_le_bytes());
            send_buf[i * 8 + 4..i * 8 + 8].copy_from_slice(&ids[i].to_le_bytes());
        }
        if self.rank == 0 {
            s.write_all(&send_buf)?;
            s.read_exact(&mut recv_buf)?;
        } else {
            s.read_exact(&mut recv_buf)?;
            s.write_all(&send_buf)?;
        }
        for i in 0..m {
            let pv = f32::from_le_bytes(recv_buf[i * 8..i * 8 + 4].try_into().unwrap());
            let pi = i32::from_le_bytes(recv_buf[i * 8 + 4..i * 8 + 8].try_into().unwrap());
            if pv > vals[i] {
                vals[i] = pv;
                ids[i] = pi;
            }
        }
        Ok(())
    }

    pub fn all_gather_topk(&mut self, vals: &[f32], ids: &[i32]) -> std::io::Result<(Vec<f32>, Vec<i32>)> {
        let n = vals.len();
        if self.world_size() <= 1 || n == 0 {
            return Ok((vals.to_vec(), ids.to_vec()));
        }
        let n_bytes = n * 8;
        let mut peer_vals = vec![-1e30f32; n];
        let mut peer_ids = vec![0i32; n];
        let mut used_rdma = false;
        if !self.rdma.is_null() && n_bytes <= 524288 {
            let slot = self.arg_seq & 1;
            self.arg_seq = self.arg_seq.wrapping_add(1);
            let sh = unsafe { rad_rdma_ctrl_send_hptr(self.rdma, slot as i32) } as *mut u8;
            let rh = unsafe { rad_rdma_ctrl_recv_hptr(self.rdma, slot as i32) } as *const u8;
            if !sh.is_null() && !rh.is_null() {
                unsafe {
                    rad_rdma_ctrl_drain_slot(self.rdma, slot as i32);
                    let sbuf = std::slice::from_raw_parts_mut(sh, n_bytes);
                    for i in 0..n {
                        sbuf[i * 8..i * 8 + 4].copy_from_slice(&vals[i].to_le_bytes());
                        sbuf[i * 8 + 4..i * 8 + 8].copy_from_slice(&ids[i].to_le_bytes());
                    }
                }
                self.rdma_ctrl_exchange_slot(n_bytes, slot)?;
                unsafe {
                    let rbuf = std::slice::from_raw_parts(rh, n_bytes);
                    for i in 0..n {
                        peer_vals[i] = f32::from_le_bytes(rbuf[i * 8..i * 8 + 4].try_into().unwrap());
                        peer_ids[i] = i32::from_le_bytes(rbuf[i * 8 + 4..i * 8 + 8].try_into().unwrap());
                    }
                }
                used_rdma = true;
            }
        }
        if !used_rdma {
            let Some(ref mut s) = self.stream else {
                return Ok((vals.to_vec(), ids.to_vec()));
            };
            let mut send_buf = vec![0u8; n_bytes];
            let mut recv_buf = vec![0u8; n_bytes];
            for i in 0..n {
                send_buf[i * 8..i * 8 + 4].copy_from_slice(&vals[i].to_le_bytes());
                send_buf[i * 8 + 4..i * 8 + 8].copy_from_slice(&ids[i].to_le_bytes());
            }
            if self.rank == 0 {
                s.write_all(&send_buf)?;
                s.read_exact(&mut recv_buf)?;
            } else {
                s.read_exact(&mut recv_buf)?;
                s.write_all(&send_buf)?;
            }
            for i in 0..n {
                peer_vals[i] = f32::from_le_bytes(recv_buf[i * 8..i * 8 + 4].try_into().unwrap());
                peer_ids[i] = i32::from_le_bytes(recv_buf[i * 8 + 4..i * 8 + 8].try_into().unwrap());
            }
        }
        let mut out_v = Vec::with_capacity(n * 2);
        let mut out_i = Vec::with_capacity(n * 2);
        out_v.extend_from_slice(vals);
        out_v.extend_from_slice(&peer_vals);
        out_i.extend_from_slice(ids);
        out_i.extend_from_slice(&peer_ids);
        Ok((out_v, out_i))
    }

    pub fn all_reduce_argmax_conf(&mut self, val: &mut f32, id: &mut i32, sum_exp: f32) -> std::io::Result<f32> {
        if self.world_size() <= 1 {
            return Ok(1.0f32 / sum_exp.max(1.0f32));
        }
        let (peer_v, peer_i, peer_s) = if !self.rdma.is_null() {
            let slot = self.arg_seq & 1;
            self.arg_seq = self.arg_seq.wrapping_add(1);
            let sh = unsafe { rad_rdma_ctrl_send_hptr(self.rdma, slot as i32) } as *mut u8;
            let rh = unsafe { rad_rdma_ctrl_recv_hptr(self.rdma, slot as i32) } as *const u8;
            if !sh.is_null() && !rh.is_null() {
                unsafe {
                    rad_rdma_ctrl_drain_slot(self.rdma, slot as i32);
                    let sbuf = std::slice::from_raw_parts_mut(sh, 12);
                    sbuf[0..4].copy_from_slice(&val.to_le_bytes());
                    sbuf[4..8].copy_from_slice(&id.to_le_bytes());
                    sbuf[8..12].copy_from_slice(&sum_exp.to_le_bytes());
                }
                self.rdma_ctrl_exchange_slot(12, slot)?;
                unsafe {
                    let rbuf = std::slice::from_raw_parts(rh, 12);
                    (
                        f32::from_le_bytes(rbuf[0..4].try_into().unwrap()),
                        i32::from_le_bytes(rbuf[4..8].try_into().unwrap()),
                        f32::from_le_bytes(rbuf[8..12].try_into().unwrap()),
                    )
                }
            } else {
                let Some(ref mut s) = self.stream else {
                    return Ok(1.0f32 / sum_exp.max(1.0f32));
                };
                let mut sbuf = [0u8; 12];
                let mut rbuf = [0u8; 12];
                sbuf[0..4].copy_from_slice(&val.to_le_bytes());
                sbuf[4..8].copy_from_slice(&id.to_le_bytes());
                sbuf[8..12].copy_from_slice(&sum_exp.to_le_bytes());
                if self.rank == 0 {
                    s.write_all(&sbuf)?;
                    s.read_exact(&mut rbuf)?;
                } else {
                    s.read_exact(&mut rbuf)?;
                    s.write_all(&sbuf)?;
                }
                (
                    f32::from_le_bytes(rbuf[0..4].try_into().unwrap()),
                    i32::from_le_bytes(rbuf[4..8].try_into().unwrap()),
                    f32::from_le_bytes(rbuf[8..12].try_into().unwrap()),
                )
            }
        } else {
            let Some(ref mut s) = self.stream else {
                return Ok(1.0f32 / sum_exp.max(1.0f32));
            };
            let mut sbuf = [0u8; 12];
            let mut rbuf = [0u8; 12];
            sbuf[0..4].copy_from_slice(&val.to_le_bytes());
            sbuf[4..8].copy_from_slice(&id.to_le_bytes());
            sbuf[8..12].copy_from_slice(&sum_exp.to_le_bytes());
            if self.rank == 0 {
                s.write_all(&sbuf)?;
                s.read_exact(&mut rbuf)?;
            } else {
                s.read_exact(&mut rbuf)?;
                s.write_all(&sbuf)?;
            }
            (
                f32::from_le_bytes(rbuf[0..4].try_into().unwrap()),
                i32::from_le_bytes(rbuf[4..8].try_into().unwrap()),
                f32::from_le_bytes(rbuf[8..12].try_into().unwrap()),
            )
        };
        let lv = *val;
        let gmax = lv.max(peer_v);
        let (s0, s1) = if self.rank == 0 {
            (sum_exp * (lv - gmax).exp(), peer_s * (peer_v - gmax).exp())
        } else {
            (peer_s * (peer_v - gmax).exp(), sum_exp * (lv - gmax).exp())
        };
        let gsum = s0 + s1;
        if peer_v > lv || (peer_v == lv && peer_i < *id) {
            *val = peer_v;
            *id = peer_i;
        }
        Ok(1.0f32 / gsum.max(1.0f32))
    }

    pub fn all_reduce_top2_conf(
        &mut self,
        v1: &mut f32,
        i1: &mut i32,
        v2: &mut f32,
        i2: &mut i32,
        sum_exp: f32,
    ) -> std::io::Result<f32> {
        if self.world_size() <= 1 {
            return Ok(1.0f32 / sum_exp.max(1.0f32));
        }
        let mut sbuf = [0u8; 20];
        sbuf[0..4].copy_from_slice(&v1.to_le_bytes());
        sbuf[4..8].copy_from_slice(&i1.to_le_bytes());
        sbuf[8..12].copy_from_slice(&sum_exp.to_le_bytes());
        sbuf[12..16].copy_from_slice(&v2.to_le_bytes());
        sbuf[16..20].copy_from_slice(&i2.to_le_bytes());
        let mut rbuf = [0u8; 20];
        let mut used_rdma = false;
        if !self.rdma.is_null() {
            let slot = self.arg_seq & 1;
            self.arg_seq = self.arg_seq.wrapping_add(1);
            let sh = unsafe { rad_rdma_ctrl_send_hptr(self.rdma, slot as i32) } as *mut u8;
            let rh = unsafe { rad_rdma_ctrl_recv_hptr(self.rdma, slot as i32) } as *const u8;
            if !sh.is_null() && !rh.is_null() {
                unsafe {
                    rad_rdma_ctrl_drain_slot(self.rdma, slot as i32);
                    std::ptr::copy_nonoverlapping(sbuf.as_ptr(), sh, 20);
                }
                self.rdma_ctrl_exchange_slot(20, slot)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(rh, rbuf.as_mut_ptr(), 20);
                }
                used_rdma = true;
            }
        }
        if !used_rdma {
            let Some(ref mut s) = self.stream else {
                return Ok(1.0f32 / sum_exp.max(1.0f32));
            };
            if self.rank == 0 {
                s.write_all(&sbuf)?;
                s.read_exact(&mut rbuf)?;
            } else {
                s.read_exact(&mut rbuf)?;
                s.write_all(&sbuf)?;
            }
        }
        let pv1 = f32::from_le_bytes(rbuf[0..4].try_into().unwrap());
        let pi1 = i32::from_le_bytes(rbuf[4..8].try_into().unwrap());
        let ps = f32::from_le_bytes(rbuf[8..12].try_into().unwrap());
        let pv2 = f32::from_le_bytes(rbuf[12..16].try_into().unwrap());
        let pi2 = i32::from_le_bytes(rbuf[16..20].try_into().unwrap());
        let lv = *v1;
        let gmax = lv.max(pv1);
        let (s0, s1) = if self.rank == 0 {
            (sum_exp * (lv - gmax).exp(), ps * (pv1 - gmax).exp())
        } else {
            (ps * (pv1 - gmax).exp(), sum_exp * (lv - gmax).exp())
        };
        let mut cands = [(*v1, *i1), (*v2, *i2), (pv1, pi1), (pv2, pi2)];
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        *v1 = cands[0].0;
        *i1 = cands[0].1;
        let mut found2 = false;
        for &(cv, ci) in &cands[1..] {
            if ci != *i1 {
                *v2 = cv;
                *i2 = ci;
                found2 = true;
                break;
            }
        }
        if !found2 {
            *v2 = -1e30f32;
            *i2 = -1;
        }
        Ok(1.0f32 / (s0 + s1).max(1.0f32))
    }

    fn cmd_write_all(&mut self, data: &[u8]) -> std::io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if self.cmd_active && !self.rdma.is_null() {
            let mut off = 0usize;
            while off < data.len() {
                let ch = (data.len() - off).min(1_048_576);
                let rc = unsafe { rad_rdma_cmd_write(self.rdma, data.as_ptr().add(off), ch as i32) };
                if rc != 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::Other,
                        format!("rdma cmd write failed: {rc}"),
                    ));
                }
                off += ch;
            }
            return Ok(());
        }
        let Some(ref mut s) = self.stream else {
            return Ok(());
        };
        s.write_all(data)
    }

    fn cmd_read_exact(&mut self, mut dst: &mut [u8]) -> std::io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if self.cmd_active && !self.rdma.is_null() {
            while !dst.is_empty() {
                if self.cmd_rx_pos < self.cmd_rx_len {
                    let avail = self.cmd_rx_len - self.cmd_rx_pos;
                    let take = avail.min(dst.len());
                    dst[..take].copy_from_slice(&self.cmd_rx_buf[self.cmd_rx_pos..self.cmd_rx_pos + take]);
                    self.cmd_rx_pos += take;
                    dst = &mut dst[take..];
                } else {
                    let got = unsafe {
                        rad_rdma_cmd_recv_chunk(
                            self.rdma,
                            self.cmd_rx_buf.as_mut_ptr(),
                            self.cmd_rx_buf.len() as i32,
                        )
                    };
                    if got <= 0 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::Other,
                            format!("rdma cmd recv failed: {got}"),
                        ));
                    }
                    self.cmd_rx_pos = 0;
                    self.cmd_rx_len = got as usize;
                }
            }
            return Ok(());
        }
        let Some(ref mut s) = self.stream else {
            return Ok(());
        };
        s.read_exact(dst)
    }

    pub fn broadcast_u32(&mut self, val: &mut u32) -> std::io::Result<()> {
        if self.world_size() <= 1 {
            return Ok(());
        }
        let mut buf = val.to_le_bytes();
        if self.rank == 0 {
            self.cmd_write_all(&buf)?;
        } else {
            self.cmd_read_exact(&mut buf)?;
            *val = u32::from_le_bytes(buf);
        }
        Ok(())
    }

    pub fn broadcast_u32_array<const N: usize>(&mut self, vals: &mut [u32; N]) -> std::io::Result<()> {
        if self.world_size() <= 1 {
            return Ok(());
        }
        let n_bytes = N * 4;
        let bytes = unsafe { std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, n_bytes) };
        if self.rank == 0 {
            self.cmd_write_all(bytes)?;
        } else {
            self.cmd_read_exact(bytes)?;
        }
        Ok(())
    }

    pub fn broadcast_i32_vec(&mut self, data: &mut Vec<i32>) -> std::io::Result<()> {
        if self.world_size() <= 1 {
            return Ok(());
        }
        if self.rank == 0 {
            let n = data.len();
            let tot = 4 + n * 4;
            if tot <= 512 {
                let mut stack_buf = [0u8; 512];
                stack_buf[0..4].copy_from_slice(&(n as u32).to_le_bytes());
                if n > 0 {
                    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, n * 4) };
                    stack_buf[4..tot].copy_from_slice(bytes);
                }
                self.cmd_write_all(&stack_buf[..tot])?;
            } else {
                let mut framed = Vec::with_capacity(tot);
                framed.extend_from_slice(&(n as u32).to_le_bytes());
                if n > 0 {
                    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, n * 4) };
                    framed.extend_from_slice(bytes);
                }
                self.cmd_write_all(&framed)?;
            }
        } else {
            let mut lbuf = [0u8; 4];
            self.cmd_read_exact(&mut lbuf)?;
            let n = u32::from_le_bytes(lbuf) as usize;
            data.resize(n, 0);
            if n > 0 {
                let bytes = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, n * 4) };
                self.cmd_read_exact(bytes)?;
            }
        }
        Ok(())
    }

    pub fn broadcast_cmd_u32s(&mut self, cmd: u32, vals: &[u32]) -> std::io::Result<()> {
        if self.world_size() <= 1 || self.rank != 0 {
            return Ok(());
        }
        let tot = 4 + vals.len() * 4;
        if tot <= 256 {
            let mut stack_buf = [0u8; 256];
            stack_buf[0..4].copy_from_slice(&cmd.to_le_bytes());
            for (i, &v) in vals.iter().enumerate() {
                stack_buf[4 + i * 4..8 + i * 4].copy_from_slice(&v.to_le_bytes());
            }
            return self.cmd_write_all(&stack_buf[..tot]);
        }
        let mut framed = Vec::with_capacity(tot);
        framed.extend_from_slice(&cmd.to_le_bytes());
        for &v in vals {
            framed.extend_from_slice(&v.to_le_bytes());
        }
        self.cmd_write_all(&framed)
    }

    pub fn broadcast_cmd_i32_vec(&mut self, cmd: u32, data: &[i32]) -> std::io::Result<()> {
        if self.world_size() <= 1 || self.rank != 0 {
            return Ok(());
        }
        let n = data.len();
        let tot = 8 + n * 4;
        if tot <= 512 {
            let mut stack_buf = [0u8; 512];
            stack_buf[0..4].copy_from_slice(&cmd.to_le_bytes());
            stack_buf[4..8].copy_from_slice(&(n as u32).to_le_bytes());
            if n > 0 {
                let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, n * 4) };
                stack_buf[8..tot].copy_from_slice(bytes);
            }
            return self.cmd_write_all(&stack_buf[..tot]);
        }
        let mut framed = Vec::with_capacity(tot);
        framed.extend_from_slice(&cmd.to_le_bytes());
        framed.extend_from_slice(&(n as u32).to_le_bytes());
        if n > 0 {
            let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, n * 4) };
            framed.extend_from_slice(bytes);
        }
        self.cmd_write_all(&framed)
    }
}

fn f16_to_f32_fast(bits: u16) -> f32 {
    let s = ((bits >> 15) & 1) as u32;
    let e = ((bits >> 10) & 0x1f) as u32;
    let f = (bits & 0x3ff) as u32;
    let out = if e == 0 {
        if f == 0 {
            s << 31
        } else {
            let mut m = f;
            let mut exp = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                exp -= 1;
            }
            (s << 31) | (exp << 23) | ((m & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7f800000 | (f << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (f << 13)
    };
    f32::from_bits(out)
}

fn f32_to_f16_fast(val: f32) -> u16 {
    let b = val.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let f = b & 0x7fffff;
    if e <= 0 {
        s
    } else if e >= 31 {
        s | 0x7c00
    } else {
        s | ((e as u16) << 10) | ((f >> 13) as u16)
    }
}
