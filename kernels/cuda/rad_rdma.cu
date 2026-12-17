#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef struct {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t addr;
    uint8_t gid[16];
} RadRdmaInfo;

typedef struct {
    uint32_t n_rails;
    uint32_t pad;
    RadRdmaInfo rail[2];
} RadRdmaDualInfo;

typedef struct {
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* scq;
    struct ibv_cq* rcq;
    struct ibv_qp* qp;
    struct ibv_mr* send_mr;
    struct ibv_mr* recv_mr;
    uint32_t remote_rkey;
    uint64_t remote_addr;
    uint8_t gid_index;
    uint64_t seq;
    uint64_t completed_seq;
    uint64_t slot_seq[4];
} RadRdmaRail;

typedef struct {
    int n_rails;
    int dual_thresh;
    RadRdmaRail rails[2];
    uint8_t* send_buf;
    uint8_t* recv_buf;
    void* send_dptr;
    void* recv_dptr;
    size_t buf_bytes;
} RadRdmaCtx;

static int find_roce_v2_gid(struct ibv_context* ctx, uint8_t port, union ibv_gid* out_gid) {
    int fallback = -1;
    union ibv_gid fb_gid;
    for (int i = 0; i < 16; ++i) {
        union ibv_gid g;
        if (ibv_query_gid(ctx, port, i, &g) != 0) continue;
        if (g.raw[10] == 0xff && g.raw[11] == 0xff && g.raw[12] == 10 && g.raw[13] == 100) {
            if (i == 3) {
                *out_gid = g;
                return i;
            }
            if (fallback < 0 && (i == 2 || i == 1)) {
                fallback = i;
                fb_gid = g;
            }
        }
    }
    if (fallback >= 0) {
        *out_gid = fb_gid;
        return fallback;
    }
    if (ibv_query_gid(ctx, port, 3, out_gid) == 0) return 3;
    if (ibv_query_gid(ctx, port, 1, out_gid) == 0) return 1;
    ibv_query_gid(ctx, port, 0, out_gid);
    return 0;
}

static struct ibv_device* find_ib_dev(struct ibv_device** dev_list, int num_devs, const char* dev_name, int allow_any) {
    if (dev_name && dev_name[0]) {
        for (int i = 0; i < num_devs; ++i) {
            const char* name = ibv_get_device_name(dev_list[i]);
            if (strcmp(name, dev_name) == 0) {
                struct ibv_context* tc = ibv_open_device(dev_list[i]);
                if (!tc) continue;
                struct ibv_port_attr pa;
                int ok = (ibv_query_port(tc, 1, &pa) == 0 && pa.state == IBV_PORT_ACTIVE);
                ibv_close_device(tc);
                if (ok) return dev_list[i];
            }
        }
    }
    if (!allow_any) return NULL;
    for (int i = 0; i < num_devs; ++i) {
        struct ibv_context* tc = ibv_open_device(dev_list[i]);
        if (!tc) continue;
        struct ibv_port_attr pa;
        int ok = (ibv_query_port(tc, 1, &pa) == 0 && pa.state == IBV_PORT_ACTIVE);
        ibv_close_device(tc);
        if (ok) return dev_list[i];
    }
    return NULL;
}

static int init_rail(
    RadRdmaRail* rl,
    struct ibv_device* dev,
    uint8_t* send_buf,
    uint8_t* recv_buf,
    size_t total_bytes,
    RadRdmaInfo* out_info
) {
    rl->ctx = ibv_open_device(dev);
    if (!rl->ctx) return -1;
    rl->pd = ibv_alloc_pd(rl->ctx);
    rl->scq = ibv_create_cq(rl->ctx, 128, NULL, NULL, 0);
    rl->rcq = ibv_create_cq(rl->ctx, 128, NULL, NULL, 0);
    if (!rl->pd || !rl->scq || !rl->rcq) return -2;

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    rl->send_mr = ibv_reg_mr(rl->pd, send_buf, total_bytes, access);
    rl->recv_mr = ibv_reg_mr(rl->pd, recv_buf, total_bytes, access);
    if (!rl->send_mr || !rl->recv_mr) return -3;

    struct ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.send_cq = rl->scq;
    qia.recv_cq = rl->rcq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 128;
    qia.cap.max_recv_wr = 64;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 512;
    rl->qp = ibv_create_qp(rl->pd, &qia);
    if (!rl->qp) return -4;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = access;
    if (ibv_modify_qp(rl->qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        return -5;
    }

    union ibv_gid gid;
    rl->gid_index = (uint8_t)find_roce_v2_gid(rl->ctx, 1, &gid);
    out_info->qpn = rl->qp->qp_num;
    out_info->psn = 0x12345;
    out_info->rkey = rl->recv_mr->rkey;
    out_info->addr = (uint64_t)(uintptr_t)recv_buf;
    memcpy(out_info->gid, gid.raw, 16);
    return 0;
}

static void close_rail(RadRdmaRail* rl) {
    if (rl->qp) ibv_destroy_qp(rl->qp);
    if (rl->scq) ibv_destroy_cq(rl->scq);
    if (rl->rcq) ibv_destroy_cq(rl->rcq);
    if (rl->send_mr) ibv_dereg_mr(rl->send_mr);
    if (rl->recv_mr) ibv_dereg_mr(rl->recv_mr);
    if (rl->pd) ibv_dealloc_pd(rl->pd);
    if (rl->ctx) ibv_close_device(rl->ctx);
    memset(rl, 0, sizeof(*rl));
}

static int connect_rail(RadRdmaRail* rl, const RadRdmaInfo* remote_info) {
    rl->remote_rkey = remote_info->rkey;
    rl->remote_addr = remote_info->addr;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = remote_info->qpn;
    attr.rq_psn = remote_info->psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.sgid_index = rl->gid_index;
    attr.ah_attr.grh.hop_limit = 64;
    memcpy(attr.ah_attr.grh.dgid.raw, remote_info->gid, 16);

    int flags = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    if (ibv_modify_qp(rl->qp, &attr, flags) != 0) return -2;

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = 0x12345;
    attr.max_rd_atomic = 1;
    flags = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    if (ibv_modify_qp(rl->qp, &attr, flags) != 0) return -3;

    for (int i = 0; i < 32; ++i) {
        struct ibv_recv_wr rwr;
        struct ibv_recv_wr* bad_rwr = NULL;
        memset(&rwr, 0, sizeof(rwr));
        rwr.wr_id = (uint64_t)i;
        if (ibv_post_recv(rl->qp, &rwr, &bad_rwr) != 0) return -4;
    }
    return 0;
}

static inline size_t rdma_slot_offset(const RadRdmaCtx* r, int slot) {
    if (slot == 1) return r->buf_bytes;
    if (slot == 2) return r->buf_bytes * 2;
    if (slot == 3) return r->buf_bytes * 2 + 65536;
    return 0;
}

static int rail_drain_nonblock(RadRdmaRail* rl) {
    struct ibv_wc swc;
    int n;
    while ((n = ibv_poll_cq(rl->scq, 1, &swc)) > 0) {
        if (swc.status != IBV_WC_SUCCESS) return -3;
        if (swc.wr_id > rl->completed_seq) rl->completed_seq = swc.wr_id;
    }
    return n < 0 ? -3 : 0;
}

static int rail_drain_until(RadRdmaRail* rl, uint64_t target_seq) {
    while (rl->completed_seq < target_seq) {
        struct ibv_wc swc;
        int n = ibv_poll_cq(rl->scq, 1, &swc);
        if (n < 0) return -3;
        if (n == 0) continue;
        if (swc.status != IBV_WC_SUCCESS) return -3;
        if (swc.wr_id > rl->completed_seq) rl->completed_seq = swc.wr_id;
    }
    return 0;
}

extern "C" {

void* rad_rdma_init_dual(const char* dev0, const char* dev1, size_t buf_bytes, RadRdmaDualInfo* local_info) {
    memset(local_info, 0, sizeof(*local_info));
    int num_devs = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs == 0) return NULL;

    struct ibv_device* d0 = find_ib_dev(dev_list, num_devs, dev0, 1);
    if (!d0) {
        ibv_free_device_list(dev_list);
        return NULL;
    }
    struct ibv_device* d1 = NULL;
    const char* single_env = getenv("RAD_RDMA_SINGLE_RAIL");
    if (!(single_env && single_env[0] == '1')) {
        d1 = find_ib_dev(dev_list, num_devs, dev1, 0);
        if (d1 == d0) d1 = NULL;
    }

    RadRdmaCtx* r = (RadRdmaCtx*)calloc(1, sizeof(RadRdmaCtx));
    r->buf_bytes = buf_bytes;
    r->dual_thresh = 32768;
    const char* th_env = getenv("RAD_RDMA_DUAL_THRESH");
    if (th_env && th_env[0]) {
        int tv = atoi(th_env);
        if (tv >= 4096) r->dual_thresh = tv;
    }
    size_t total_bytes = buf_bytes * 2 + 131072;
    if (cudaHostAlloc((void**)&r->send_buf, total_bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**)&r->recv_buf, total_bytes, cudaHostAllocMapped) != cudaSuccess) {
        ibv_free_device_list(dev_list);
        if (r->send_buf) cudaFreeHost(r->send_buf);
        if (r->recv_buf) cudaFreeHost(r->recv_buf);
        free(r);
        return NULL;
    }
    cudaHostGetDevicePointer(&r->send_dptr, r->send_buf, 0);
    cudaHostGetDevicePointer(&r->recv_dptr, r->recv_buf, 0);
    memset(r->send_buf, 0, total_bytes);
    memset(r->recv_buf, 0, total_bytes);

    if (init_rail(&r->rails[0], d0, r->send_buf, r->recv_buf, total_bytes, &local_info->rail[0]) != 0) {
        close_rail(&r->rails[0]);
        ibv_free_device_list(dev_list);
        cudaFreeHost(r->send_buf);
        cudaFreeHost(r->recv_buf);
        free(r);
        return NULL;
    }
    r->n_rails = 1;
    if (d1 != NULL) {
        if (init_rail(&r->rails[1], d1, r->send_buf, r->recv_buf, total_bytes, &local_info->rail[1]) == 0) {
            r->n_rails = 2;
        } else {
            close_rail(&r->rails[1]);
        }
    }
    ibv_free_device_list(dev_list);
    local_info->n_rails = (uint32_t)r->n_rails;
    return (void*)r;
}

int rad_rdma_connect_dual(void* handle, const RadRdmaDualInfo* remote_info) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || !remote_info || remote_info->n_rails < 1) return -1;
    int rc = connect_rail(&r->rails[0], &remote_info->rail[0]);
    if (rc != 0) return rc;
    if (r->n_rails == 2 && remote_info->n_rails >= 2) {
        if (connect_rail(&r->rails[1], &remote_info->rail[1]) != 0) {
            close_rail(&r->rails[1]);
            r->n_rails = 1;
        }
    } else if (r->n_rails == 2) {
        close_rail(&r->rails[1]);
        r->n_rails = 1;
    }
    return 0;
}

int rad_rdma_num_rails(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? r->n_rails : 0;
}

void* rad_rdma_init(const char* dev_name, size_t buf_bytes, RadRdmaInfo* local_info) {
    RadRdmaDualInfo dinfo;
    void* h = rad_rdma_init_dual(dev_name, NULL, buf_bytes, &dinfo);
    if (!h) return NULL;
    *local_info = dinfo.rail[0];
    return h;
}

int rad_rdma_connect(void* handle, const RadRdmaInfo* remote_info) {
    RadRdmaDualInfo dinfo;
    memset(&dinfo, 0, sizeof(dinfo));
    dinfo.n_rails = 1;
    dinfo.rail[0] = *remote_info;
    return rad_rdma_connect_dual(handle, &dinfo);
}

void* rad_rdma_send_dptr(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? r->send_dptr : NULL;
}

void* rad_rdma_send_dptr_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)((uint8_t*)r->send_dptr + rdma_slot_offset(r, slot)) : NULL;
}

void* rad_rdma_recv_dptr(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? r->recv_dptr : NULL;
}

void* rad_rdma_recv_dptr_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)((uint8_t*)r->recv_dptr + rdma_slot_offset(r, slot)) : NULL;
}

int rad_rdma_drain_send(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r) return 0;
    for (int i = 0; i < r->n_rails; ++i) {
        int rc = rail_drain_until(&r->rails[i], r->rails[i].seq);
        if (rc != 0) return rc;
    }
    return 0;
}

int rad_rdma_drain_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || slot < 0 || slot >= 4) return 0;
    for (int i = 0; i < r->n_rails; ++i) {
        int rc = rail_drain_until(&r->rails[i], r->rails[i].slot_seq[slot]);
        if (rc != 0) return rc;
    }
    return 0;
}

int rad_rdma_exchange_mapped_slot(void* handle, int n_bytes, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    size_t max_bytes = (slot >= 2) ? 65536 : r->buf_bytes;
    if (!r || slot < 0 || slot >= 4 || n_bytes < 0 || (size_t)n_bytes > max_bytes) return -1;

    size_t off = rdma_slot_offset(r, slot);
    int use_dual = (r->n_rails == 2 && slot < 2 && n_bytes >= r->dual_thresh);

    if (!use_dual) {
        RadRdmaRail* rl = &r->rails[0];
        int rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (rl->slot_seq[slot] > rl->completed_seq) {
            rc = rail_drain_until(rl, rl->slot_seq[slot]);
            if (rc != 0) return rc;
        }
        if (r->n_rails == 2 && r->rails[1].slot_seq[slot] > r->rails[1].completed_seq) {
            rc = rail_drain_until(&r->rails[1], r->rails[1].slot_seq[slot]);
            if (rc != 0) return rc;
        }

        struct ibv_sge sge;
        sge.addr = (uint64_t)(uintptr_t)(r->send_buf + off);
        sge.length = (uint32_t)n_bytes;
        sge.lkey = rl->send_mr->lkey;

        struct ibv_send_wr wr;
        struct ibv_send_wr* bad_wr = NULL;
        memset(&wr, 0, sizeof(wr));
        uint64_t seq = ++rl->seq;
        wr.wr_id = seq;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED | ((n_bytes <= 512) ? IBV_SEND_INLINE : 0);
        wr.imm_data = (uint32_t)seq;
        wr.wr.rdma.remote_addr = rl->remote_addr + off;
        wr.wr.rdma.rkey = rl->remote_rkey;
        if (ibv_post_send(rl->qp, &wr, &bad_wr) != 0) return -2;
        rl->slot_seq[slot] = seq;

        struct ibv_wc wc;
        while (ibv_poll_cq(rl->rcq, 1, &wc) == 0) {}
        if (wc.status != IBV_WC_SUCCESS) return -4;
        struct ibv_recv_wr rwr;
        struct ibv_recv_wr* bad_rwr = NULL;
        memset(&rwr, 0, sizeof(rwr));
        rwr.wr_id = wc.wr_id;
        ibv_post_recv(rl->qp, &rwr, &bad_rwr);

        rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (slot == 0 || slot == 1) {
            int other = slot ^ 1;
            if (rl->slot_seq[other] > rl->completed_seq) {
                rc = rail_drain_until(rl, rl->slot_seq[other]);
                if (rc != 0) return rc;
            }
        }
        __sync_synchronize();
        return 0;
    }

    for (int i = 0; i < 2; ++i) {
        RadRdmaRail* rl = &r->rails[i];
        int rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (rl->slot_seq[slot] > rl->completed_seq) {
            rc = rail_drain_until(rl, rl->slot_seq[slot]);
            if (rc != 0) return rc;
        }
    }

    size_t half0 = ((size_t)n_bytes >> 1) & ~(size_t)63;
    size_t half1 = (size_t)n_bytes - half0;
    size_t offs[2] = {off, off + half0};
    size_t lens[2] = {half0, half1};

    for (int i = 0; i < 2; ++i) {
        RadRdmaRail* rl = &r->rails[i];
        struct ibv_sge sge;
        sge.addr = (uint64_t)(uintptr_t)(r->send_buf + offs[i]);
        sge.length = (uint32_t)lens[i];
        sge.lkey = rl->send_mr->lkey;

        struct ibv_send_wr wr;
        struct ibv_send_wr* bad_wr = NULL;
        memset(&wr, 0, sizeof(wr));
        uint64_t seq = ++rl->seq;
        wr.wr_id = seq;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.imm_data = (uint32_t)seq;
        wr.wr.rdma.remote_addr = rl->remote_addr + offs[i];
        wr.wr.rdma.rkey = rl->remote_rkey;
        if (ibv_post_send(rl->qp, &wr, &bad_wr) != 0) return -2;
        rl->slot_seq[slot] = seq;
    }

    int got0 = 0, got1 = 0;
    while (!got0 || !got1) {
        if (!got0) {
            struct ibv_wc wc;
            int n = ibv_poll_cq(r->rails[0].rcq, 1, &wc);
            if (n < 0) return -4;
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) return -4;
                struct ibv_recv_wr rwr;
                struct ibv_recv_wr* bad_rwr = NULL;
                memset(&rwr, 0, sizeof(rwr));
                rwr.wr_id = wc.wr_id;
                ibv_post_recv(r->rails[0].qp, &rwr, &bad_rwr);
                got0 = 1;
            }
        }
        if (!got1) {
            struct ibv_wc wc;
            int n = ibv_poll_cq(r->rails[1].rcq, 1, &wc);
            if (n < 0) return -4;
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) return -4;
                struct ibv_recv_wr rwr;
                struct ibv_recv_wr* bad_rwr = NULL;
                memset(&rwr, 0, sizeof(rwr));
                rwr.wr_id = wc.wr_id;
                ibv_post_recv(r->rails[1].qp, &rwr, &bad_rwr);
                got1 = 1;
            }
        }
    }

    int other = slot ^ 1;
    for (int i = 0; i < 2; ++i) {
        RadRdmaRail* rl = &r->rails[i];
        int rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (rl->slot_seq[other] > rl->completed_seq) {
            rc = rail_drain_until(rl, rl->slot_seq[other]);
            if (rc != 0) return rc;
        }
    }
    __sync_synchronize();
    return 0;
}

int rad_rdma_exchange_mapped(void* handle, int n_bytes) {
    return rad_rdma_exchange_mapped_slot(handle, n_bytes, 0);
}

void* rad_rdma_send_hptr(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)r->send_buf : NULL;
}

void* rad_rdma_send_hptr_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)(r->send_buf + rdma_slot_offset(r, slot)) : NULL;
}

void* rad_rdma_recv_hptr(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)r->recv_buf : NULL;
}

void* rad_rdma_recv_hptr_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)(r->recv_buf + rdma_slot_offset(r, slot)) : NULL;
}

void rad_rdma_close(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r) return;
    for (int i = 0; i < r->n_rails; ++i) {
        close_rail(&r->rails[i]);
    }
    if (r->send_buf) cudaFreeHost(r->send_buf);
    if (r->recv_buf) cudaFreeHost(r->recv_buf);
    free(r);
}

}
