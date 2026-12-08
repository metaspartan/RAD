#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t addr;
    uint8_t gid[16];
} RadClusterRdmaInfo;

typedef struct {
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* scq;
    struct ibv_cq* rcq;
    struct ibv_qp* qp;
    struct ibv_mr* send_mr;
    struct ibv_mr* recv_mr;
    uint8_t* send_buf;
    uint8_t* recv_buf;
    size_t buf_bytes;
    uint32_t remote_rkey;
    uint64_t remote_addr;
    uint8_t gid_index;
    uint64_t seq;
    int pending_send;
} RadClusterRdmaCtx;

static int match_ipv4_gid(struct ibv_context* ctx, uint8_t port, const uint8_t* ipv4, union ibv_gid* out_gid) {
    int best = -1;
    union ibv_gid best_g;
    memset(&best_g, 0, sizeof(best_g));
    for (int i = 0; i < 16; ++i) {
        union ibv_gid g;
        if (ibv_query_gid(ctx, port, i, &g) != 0) continue;
        if (g.raw[10] == 0xff && g.raw[11] == 0xff) {
            if (ipv4 && memcmp(&g.raw[12], ipv4, 4) == 0) {
                best = i;
                best_g = g;
                if (i == 3) break;
            } else if (!ipv4 && best < 0) {
                best = i;
                best_g = g;
            }
        }
    }
    if (best >= 0) {
        *out_gid = best_g;
        return best;
    }
    return -1;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void* rad_cluster_rdma_init(const uint8_t* local_ipv4, size_t buf_bytes, RadClusterRdmaInfo* out_info) {
    if (!out_info || buf_bytes == 0) return NULL;
    int num_devs = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs == 0) return NULL;

    struct ibv_context* chosen_ctx = NULL;
    union ibv_gid chosen_gid;
    int chosen_gid_idx = -1;
    const char* env_dev = getenv("RAD_RDMA_DEV");

    for (int pass = 0; pass < 2 && !chosen_ctx; ++pass) {
        for (int i = 0; i < num_devs; ++i) {
            const char* name = ibv_get_device_name(dev_list[i]);
            if (env_dev && env_dev[0] && strcmp(name, env_dev) != 0) continue;
            struct ibv_context* tc = ibv_open_device(dev_list[i]);
            if (!tc) continue;
            struct ibv_port_attr pa;
            if (ibv_query_port(tc, 1, &pa) != 0 || pa.state != IBV_PORT_ACTIVE) {
                ibv_close_device(tc);
                continue;
            }
            union ibv_gid g;
            int gi = (pass == 0 && local_ipv4) ? match_ipv4_gid(tc, 1, local_ipv4, &g) : match_ipv4_gid(tc, 1, NULL, &g);
            if (gi < 0 && pass == 1) {
                if (ibv_query_gid(tc, 1, 3, &g) == 0) gi = 3;
                else if (ibv_query_gid(tc, 1, 1, &g) == 0) gi = 1;
                else if (ibv_query_gid(tc, 1, 0, &g) == 0) gi = 0;
            }
            if (gi >= 0) {
                chosen_ctx = tc;
                chosen_gid = g;
                chosen_gid_idx = gi;
                break;
            }
            ibv_close_device(tc);
        }
    }
    ibv_free_device_list(dev_list);
    if (!chosen_ctx) return NULL;

    RadClusterRdmaCtx* r = (RadClusterRdmaCtx*)calloc(1, sizeof(RadClusterRdmaCtx));
    if (!r) {
        ibv_close_device(chosen_ctx);
        return NULL;
    }
    r->ctx = chosen_ctx;
    r->gid_index = (uint8_t)chosen_gid_idx;
    r->buf_bytes = buf_bytes;
    r->pd = ibv_alloc_pd(r->ctx);
    r->scq = ibv_create_cq(r->ctx, 64, NULL, NULL, 0);
    r->rcq = ibv_create_cq(r->ctx, 64, NULL, NULL, 0);
    if (!r->pd || !r->scq || !r->rcq) goto fail;

    size_t alloc_bytes = buf_bytes * 2u;
    if (posix_memalign((void**)&r->send_buf, 4096, alloc_bytes) != 0 ||
        posix_memalign((void**)&r->recv_buf, 4096, alloc_bytes) != 0) {
        goto fail;
    }
    memset(r->send_buf, 0, alloc_bytes);
    memset(r->recv_buf, 0, alloc_bytes);

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    r->send_mr = ibv_reg_mr(r->pd, r->send_buf, alloc_bytes, access);
    r->recv_mr = ibv_reg_mr(r->pd, r->recv_buf, alloc_bytes, access);
    if (!r->send_mr || !r->recv_mr) goto fail;

    struct ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.send_cq = r->scq;
    qia.recv_cq = r->rcq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 64;
    qia.cap.max_recv_wr = 64;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 512;
    r->qp = ibv_create_qp(r->pd, &qia);
    if (!r->qp) goto fail;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = access;
    if (ibv_modify_qp(r->qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        goto fail;
    }

    out_info->qpn = r->qp->qp_num;
    out_info->psn = 0x12345u;
    out_info->rkey = r->recv_mr->rkey;
    out_info->addr = (uint64_t)(uintptr_t)r->recv_buf;
    memcpy(out_info->gid, chosen_gid.raw, 16);
    return (void*)r;

fail:
    if (r->qp) ibv_destroy_qp(r->qp);
    if (r->send_mr) ibv_dereg_mr(r->send_mr);
    if (r->recv_mr) ibv_dereg_mr(r->recv_mr);
    if (r->send_buf) free(r->send_buf);
    if (r->recv_buf) free(r->recv_buf);
    if (r->scq) ibv_destroy_cq(r->scq);
    if (r->rcq) ibv_destroy_cq(r->rcq);
    if (r->pd) ibv_dealloc_pd(r->pd);
    if (r->ctx) ibv_close_device(r->ctx);
    free(r);
    return NULL;
}

int rad_cluster_rdma_connect(void* handle, const RadClusterRdmaInfo* remote_info) {
    RadClusterRdmaCtx* r = (RadClusterRdmaCtx*)handle;
    if (!r || !remote_info) return -1;
    r->remote_rkey = remote_info->rkey;
    r->remote_addr = remote_info->addr;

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
    attr.ah_attr.grh.sgid_index = r->gid_index;
    attr.ah_attr.grh.hop_limit = 64;
    memcpy(attr.ah_attr.grh.dgid.raw, remote_info->gid, 16);

    int flags = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    if (ibv_modify_qp(r->qp, &attr, flags) != 0) return -2;

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = 0x12345u;
    attr.max_rd_atomic = 1;
    flags = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    if (ibv_modify_qp(r->qp, &attr, flags) != 0) return -3;

    for (int i = 0; i < 32; ++i) {
        struct ibv_recv_wr rwr;
        struct ibv_recv_wr* bad_rwr = NULL;
        memset(&rwr, 0, sizeof(rwr));
        rwr.wr_id = (uint64_t)i;
        if (ibv_post_recv(r->qp, &rwr, &bad_rwr) != 0) return -4;
    }
    return 0;
}

int rad_cluster_rdma_exchange(void* handle, uint32_t n_bytes, uint32_t tag, uint32_t* out_imm) {
    RadClusterRdmaCtx* r = (RadClusterRdmaCtx*)handle;
    if (!r || (size_t)n_bytes > r->buf_bytes) return -1;

    if (r->pending_send) {
        struct ibv_wc swc;
        uint64_t spins = 0;
        uint64_t t0 = 0;
        while (ibv_poll_cq(r->scq, 1, &swc) == 0) {
            if ((++spins & 0xFFFFu) == 0) {
                if (t0 == 0) t0 = now_ns();
                else if (now_ns() - t0 > 15000000000ULL) return -6;
            }
        }
        r->pending_send = 0;
        if (swc.status != IBV_WC_SUCCESS) return -3;
    }

    uint64_t slot = r->seq & 1ULL;
    size_t slot_off = (size_t)slot * r->buf_bytes;
    struct ibv_sge sge;
    sge.addr = (uint64_t)(uintptr_t)(r->send_buf + slot_off);
    sge.length = n_bytes;
    sge.lkey = r->send_mr->lkey;

    struct ibv_send_wr wr;
    struct ibv_send_wr* bad_wr = NULL;
    memset(&wr, 0, sizeof(wr));
    uint64_t seq = ++r->seq;
    wr.wr_id = seq;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.send_flags = IBV_SEND_SIGNALED | ((n_bytes <= 512u) ? IBV_SEND_INLINE : 0);
    wr.imm_data = tag;
    wr.wr.rdma.remote_addr = r->remote_addr + (uint64_t)slot_off;
    wr.wr.rdma.rkey = r->remote_rkey;
    if (ibv_post_send(r->qp, &wr, &bad_wr) != 0) return -2;
    r->pending_send = 1;

    struct ibv_wc wc;
    uint64_t spins = 0;
    uint64_t t0 = 0;
    while (ibv_poll_cq(r->rcq, 1, &wc) == 0) {
        if ((++spins & 0xFFFFu) == 0) {
            if (t0 == 0) t0 = now_ns();
            else if (now_ns() - t0 > 60000000000ULL) return -5;
        }
    }
    if (wc.status != IBV_WC_SUCCESS) return -4;
    if (out_imm) *out_imm = wc.imm_data;

    struct ibv_recv_wr rwr;
    struct ibv_recv_wr* bad_rwr = NULL;
    memset(&rwr, 0, sizeof(rwr));
    rwr.wr_id = wc.wr_id;
    ibv_post_recv(r->qp, &rwr, &bad_rwr);
    return 0;
}

uint8_t* rad_cluster_rdma_send_ptr(void* handle) {
    RadClusterRdmaCtx* r = (RadClusterRdmaCtx*)handle;
    if (!r) return NULL;
    return r->send_buf + (size_t)(r->seq & 1ULL) * r->buf_bytes;
}

uint8_t* rad_cluster_rdma_recv_ptr(void* handle) {
    RadClusterRdmaCtx* r = (RadClusterRdmaCtx*)handle;
    if (!r) return NULL;
    uint64_t prev = (r->seq > 0ULL) ? ((r->seq - 1ULL) & 1ULL) : 0ULL;
    return r->recv_buf + (size_t)prev * r->buf_bytes;
}

void rad_cluster_rdma_close(void* handle) {
    RadClusterRdmaCtx* r = (RadClusterRdmaCtx*)handle;
    if (!r) return;
    if (r->qp) ibv_destroy_qp(r->qp);
    if (r->scq) ibv_destroy_cq(r->scq);
    if (r->rcq) ibv_destroy_cq(r->rcq);
    if (r->send_mr) ibv_dereg_mr(r->send_mr);
    if (r->recv_mr) ibv_dereg_mr(r->recv_mr);
    if (r->pd) ibv_dealloc_pd(r->pd);
    if (r->ctx) ibv_close_device(r->ctx);
    if (r->send_buf) free(r->send_buf);
    if (r->recv_buf) free(r->recv_buf);
    free(r);
}
