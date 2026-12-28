#ifndef HEXLIGHT_HTP_CDSP_ABI_H
#define HEXLIGHT_HTP_CDSP_ABI_H

/* Clean-room CDSP ABI declarations (zero Qualcomm SDK headers required). */

#include <stddef.h>
#include <stdint.h>

#if defined(HTP_FREESTANDING_ABI)
extern void *memcpy(void *dst, const void *src, __SIZE_TYPE__ n);
extern void *memset(void *dst, int c, __SIZE_TYPE__ n);
#else
#include <string.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef int AEEResult;

#ifdef __hexagon__
#define AEE_EOFFSET 0x80000400u
#else
#define AEE_EOFFSET 0x00000000u
#endif

#define AEE_SUCCESS ((AEEResult) 0)
#define AEE_EFAILED ((AEEResult) (AEE_EOFFSET + 0x001u))
#define AEE_ENOMEMORY ((AEEResult) (AEE_EOFFSET + 0x002u))
#define AEE_EEXPIRED ((AEEResult) (AEE_EOFFSET + 0x00Cu))
#define AEE_EBADSTATE ((AEEResult) (AEE_EOFFSET + 0x00Du))
#define AEE_EBADPARM ((AEEResult) (AEE_EOFFSET + 0x00Eu))
#define AEE_EBADITEM ((AEEResult) (AEE_EOFFSET + 0x010u))
#define AEE_EUNSUPPORTED ((AEEResult) (AEE_EOFFSET + 0x014u))
#define AEE_EITEMBUSY ((AEEResult) (AEE_EOFFSET + 0x020u))
#define AEE_ENOSUCHMAP ((AEEResult) (AEE_EOFFSET + 0x048u))
#define AEE_EWOULDBLOCK 516
#define AEE_EQURTTHREADCREATE ((AEEResult) (AEE_EOFFSET + 0x14Bu))

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;

typedef struct {
    void *pv;
    uint32_t nLen;
} remote_buf;

typedef struct {
    int32_t fd;
    uint32_t offset;
} remote_dma_handle;

typedef union {
    remote_buf buf;
    remote_handle h;
    remote_handle64 h64;
    remote_dma_handle dma;
} remote_arg;

#define REMOTE_SCALARS_METHOD(dw) (((uint32_t) (dw) >> 24u) & 0x1Fu)
#define REMOTE_SCALARS_INBUFS(dw) (((uint32_t) (dw) >> 16u) & 0xFFu)
#define REMOTE_SCALARS_OUTBUFS(dw) (((uint32_t) (dw) >> 8u) & 0xFFu)
#define REMOTE_SCALARS_INHANDLES(dw) (((uint32_t) (dw) >> 4u) & 0x0Fu)
#define REMOTE_SCALARS_OUTHANDLES(dw) ((uint32_t) (dw) & 0x0Fu)
#define REMOTE_SCALARS_MAKEX(nAttr, nMethod, nIn, nOut, noIn, noOut) \
    ((((uint32_t) (nAttr) & 0x7u) << 29u) | \
     (((uint32_t) (nMethod) & 0x1Fu) << 24u) | \
     (((uint32_t) (nIn) & 0xFFu) << 16u) | \
     (((uint32_t) (nOut) & 0xFFu) << 8u) | \
     (((uint32_t) (noIn) & 0x0Fu) << 4u) | \
     ((uint32_t) (noOut) & 0x0Fu))

#define QURT_EOK 0
#define QURT_SIGNAL_ATTR_WAIT_ANY 0u
#define QURT_THREAD_ATTR_CREATE_LEGACY 0u
#define QURT_THREAD_ATTR_CREATE_JOINABLE 1u
#define QURT_THREAD_ATTR_NAME_MAXLEN 16u

typedef enum {
    QURT_HVX_MODE_64B = 0,
    QURT_HVX_MODE_128B = 1
} qurt_hvx_mode_t;

typedef unsigned int qurt_thread_t;

typedef struct _qurt_thread_attr {
    char name[QURT_THREAD_ATTR_NAME_MAXLEN];
    unsigned char tcb_partition;
    unsigned char stid;
    unsigned short priority;
    unsigned char autostack:1;
    unsigned char group_id:6;
    unsigned char reserved:1;
    unsigned char bus_priority;
    unsigned short timetest_id;
    unsigned int stack_size;
    void *stack_addr;
    unsigned short detach_state;
} qurt_thread_attr_t;

typedef union {
    unsigned long long int raw;
    struct {
        unsigned int signals;
        unsigned int waiting;
        unsigned int queue;
        unsigned int attribute;
    } X;
} qurt_signal_t;

typedef qurt_signal_t qurt_anysignal_t;

typedef struct qurt_sysenv_max_hthreads {
    unsigned int max_hthreads;
} qurt_sysenv_max_hthreads_t;

typedef enum {
    QURT_MEM_ICACHE = 0,
    QURT_MEM_DCACHE = 1
} qurt_mem_cache_type_t;

typedef enum {
    QURT_MEM_CACHE_FLUSH = 0,
    QURT_MEM_CACHE_INVALIDATE = 1,
    QURT_MEM_CACHE_FLUSH_INVALIDATE = 2,
    QURT_MEM_CACHE_FLUSH_ALL = 3,
    QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL = 4
} qurt_mem_cache_op_t;

int qurt_thread_create(
    qurt_thread_t *thread_id,
    qurt_thread_attr_t *attr,
    void (*entrypoint)(void *),
    void *args
);
int qurt_thread_join(unsigned int tid, int *status);
void qurt_thread_exit(int status);
qurt_thread_t qurt_thread_get_id(void);
int qurt_thread_get_priority(qurt_thread_t threadid);
void qurt_signal_init(qurt_signal_t *signal);
void qurt_signal_destroy(qurt_signal_t *signal);
unsigned int qurt_signal_wait(qurt_signal_t *signal, unsigned int mask, unsigned int attr);
unsigned int qurt_anysignal_set(qurt_anysignal_t *signal, unsigned int mask);
unsigned int qurt_anysignal_clear(qurt_anysignal_t *signal, unsigned int mask);
int qurt_hvx_lock(qurt_hvx_mode_t lock_mode);
int qurt_hvx_unlock(void);
int qurt_hvx_get_units(void);
int qurt_sysenv_get_max_hw_threads(qurt_sysenv_max_hthreads_t *mhwt);
int qurt_mem_cache_clean(
    uint32_t addr,
    uint32_t size,
    qurt_mem_cache_op_t opcode,
    qurt_mem_cache_type_t type
);

static inline void qurt_thread_attr_init(qurt_thread_attr_t *attr) {
    memset(attr, 0, sizeof(*attr));
    attr->priority = 254u;
    attr->bus_priority = 255u;
    attr->timetest_id = (unsigned short) (-2);
    attr->detach_state = QURT_THREAD_ATTR_CREATE_LEGACY;
}

static inline void qurt_thread_attr_set_name(qurt_thread_attr_t *attr, const char *name) {
    uint32_t i = 0u;
    while (i + 1u < QURT_THREAD_ATTR_NAME_MAXLEN && name[i] != '\0') {
        attr->name[i] = name[i];
        ++i;
    }
    attr->name[i] = '\0';
}

static inline void qurt_thread_attr_set_stack_addr(qurt_thread_attr_t *attr, void *addr) {
    attr->stack_addr = addr;
}

static inline void qurt_thread_attr_set_stack_size(qurt_thread_attr_t *attr, unsigned int sz) {
    attr->stack_size = sz;
}

static inline void qurt_thread_attr_set_detachstate(qurt_thread_attr_t *attr, unsigned short ds) {
    attr->detach_state = ds;
}

static inline void qurt_thread_attr_set_priority(qurt_thread_attr_t *attr, unsigned short prio) {
    attr->priority = prio;
}

static inline void qurt_anysignal_init(qurt_anysignal_t *signal) {
    qurt_signal_init(signal);
}

static inline void qurt_anysignal_destroy(qurt_anysignal_t *signal) {
    qurt_signal_destroy(signal);
}

static inline unsigned int qurt_anysignal_wait(qurt_anysignal_t *signal, unsigned int mask) {
    return qurt_signal_wait(signal, mask, QURT_SIGNAL_ATTR_WAIT_ANY);
}

#define HAP_COMPUTE_RES_API_VERSION 0x0300u
#define HAP_COMPUTE_RES_NOT_SUPPORTED ((int) 0x80000404u)

typedef struct {
    unsigned long long attributes[20];
} compute_res_attr_t;

typedef struct {
    unsigned int page_size;
    unsigned int num_pages;
} compute_res_vtcm_page_def_t;

typedef struct {
    unsigned int block_size;
    unsigned int page_list_len;
    compute_res_vtcm_page_def_t page_list[8];
} compute_res_vtcm_page_t;

int __attribute__((weak)) compute_resource_attr_init(compute_res_attr_t *attr);
int __attribute__((weak)) compute_resource_attr_init_v2(
    compute_res_attr_t *attr,
    unsigned int size,
    unsigned int version
);
int __attribute__((weak)) compute_resource_attr_set_vtcm_param(
    compute_res_attr_t *attr,
    unsigned int vtcm_size,
    unsigned char b_single_page
);
void *__attribute__((weak)) compute_resource_attr_get_vtcm_ptr(compute_res_attr_t *attr);
int __attribute__((weak)) compute_resource_query_VTCM(
    unsigned int application_id,
    unsigned int *total_block_size,
    compute_res_vtcm_page_t *total_block_layout,
    unsigned int *avail_block_size,
    compute_res_vtcm_page_t *avail_block_layout
);
unsigned int __attribute__((weak)) compute_resource_acquire(
    compute_res_attr_t *attr,
    unsigned int timeout_us
);
int __attribute__((weak)) compute_resource_release(unsigned int context_id);

static inline int HAP_compute_res_attr_init(compute_res_attr_t *attr) {
    if (compute_resource_attr_init_v2) {
        int r = compute_resource_attr_init_v2(
            attr, (unsigned int) sizeof(*attr), HAP_COMPUTE_RES_API_VERSION
        );
        if (r != 0 && compute_resource_attr_init) {
            r = compute_resource_attr_init(attr);
        }
        return r;
    }
    return compute_resource_attr_init
        ? compute_resource_attr_init(attr) : HAP_COMPUTE_RES_NOT_SUPPORTED;
}

static inline int HAP_compute_res_attr_set_vtcm_param(
    compute_res_attr_t *attr,
    unsigned int vtcm_size,
    unsigned char b_single_page
) {
    return compute_resource_attr_set_vtcm_param
        ? compute_resource_attr_set_vtcm_param(attr, vtcm_size, b_single_page)
        : HAP_COMPUTE_RES_NOT_SUPPORTED;
}

static inline void *HAP_compute_res_attr_get_vtcm_ptr(compute_res_attr_t *attr) {
    return compute_resource_attr_get_vtcm_ptr
        ? compute_resource_attr_get_vtcm_ptr(attr) : NULL;
}

static inline int HAP_compute_res_query_VTCM(
    unsigned int application_id,
    unsigned int *total_block_size,
    compute_res_vtcm_page_t *total_block_layout,
    unsigned int *avail_block_size,
    compute_res_vtcm_page_t *avail_block_layout
) {
    return compute_resource_query_VTCM
        ? compute_resource_query_VTCM(
              application_id, total_block_size, total_block_layout,
              avail_block_size, avail_block_layout
          )
        : HAP_COMPUTE_RES_NOT_SUPPORTED;
}

static inline unsigned int HAP_compute_res_acquire(
    compute_res_attr_t *attr,
    unsigned int timeout_us
) {
    return compute_resource_acquire ? compute_resource_acquire(attr, timeout_us) : 0u;
}

static inline int HAP_compute_res_release(unsigned int context_id) {
    return compute_resource_release
        ? compute_resource_release(context_id) : HAP_COMPUTE_RES_NOT_SUPPORTED;
}

#define HAP_PROT_READ 0x01
#define HAP_PROT_WRITE 0x02
#define HAP_MEM_CACHE_WRITEBACK 0x10
#define HAP_MEM_FLAGS_EXTENDED_MAP 2

typedef enum {
    HAP_MEM_LOG_BLOCKS = 1,
    HAP_MEM_SET_MARKER = 2,
    HAP_MEM_MAP = 3,
    HAP_MEM_UNMAP = 4,
    HAP_RESERVE_VA = 5,
    HAP_UNRESERVE_VA = 6,
    HAP_GET_FD_INFO = 7
} HAP_mem_req_t;

typedef struct {
    int marker_type;
    uint16_t instance;
} HAP_mem_marker_payload_t;

typedef struct {
    uint64_t addr;
    uint64_t len;
    int prot;
    int flags;
    int fd;
    uint64_t dsp_pa;
    uint64_t dsp_va;
} HAP_mem_map_t;

typedef struct {
    uint64_t dsp_va;
    uint64_t len;
} HAP_mem_unmap_t;

typedef struct {
    uint64_t len;
    int prot;
    int flags;
    uint64_t dsp_va;
} HAP_mem_reserve_t;

typedef struct {
    uint64_t dsp_va;
    uint64_t len;
} HAP_mem_unreserve_t;

typedef struct {
    int fd;
    uint64_t pa;
    uint64_t va;
    uint8_t sid;
    int flags;
    uint64_t len;
} HAP_get_fd_info_t;

struct HAP_mem_stats {
    uint64_t bytes_free;
    uint64_t bytes_used;
    uint64_t seg_free;
    uint64_t seg_used;
    uint64_t min_grow_bytes;
};

typedef struct {
    HAP_mem_req_t request_id;
    union {
        HAP_mem_marker_payload_t mem_marker_payload;
        HAP_mem_map_t mmap;
        HAP_mem_unmap_t munmap;
        HAP_mem_reserve_t reserve;
        HAP_mem_unreserve_t unreserve;
        HAP_get_fd_info_t getfd;
    };
} HAP_mem_req_payload_t;

int HAP_mem_request(HAP_mem_req_payload_t *mem_payload);
int HAP_mem_get_stats(struct HAP_mem_stats *stats);
void *HAP_mmap2(void *addr, size_t len, int prot, int flags, int fd, long offset);
int HAP_munmap2(void *addr, size_t len);
int HAP_mmap_get(int fd, void **vaddr, uint64_t *paddr);
int HAP_mmap_put(int fd);

#define HAP_DCVS_LPM_LEVEL1 1u

typedef enum {
    HAP_power_set_mips_bw = 1,
    HAP_power_set_HVX = 2,
    HAP_power_set_apptype = 3,
    HAP_power_set_linelock = 4,
    HAP_power_set_DCVS = 5,
    HAP_power_set_linelock_nothrottle = 6,
    HAP_power_set_DCVS_v2 = 7,
    HAP_power_set_vapss = 8,
    HAP_power_set_vapss_v2 = 9,
    HAP_power_set_dcvs_v2_update = 10,
    HAP_power_set_streamer = 11,
    HAP_power_set_DCVS_v3 = 12,
    HAP_power_set_HMX = 13,
    HAP_power_set_HMX_v2 = 14,
    HAP_power_set_CENG_bus = 15,
    HAP_power_set_dd_dcvs = 16
} HAP_Power_request_type;

typedef enum {
    HAP_power_get_max_mips = 1,
    HAP_power_get_max_bus_bw = 2,
    HAP_power_get_client_class = 3,
    HAP_power_get_clk_Freq = 4,
    HAP_power_get_aggregateAVSMpps = 5,
    HAP_power_get_dcvsEnabled = 6,
    HAP_power_get_vapss_core_clk_Freq = 7,
    HAP_power_get_dma_core_clk_Freq = 8,
    HAP_power_get_hcp_core_clk_Freq = 9,
    HAP_power_get_streamer0_core_clk_Freq = 10,
    HAP_power_get_streamer1_core_clk_Freq = 11,
    HAP_power_get_hmx_core_clk_Freq = 12
} HAP_Power_response_type;

typedef enum {
    HAP_DCVS_VCORNER_DISABLE = 0,
    HAP_DCVS_VCORNER_SVS2 = 1,
    HAP_DCVS_VCORNER_SVS = 2,
    HAP_DCVS_VCORNER_SVS_PLUS = 3,
    HAP_DCVS_VCORNER_NOM = 4,
    HAP_DCVS_VCORNER_NOM_PLUS = 5,
    HAP_DCVS_VCORNER_TURBO = 6,
    HAP_DCVS_VCORNER_TURBO_PLUS = 7,
    HAP_DCVS_VCORNER_MAX = 255
} HAP_dcvs_voltage_corner_t;

typedef enum {
    HAP_DCVS_V2_ADJUST_UP_DOWN = 0x1,
    HAP_DCVS_V2_ADJUST_ONLY_UP = 0x2,
    HAP_DCVS_V2_POWER_SAVER_MODE = 0x4,
    HAP_DCVS_V2_POWER_SAVER_AGGRESSIVE_MODE = 0x8,
    HAP_DCVS_V2_PERFORMANCE_MODE = 0x10,
    HAP_DCVS_V2_DUTY_CYCLE_MODE = 0x20
} HAP_power_dcvs_v2_payload_option;

typedef struct {
    HAP_dcvs_voltage_corner_t target_corner;
    HAP_dcvs_voltage_corner_t min_corner;
    HAP_dcvs_voltage_corner_t max_corner;
    uint32_t param1;
    uint32_t param2;
    uint32_t param3;
} HAP_core_params_t;

typedef HAP_core_params_t HAP_bus_params_t;

typedef struct {
    uint32_t param1;
    uint32_t param2;
    uint32_t param3;
    uint32_t param4;
    uint32_t param5;
    uint32_t param6;
} HAP_dcvs_v3_params_t;

typedef struct {
    unsigned char set_dcvs_enable;
    unsigned char dcvs_enable;
    HAP_power_dcvs_v2_payload_option dcvs_option;
    unsigned char set_latency;
    uint32_t latency;
    unsigned char set_core_params;
    HAP_core_params_t core_params;
    unsigned char set_bus_params;
    HAP_bus_params_t bus_params;
    unsigned char set_dcvs_v3_params;
    HAP_dcvs_v3_params_t dcvs_v3_params;
    unsigned char set_sleep_disable;
    unsigned char sleep_disable;
} HAP_power_dcvs_v3_payload;

typedef struct {
    unsigned char power_up;
} HAP_power_hvx_payload;

typedef enum {
    HAP_DCVS_EXP_VCORNER_DISABLE = 0,
    HAP_DCVS_EXP_VCORNER_MAX = 0xFFFF
} HAP_dcvs_exp_voltage_corner_t;

typedef enum {
    HAP_CLK_PERF_HIGH = 0,
    HAP_CLK_PERF_LOW = 1
} HAP_clk_perf_mode_t;

typedef struct {
    unsigned char set_power;
    unsigned char power_up;
    unsigned char set_clock;
    unsigned char pick_default;
    HAP_dcvs_exp_voltage_corner_t target_corner;
    HAP_dcvs_exp_voltage_corner_t min_corner;
    HAP_dcvs_exp_voltage_corner_t max_corner;
    HAP_clk_perf_mode_t perf_mode;
    uint32_t freq_mhz;
    uint32_t floor_freq_mhz;
    uint32_t param1;
    uint32_t param2;
    uint32_t param3;
} HAP_power_hmx_payload_v2;

typedef HAP_power_hvx_payload HAP_power_hmx_payload;

typedef struct {
    HAP_Power_request_type type;
    union {
        HAP_power_hvx_payload hvx;
        HAP_power_hmx_payload hmx;
        HAP_power_hmx_payload_v2 hmx_v2;
        HAP_power_dcvs_v3_payload dcvs_v3;
        uint64_t pad_union[14];
    };
} HAP_power_request_t;

typedef struct {
    HAP_Power_response_type type;
    union {
        unsigned int max_mips;
        uint64_t max_bus_bw;
        unsigned int client_class;
        unsigned int clkFreqHz;
        unsigned int aggregateAVSMpps;
        unsigned char dcvsEnabled;
    };
} HAP_power_response_t;

int HAP_power_set(void *context, HAP_power_request_t *request);
int HAP_power_get(void *context, HAP_power_response_t *response);
int __attribute__((weak)) HAP_power_destroy_client(void *context);
int __attribute__((weak)) sysmon_set_dcvs_v3_protected_bus_corners(
    HAP_power_request_t *request,
    unsigned char enable
);
int __attribute__((weak)) sysmon_set_ddr_perf_mode(
    HAP_power_request_t *request,
    unsigned int perf_mode
);
int __attribute__((weak)) HAP_query_avail_cachelock(void);
int __attribute__((weak)) HAP_query_total_cachelock(void);
int __attribute__((weak)) crm_query_l2tcm(unsigned int *total_block_size);
int __attribute__((weak)) crm_query_capability(unsigned int capability_id, void *data);
int __attribute__((weak)) qurt_system_config_get(int index, unsigned int *data);
int __attribute__((weak)) qurt_sysenv_get_hw_threads(unsigned int *mhwt);
int __attribute__((weak)) qurt_sysenv_get_arch_version(unsigned int *vers);
int __attribute__((weak)) qurt_hmx_try_lock(void);
int __attribute__((weak)) qurt_hmx_lock(void);
int __attribute__((weak)) qurt_hmx_unlock(void);
int __attribute__((weak)) qurt_hmx_lock2(unsigned int type);
int __attribute__((weak)) qurt_hmx_unlock2(unsigned int type);

typedef enum {
    HAP_COMPUTE_RES_HMX_NON_SHARED = 0,
    HAP_COMPUTE_RES_HMX_SHARED = 1
} compute_res_hmx_type_t;

typedef struct {
    void *mutex;
    void (*lock)(void *mutex);
    void (*unlock)(void *mutex);
} compute_res_hmx_mutex_t;

int __attribute__((weak)) compute_resource_attr_set_hmx_param(
    compute_res_attr_t *attr,
    unsigned char b_enable
);
int __attribute__((weak)) compute_resource_hmx_lock(unsigned int context_id);
int __attribute__((weak)) compute_resource_hmx_unlock(unsigned int context_id);
int __attribute__((weak)) compute_resource_hmx_lock2(
    unsigned int context_id,
    compute_res_hmx_type_t type
);
int __attribute__((weak)) compute_resource_hmx_unlock2(
    unsigned int context_id,
    compute_res_hmx_type_t type
);
int __attribute__((weak)) crm_hmx_lock4(
    unsigned int context_id,
    unsigned int **hmx_busy,
    unsigned int timeout_us
);
int __attribute__((weak)) crm_hmx_unlock4(
    unsigned int context_id,
    unsigned int *hmx_busy
);
int __attribute__((weak)) crm_hmx_lock3(
    unsigned int context_id,
    compute_res_hmx_type_t type,
    compute_res_hmx_mutex_t *mutex,
    unsigned int timeout_us
);
int __attribute__((weak)) crm_hmx_unlock3(
    unsigned int context_id,
    compute_res_hmx_type_t type,
    compute_res_hmx_mutex_t *mutex
);
uint64_t __attribute__((weak)) qurt_lookup_physaddr_64(uint32_t vaddr);
unsigned __attribute__((weak)) qurt_physmem_get_addr_width(
    unsigned is_hsv39,
    unsigned *addr_width,
    unsigned *sid_width
);

#define DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER 0x00000010u
#define DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT 0x00000080u

typedef void *dspqueue_t;

struct dspqueue_buffer {
    uint32_t fd;
    uint32_t size;
    uint32_t offset;
    uint32_t flags;
    union {
        void *ptr;
        uint64_t address;
    };
};

typedef void (*dspqueue_callback_t)(dspqueue_t queue, AEEResult error, void *context);

AEEResult dspqueue_import(
    uint64_t queue_id,
    dspqueue_callback_t packet_callback,
    dspqueue_callback_t error_callback,
    void *callback_context,
    dspqueue_t *queue
);
AEEResult dspqueue_close(dspqueue_t queue);
AEEResult dspqueue_read_noblock(
    dspqueue_t queue,
    uint32_t *flags,
    uint32_t max_buffers,
    uint32_t *num_buffers,
    struct dspqueue_buffer *buffers,
    uint32_t max_message_length,
    uint32_t *message_length,
    uint8_t *message
);
AEEResult dspqueue_write_noblock(
    dspqueue_t queue,
    uint32_t flags,
    uint32_t num_buffers,
    struct dspqueue_buffer *buffers,
    uint32_t message_length,
    const uint8_t *message
);

static inline uint64_t HAP_perf_get_pcycles(void) {
#ifdef __hexagon__
    uint64_t p = 0ULL;
    __asm__ volatile("%0 = C15:14" : "=r"(p));
    return p;
#else
    return 0ULL;
#endif
}

static inline uint64_t HAP_perf_get_qtimer_count(void) {
#ifdef __hexagon__
    uint64_t q = 0ULL;
    __asm__ volatile("%0 = c31:30" : "=r"(q));
    return q;
#else
    return 0ULL;
#endif
}

#ifdef __hexagon__
_Static_assert(sizeof(remote_arg) == 8u, "remote_arg must be 8 bytes on Hexagon");
_Static_assert(sizeof(qurt_thread_attr_t) == 36u, "qurt_thread_attr_t ABI mismatch");
_Static_assert(offsetof(qurt_thread_attr_t, stack_size) == 24u, "stack_size off mismatch");
_Static_assert(offsetof(qurt_thread_attr_t, stack_addr) == 28u, "stack_addr off mismatch");
_Static_assert(offsetof(qurt_thread_attr_t, detach_state) == 32u, "detach_state off mismatch");
_Static_assert(sizeof(qurt_signal_t) == 16u, "qurt_signal_t ABI mismatch");
_Static_assert(sizeof(compute_res_attr_t) == 160u, "compute_res_attr_t ABI mismatch");
_Static_assert(sizeof(compute_res_vtcm_page_t) == 72u, "compute_res_vtcm_page_t ABI mismatch");
_Static_assert(offsetof(compute_res_vtcm_page_t, page_list) == 8u, "vtcm page_list off");
_Static_assert(sizeof(HAP_mem_req_payload_t) == 56u, "HAP_mem_req_payload_t ABI mismatch");
_Static_assert(offsetof(HAP_mem_req_payload_t, mmap) == 8u, "HAP_mem_req mmap off mismatch");
_Static_assert(offsetof(HAP_mem_map_t, dsp_va) == 40u, "HAP_mem_map_t dsp_va mismatch");
_Static_assert(offsetof(HAP_mem_reserve_t, dsp_va) == 16u, "HAP_mem_reserve_t va mismatch");
_Static_assert(sizeof(struct HAP_mem_stats) == 40u, "HAP_mem_stats ABI mismatch");
_Static_assert(sizeof(HAP_power_request_t) == 120u, "HAP_power_request_t ABI mismatch");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3) == 8u, "HAP_power_request dcvs_v3");
_Static_assert(sizeof(HAP_power_response_t) == 16u, "HAP_power_response_t ABI mismatch");
_Static_assert(offsetof(HAP_power_response_t, max_bus_bw) == 8u, "HAP_power_response bw");
_Static_assert(sizeof(HAP_core_params_t) == 16u, "HAP_core_params_t ABI mismatch");
_Static_assert(sizeof(compute_res_hmx_type_t) == 1u, "hmx_type_t ABI mismatch");
_Static_assert(sizeof(compute_res_hmx_mutex_t) == 12u, "hmx_mutex_t ABI mismatch");
_Static_assert(sizeof(HAP_power_hmx_payload_v2) == 32u, "HAP_power_hmx_payload_v2 mismatch");
_Static_assert(sizeof(HAP_power_dcvs_v3_payload) == 80u, "HAP_power_dcvs_v3 ABI mismatch");
_Static_assert(offsetof(HAP_power_dcvs_v3_payload, bus_params) == 32u, "bus_params off");
_Static_assert(offsetof(HAP_power_dcvs_v3_payload, sleep_disable) == 77u, "sleep_disable off");
#endif
_Static_assert(sizeof(struct dspqueue_buffer) == 24u, "dspqueue_buffer ABI mismatch");

#ifdef __cplusplus
}
#endif

#endif /* HEXLIGHT_HTP_CDSP_ABI_H */
