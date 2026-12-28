#ifndef HEXLIGHT_HAL_FASTRPC_ABI_H
#define HEXLIGHT_HAL_FASTRPC_ABI_H

/* Clean-room host FastRPC, dspqueue, rpcmem, and mainline Linux UAPI ABI. */

#include <stddef.h>
#include <stdint.h>

#ifdef __linux__
#include <sys/ioctl.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef int AEEResult;

#define AEE_EOFFSET 0x00000000u
#define AEE_SUCCESS ((AEEResult) 0)
#define AEE_EFAILED ((AEEResult) 1)
#define AEE_ENOMEMORY ((AEEResult) 2)
#define AEE_EEXPIRED ((AEEResult) 0x0Cu)
#define AEE_EBADSTATE ((AEEResult) 0x0Du)
#define AEE_EBADPARM ((AEEResult) 0x0Eu)
#define AEE_EBADITEM ((AEEResult) 0x10u)
#define AEE_EUNSUPPORTED ((AEEResult) 0x14u)
#define AEE_EWOULDBLOCK ((AEEResult) 516)

#define CDSP_DOMAIN_ID 3
#define DSPRPC_GET_DSP_INFO 2u
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2u
#define FASTRPC_GET_EFFECTIVE_DOMAIN_ID 14u
#define FASTRPC_GET_URI 15u

#define FASTRPC_ATTR_IMPORT_BUFFER 256
#define FASTRPC_ATTR_READ_ONLY 512

#define FASTRPC_MAP_STATIC 0
#define FASTRPC_MAP_FD 2
#define FASTRPC_MAP_FD_DELAYED 3
#define FASTRPC_MAP_FD_NOMAP 16
#define FASTRPC_MAP_FD_EXTENDED 17
#define FASTRPC_MAP_FD_DELAYED_EXTENDED 18

#define RPCMEM_HEAP_ID_SECURE 9
#define RPCMEM_HEAP_ID_CONTIG 22
#define RPCMEM_HEAP_ID_SYSTEM 25
#define RPCMEM_HEAP_ID_TCM 26
#define RPCMEM_FLAG_UNCACHED 0u
#define RPCMEM_FLAG_CACHED 1u

struct remote_dsp_capability {
    uint32_t domain;
    uint32_t attribute_ID;
    uint32_t capability;
};

#define DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER 0x00000010u
#define DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT 0x00000080u

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef void *dspqueue_t;

typedef struct {
    void *pv;
    size_t nLen;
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

#define REMOTE_SCALARS_MAKEX(nAttr, nMethod, nIn, nOut, noIn, noOut) \
    ((((uint32_t) (nAttr) & 0x7u) << 29u) | \
     (((uint32_t) (nMethod) & 0x1Fu) << 24u) | \
     (((uint32_t) (nIn) & 0xFFu) << 16u) | \
     (((uint32_t) (nOut) & 0xFFu) << 8u) | \
     (((uint32_t) (noIn) & 0x0Fu) << 4u) | \
     ((uint32_t) (noOut) & 0x0Fu))

struct remote_rpc_control_unsigned_module {
    int domain;
    int enable;
};

struct remote_rpc_effective_domain_id {
    char *domain_name;
    uint32_t domain_name_len;
    uint32_t session_id;
    uint32_t effective_domain_id;
};

struct remote_rpc_get_uri {
    char *domain_name;
    uint32_t domain_name_len;
    uint32_t session_id;
    char *module_uri;
    uint32_t module_uri_len;
    char *uri;
    uint32_t uri_len;
};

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

int remote_handle64_open(const char *name, remote_handle64 *ph);
int remote_handle64_invoke(remote_handle64 h, uint32_t scalars, remote_arg *pra);
int remote_handle64_close(remote_handle64 h);
int remote_session_control(uint32_t req, void *data, uint32_t datalen);

#define HL_FASTRPC_MODE_UNSIGNED_MODULE 0x8u

struct hl_linux_fastrpc_invoke_args {
    uint64_t ptr;
    uint64_t length;
    int32_t fd;
    uint32_t attr;
};

struct hl_linux_fastrpc_invoke {
    uint32_t handle;
    uint32_t sc;
    uint64_t args;
};

struct hl_linux_fastrpc_init_create {
    uint32_t filelen;
    int32_t filefd;
    uint32_t attrs;
    uint32_t siglen;
    uint64_t file;
};

struct hl_linux_fastrpc_alloc_dma_buf {
    int32_t fd;
    uint32_t flags;
    uint64_t size;
};

struct hl_linux_fastrpc_mem_map {
    int32_t version;
    int32_t fd;
    int32_t offset;
    uint32_t flags;
    uint64_t vaddrin;
    uint64_t length;
    uint64_t vaddrout;
    int32_t attrs;
    int32_t reserved[4];
};

struct hl_linux_fastrpc_mem_unmap {
    int32_t version;
    int32_t fd;
    uint64_t vaddr;
    uint64_t length;
    int32_t reserved[5];
};

#ifdef __linux__
#define HL_FASTRPC_IOCTL_ALLOC_DMA_BUFF \
    _IOWR('R', 1, struct hl_linux_fastrpc_alloc_dma_buf)
#define HL_FASTRPC_IOCTL_INVOKE \
    _IOWR('R', 3, struct hl_linux_fastrpc_invoke)
#define HL_FASTRPC_IOCTL_INIT_CREATE \
    _IOWR('R', 5, struct hl_linux_fastrpc_init_create)
#define HL_FASTRPC_IOCTL_MEM_MAP \
    _IOWR('R', 10, struct hl_linux_fastrpc_mem_map)
#define HL_FASTRPC_IOCTL_MEM_UNMAP \
    _IOWR('R', 11, struct hl_linux_fastrpc_mem_unmap)
#endif

#ifdef __cplusplus
static_assert(sizeof(remote_arg) == 16u, "remote_arg must be 16 bytes on 64-bit host");
static_assert(sizeof(struct remote_dsp_capability) == 12u, "remote_dsp_capability ABI mismatch");
static_assert(sizeof(struct dspqueue_buffer) == 24u, "dspqueue_buffer ABI mismatch");
static_assert(sizeof(struct hl_linux_fastrpc_invoke_args) == 24u, "fastrpc args ABI");
static_assert(sizeof(struct hl_linux_fastrpc_invoke) == 16u, "fastrpc invoke ABI");
static_assert(sizeof(struct hl_linux_fastrpc_init_create) == 24u, "fastrpc init ABI");
static_assert(sizeof(struct hl_linux_fastrpc_alloc_dma_buf) == 16u, "fastrpc alloc ABI");
static_assert(sizeof(struct hl_linux_fastrpc_mem_map) == 64u, "fastrpc mem_map ABI");
static_assert(sizeof(struct hl_linux_fastrpc_mem_unmap) == 48u, "fastrpc mem_unmap ABI");
}
#endif

#endif /* HEXLIGHT_HAL_FASTRPC_ABI_H */
