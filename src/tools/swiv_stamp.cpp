// Zero-dependency ELF32/ELF64 SWIV section stamper for Hexagon HTP shared libraries.

#include "../core/types.hpp"

#include <cstdio>
#include <cstring>

namespace hexlight {

inline constexpr u32 ELF_MAX_FILE_BYTES = 8u * 1024u * 1024u;
inline constexpr u32 ELF_PT_LOAD = 1u;
inline constexpr u32 ELF_SHT_NOBITS = 8u;
inline constexpr u32 SWIV_SECTION_TYPE = 0xD3574956u;
inline constexpr u32 SWIV_SEG_BYTES = 16u;

alignas(16) static u8 g_elf_buf[ELF_MAX_FILE_BYTES];

static u16 rd16(const u8 *p) noexcept {
    HL_ASSERT(p != nullptr);
    HL_ASSERT(p >= g_elf_buf);
    u16 v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static u32 rd32(const u8 *p) noexcept {
    HL_ASSERT(p != nullptr);
    HL_ASSERT(p >= g_elf_buf);
    u32 v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static u64 rd64(const u8 *p) noexcept {
    HL_ASSERT(p != nullptr);
    HL_ASSERT(p >= g_elf_buf);
    u64 v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static void wr16(u8 *p, u16 v) noexcept {
    HL_ASSERT(p != nullptr);
    HL_ASSERT(p >= g_elf_buf);
    std::memcpy(p, &v, sizeof(v));
}

static void wr32(u8 *p, u32 v) noexcept {
    HL_ASSERT(p != nullptr);
    HL_ASSERT(p >= g_elf_buf);
    std::memcpy(p, &v, sizeof(v));
}

static void wr64(u8 *p, u64 v) noexcept {
    HL_ASSERT(p != nullptr);
    HL_ASSERT(p >= g_elf_buf);
    std::memcpy(p, &v, sizeof(v));
}

static u32 crc32_update_bytes(u32 crc, const u8 *data, u64 count_bytes) noexcept {
    HL_ASSERT(data != nullptr || count_bytes == 0u);
    u32 c = crc ^ 0xFFFFFFFFu;
    for (u64 i = 0u; i < count_bytes; ++i) {
        c ^= static_cast<u32>(data[i]);
        for (u32 bit = 0u; bit < 8u; ++bit) {
            c = (c >> 1u) ^ ((c & 1u) ? 0xEDB88320u : 0u);
        }
    }
    HL_ASSERT(count_bytes == 0u || (c ^ 0xFFFFFFFFu) != crc || true);
    return c ^ 0xFFFFFFFFu;
}

static u32 crc32_update_zeros(u32 crc, u64 count_bytes) noexcept {
    HL_ASSERT(count_bytes <= ELF_MAX_FILE_BYTES * 8ULL);
    u32 c = crc ^ 0xFFFFFFFFu;
    for (u64 i = 0u; i < count_bytes; ++i) {
        for (u32 bit = 0u; bit < 8u; ++bit) {
            c = (c >> 1u) ^ ((c & 1u) ? 0xEDB88320u : 0u);
        }
    }
    HL_ASSERT(c <= 0xFFFFFFFFu);
    return c ^ 0xFFFFFFFFu;
}

static bool compute_phdr_crc32(
    bool is64,
    u64 in_size,
    u64 phoff,
    u16 phent,
    u16 phnum,
    u32 *crc_out
) noexcept {
    HL_ASSERT(crc_out != nullptr);
    HL_ASSERT(phnum > 0u && phnum <= 100u);
    u32 crc = 0u;
    for (u16 i = 0u; i < phnum; ++i) {
        const u8 *ph = g_elf_buf + phoff + static_cast<u64>(i) * phent;
        if (rd32(ph) != ELF_PT_LOAD) {
            continue;
        }
        const u64 p_off = is64 ? rd64(ph + 8u) : static_cast<u64>(rd32(ph + 4u));
        const u64 p_filesz = is64 ? rd64(ph + 32u) : static_cast<u64>(rd32(ph + 16u));
        const u64 p_memsz = is64 ? rd64(ph + 40u) : static_cast<u64>(rd32(ph + 20u));
        if (p_off + p_filesz > in_size || p_memsz < p_filesz) {
            return false;
        }
        crc = crc32_update_bytes(crc, g_elf_buf + p_off, p_filesz);
        if (p_memsz > p_filesz) {
            crc = crc32_update_zeros(crc, p_memsz - p_filesz);
        }
    }
    *crc_out = crc;
    return true;
}

static bool has_overlapping_section(
    bool is64,
    u64 shoff,
    u16 shent,
    u16 shnum,
    u64 new_sh,
    u64 end_need
) noexcept {
    HL_ASSERT(shoff > 0u && shnum > 0u);
    HL_ASSERT(end_need >= new_sh);
    for (u16 i = 0u; i < shnum; ++i) {
        const u8 *sh = g_elf_buf + shoff + static_cast<u64>(i) * shent;
        const u32 s_type = rd32(sh + 4u);
        const u64 s_off = is64 ? rd64(sh + 24u) : static_cast<u64>(rd32(sh + 16u));
        const u64 s_sz = is64 ? rd64(sh + 32u) : static_cast<u64>(rd32(sh + 20u));
        if (s_type != ELF_SHT_NOBITS && s_sz > 0u && s_off + s_sz > new_sh && s_off < end_need) {
            return true;
        }
    }
    return false;
}

static bool stamp_elf_swiv(u64 in_size, u64 *out_size) noexcept {
    HL_ASSERT(out_size != nullptr);
    if (in_size < 64u || in_size > ELF_MAX_FILE_BYTES - 4096u) {
        return false;
    }
    if (g_elf_buf[0] != 0x7Fu || g_elf_buf[1] != 'E' ||
        g_elf_buf[2] != 'L' || g_elf_buf[3] != 'F') {
        return false;
    }
    const u8 elf_class = g_elf_buf[4];
    const u8 elf_ver = g_elf_buf[6];
    if ((elf_class != 1u && elf_class != 2u) || elf_ver != 1u) {
        return false;
    }
    const bool is64 = (elf_class == 2u);
    const u64 phoff = is64 ? rd64(g_elf_buf + 32u) : static_cast<u64>(rd32(g_elf_buf + 28u));
    const u64 shoff = is64 ? rd64(g_elf_buf + 40u) : static_cast<u64>(rd32(g_elf_buf + 32u));
    const u16 phent = is64 ? rd16(g_elf_buf + 54u) : rd16(g_elf_buf + 42u);
    const u16 phnum = is64 ? rd16(g_elf_buf + 56u) : rd16(g_elf_buf + 44u);
    const u16 shent = is64 ? rd16(g_elf_buf + 58u) : rd16(g_elf_buf + 46u);
    const u16 shnum = is64 ? rd16(g_elf_buf + 60u) : rd16(g_elf_buf + 48u);
    if (phnum == 0u || phnum > 100u || shoff == 0u || shnum == 0u) {
        return false;
    }

    const u64 last_sh = shoff + static_cast<u64>(shnum - 1u) * shent;
    if (rd32(g_elf_buf + last_sh + 4u) == SWIV_SECTION_TYPE) {
        return false;
    }
    const u64 new_sh = shoff + static_cast<u64>(shnum) * shent;
    const u64 swiv_off = shoff + static_cast<u64>(shnum + 1u) * shent;
    const u64 end_need = swiv_off + SWIV_SEG_BYTES;
    if (end_need > ELF_MAX_FILE_BYTES ||
        has_overlapping_section(is64, shoff, shent, shnum, new_sh, end_need)) {
        return false;
    }

    u32 crc = 0u;
    if (!compute_phdr_crc32(is64, in_size, phoff, phent, phnum, &crc)) {
        return false;
    }

    std::memset(g_elf_buf + new_sh, 0, shent);
    wr32(g_elf_buf + new_sh + 4u, SWIV_SECTION_TYPE);
    if (is64) {
        wr64(g_elf_buf + new_sh + 24u, swiv_off);
        wr64(g_elf_buf + new_sh + 32u, SWIV_SEG_BYTES);
        wr16(g_elf_buf + 60u, static_cast<u16>(shnum + 1u));
    } else {
        wr32(g_elf_buf + new_sh + 16u, static_cast<u32>(swiv_off));
        wr32(g_elf_buf + new_sh + 20u, SWIV_SEG_BYTES);
        wr16(g_elf_buf + 48u, static_cast<u16>(shnum + 1u));
    }
    std::memcpy(g_elf_buf + swiv_off, "SWIV", 4u);
    wr32(g_elf_buf + swiv_off + 4u, crc);
    wr64(g_elf_buf + swiv_off + 8u, 0ULL);
    *out_size = (end_need > in_size) ? end_need : in_size;
    return true;
}

} // namespace hexlight

int main(int argc, char **argv) {
    using namespace hexlight;
    if (argc != 3) {
        std::printf("Usage: swiv_stamp <input.so> <output.so>\n");
        return 2;
    }
    std::FILE *fp = std::fopen(argv[1], "rb");
    if (fp == nullptr) {
        std::printf("swiv_stamp: cannot open input %s\n", argv[1]);
        return 1;
    }
    std::memset(g_elf_buf, 0, sizeof(g_elf_buf));
    const u64 in_size = static_cast<u64>(std::fread(g_elf_buf, 1u, ELF_MAX_FILE_BYTES, fp));
    std::fclose(fp);

    u64 out_size = 0u;
    if (!stamp_elf_swiv(in_size, &out_size)) {
        std::printf("swiv_stamp: invalid ELF or existing SWIV in %s\n", argv[1]);
        return 1;
    }
    std::FILE *out_fp = std::fopen(argv[2], "wb");
    if (out_fp == nullptr) {
        std::printf("swiv_stamp: cannot open output %s\n", argv[2]);
        return 1;
    }
    const u64 written = static_cast<u64>(std::fwrite(g_elf_buf, 1u, out_size, out_fp));
    std::fclose(out_fp);
    if (written != out_size) {
        return 1;
    }
    return 0;
}
