#pragma once

// The stack frames of the kernels of this shared object, read from the cubins of its file without loading any code
// (kernel_code.h): a refusal of a first call whose code does not fit the device states the stack that its launches
// take, as the plans count it once the code is loaded (kernel_stack.h registered_frame_bytes).
//
// The frame of a function is its EIATTR_FRAME_SIZE in the .nv.info section of its cubin, the local memory of a thread
// that the driver gives as CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES (tests/test_kernel_code_preload.py compares the two for
// every function of every extension). The cubins of an architecture are those of the .nv_fatbin section of the file
// (kernel_code.h); a cubin compressed with zstd is read through the zstd library of the system (libzstd.so.1, the
// format of the fatbins of CUDA 12.8 on). The names of the kernels of a host stub are those of the symbol table of the
// file (.symtab, else .dynsym).
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "kernel_code.h"

namespace tenex_code {

struct ElfSection {
    std::string name;
    uint32_t type = 0;
    uint64_t offset = 0, size = 0;
    uint32_t link = 0;
};

// The sections of the ELF image `elf` (64 bits, little endian; empty for anything else).
inline std::vector<ElfSection> elf_sections(const std::string& elf) {
    std::vector<ElfSection> sections;
    if (elf.size() < 64 || elf.compare(0, 4, "\x7f" "ELF") != 0 || elf[4] != 2) return sections;
    const uint64_t shoff = read_at<uint64_t>(elf, 0x28);
    const uint16_t shentsize = read_at<uint16_t>(elf, 0x3A);
    const uint16_t shnum = read_at<uint16_t>(elf, 0x3C);
    const uint16_t shstrndx = read_at<uint16_t>(elf, 0x3E);
    if (shentsize < 64 || shnum == 0 || shstrndx >= shnum || shoff + uint64_t{shentsize} * shnum > elf.size())
        return sections;
    for (uint16_t index = 0; index < shnum; ++index) {
        const size_t at = shoff + size_t{index} * shentsize;
        ElfSection section;
        section.type = read_at<uint32_t>(elf, at + 4);
        section.offset = read_at<uint64_t>(elf, at + 0x18);
        section.size = read_at<uint64_t>(elf, at + 0x20);
        section.link = read_at<uint32_t>(elf, at + 0x28);
        section.name = std::to_string(read_at<uint32_t>(elf, at));      // (resolved below)
        sections.push_back(section);
    }
    const ElfSection names = sections[shstrndx];
    for (ElfSection& section : sections) {
        const uint64_t name = std::stoull(section.name);
        section.name.clear();
        if (names.offset + name < elf.size()) section.name = elf.c_str() + names.offset + name;
    }
    return sections;
}

inline std::string section_bytes(const std::string& elf, const ElfSection& section) {
    if (section.offset + section.size > elf.size()) return {};
    return elf.substr(section.offset, section.size);
}

// The symbols of the symbol table `table` (with its string table) of `elf`, by index: (name, value).
inline std::vector<std::pair<std::string, uint64_t>> elf_symbols(const std::string& elf,
                                                                 const std::vector<ElfSection>& sections,
                                                                 const ElfSection& table) {
    std::vector<std::pair<std::string, uint64_t>> symbols;
    if (table.link >= sections.size()) return symbols;
    const std::string strings = section_bytes(elf, sections[table.link]);
    const std::string entries = section_bytes(elf, table);
    for (size_t at = 0; at + 24 <= entries.size(); at += 24) {
        const uint32_t name = read_at<uint32_t>(entries, at);
        const uint64_t value = read_at<uint64_t>(entries, at + 8);
        symbols.emplace_back(name < strings.size() ? std::string(strings.c_str() + name) : std::string(), value);
    }
    return symbols;
}

// The frames of the functions of one cubin (EIATTR_FRAME_SIZE of its .nv.info section: a list of attributes, each a
// format byte and an attribute byte, then nothing (format 1), two bytes (formats 2 and 3) or a size of two bytes and
// that many bytes (format 4); EIATTR_FRAME_SIZE, 0x11, holds the index of the symbol of the function and its frame).
// Only the kernels count (the symbols marked STO_CUDA_ENTRY, 0x10 in st_other), as the driver enumerates the functions
// of a module: a device function that a kernel calls (a division or square root routine of the CUDA math library, or a
// function that the compiler did not inline) takes no stack reservation of its own, and its name, the same in the
// cubins of other translation units, would give its frame to every module.
inline std::map<std::string, uint32_t> cubin_frames(const std::string& cubin) {
    std::map<std::string, uint32_t> frames;
    const std::vector<ElfSection> sections = elf_sections(cubin);
    const ElfSection* info = nullptr;
    const ElfSection* symtab = nullptr;
    for (const ElfSection& section : sections) {
        if (section.name == ".nv.info") info = &section;
        if (section.type == 2) symtab = &section;       // (SHT_SYMTAB)
    }
    if (info == nullptr || symtab == nullptr) return frames;
    const auto symbols = elf_symbols(cubin, sections, *symtab);
    const std::string entries = section_bytes(cubin, *symtab);
    const auto kernel = [&](uint32_t symbol) {
        return symbol < symbols.size() && size_t(symbol) * 24 + 6 <= entries.size() &&
               (static_cast<uint8_t>(entries[size_t(symbol) * 24 + 5]) & 0x10) != 0;   // (st_other of Elf64_Sym)
    };
    const std::string attributes = section_bytes(cubin, *info);
    size_t at = 0;
    while (at + 2 <= attributes.size()) {
        const uint8_t format = static_cast<uint8_t>(attributes[at]);
        const uint8_t attribute = static_cast<uint8_t>(attributes[at + 1]);
        if (format == 1) {
            at += 2;
            continue;
        }
        if (format == 2 || format == 3) {
            at += 4;
            continue;
        }
        if (format != 4 || at + 4 > attributes.size()) break;
        const uint16_t size = read_at<uint16_t>(attributes, at + 2);
        if (attribute == 0x11 && size >= 8) {
            const uint32_t symbol = read_at<uint32_t>(attributes, at + 4);
            const uint32_t frame = read_at<uint32_t>(attributes, at + 8);
            if (kernel(symbol)) frames[symbols[symbol].first] = std::max(frames[symbols[symbol].first], frame);
        }
        at += 4 + size;
    }
    return frames;
}

// The ELF cubins of architecture `architecture` in a fatbin section (kernel_code.h cubin_bytes_by_architecture),
// decompressed; a compressed cubin is left out when the zstd library of the system is not there.
inline std::vector<std::string> fatbin_cubins(const std::string& fatbin, int architecture) {
    using Decompress = size_t (*)(void*, size_t, const void*, size_t);
    using IsError = unsigned (*)(size_t);
    using FrameSize = size_t (*)(const void*, size_t);
#if defined(_WIN32)
    // (Windows: the file of a module is a PE image, of which fatbin_section reads no cubin; no library is loaded)
    static const Decompress decompress = nullptr;
    static const IsError is_error = nullptr;
    static const FrameSize frame_size = nullptr;
#else
    static void* zstd = dlopen("libzstd.so.1", RTLD_NOW | RTLD_LOCAL);
    static const Decompress decompress =
        zstd != nullptr ? reinterpret_cast<Decompress>(dlsym(zstd, "ZSTD_decompress")) : nullptr;
    static const IsError is_error = zstd != nullptr ? reinterpret_cast<IsError>(dlsym(zstd, "ZSTD_isError")) : nullptr;
    // (the payload of a compressed entry is padded beyond its zstd frame, which ZSTD_decompress refuses: the frame
    // alone, ZSTD_findFrameCompressedSize)
    static const FrameSize frame_size =
        zstd != nullptr ? reinterpret_cast<FrameSize>(dlsym(zstd, "ZSTD_findFrameCompressedSize")) : nullptr;
#endif
    std::vector<std::string> cubins;
    size_t at = 0;
    while (at + 16 <= fatbin.size()) {
        if (read_at<uint32_t>(fatbin, at) != 0xBA55ED50u) {
            at += 8;
            continue;
        }
        const uint16_t header = read_at<uint16_t>(fatbin, at + 6);
        const uint64_t length = read_at<uint64_t>(fatbin, at + 8);
        size_t entry = at + header;
        const size_t end = std::min<size_t>(fatbin.size(), at + header + length);
        while (entry + 64 <= end) {
            const uint16_t kind = read_at<uint16_t>(fatbin, entry);
            const uint32_t entry_header = read_at<uint32_t>(fatbin, entry + 4);
            const uint64_t payload = read_at<uint64_t>(fatbin, entry + 8);
            if (entry_header == 0) break;
            if (kind == 2 && static_cast<int>(read_at<uint32_t>(fatbin, entry + 28)) == architecture &&
                entry + entry_header + payload <= fatbin.size()) {
                const char* data = fatbin.data() + entry + entry_header;
                if (payload >= 4 && std::memcmp(data, "\x7f" "ELF", 4) == 0) {
                    cubins.emplace_back(data, payload);
                } else if (payload >= 4 && std::memcmp(data, "\x28\xb5\x2f\xfd", 4) == 0 && decompress != nullptr &&
                           is_error != nullptr && frame_size != nullptr) {
                    const uint64_t size = entry_header >= 64 ? read_at<uint64_t>(fatbin, entry + 56) : 0;
                    const size_t frame = frame_size(data, payload);
                    std::string cubin(static_cast<size_t>(size), '\0');
                    const size_t made =
                        size > 0 && is_error(frame) == 0 ? decompress(&cubin[0], cubin.size(), data, frame) : 0;
                    if (size > 0 && is_error(made) == 0) {
                        cubin.resize(made);
                        cubins.push_back(std::move(cubin));
                    }
                }
            }
            entry += entry_header + payload;
        }
        at = (at + header + length + 7) / 8 * 8;
    }
    return cubins;
}

// The frames of the functions of this shared object for one architecture: one map for each cubin (CUDA module), and
// whether every cubin of the architecture was read (false: a compressed one without the zstd library).
struct ModuleFrames {
    std::vector<std::map<std::string, uint32_t>> modules;
    bool complete = true;
    uint32_t largest = 0;
};

TENEX_KERNEL_CODE_HIDDEN inline const ModuleFrames& architecture_frames(int architecture) {
    static std::mutex mutex;
    static std::map<int, ModuleFrames> known;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto found = known.find(architecture);
    if (found != known.end()) return found->second;
    const std::string fatbin = fatbin_section(own_file());
    ModuleFrames frames;
    const std::vector<std::string> cubins = fatbin_cubins(fatbin, architecture);
    for (const std::string& cubin : cubins) {
        frames.modules.push_back(cubin_frames(cubin));
        for (const auto& each : frames.modules.back()) frames.largest = std::max(frames.largest, each.second);
    }
    const auto sizes = cubin_bytes_by_architecture(fatbin);
    uint64_t read = 0;
    for (const std::string& cubin : cubins) read += cubin.size();
    const auto size = sizes.find(architecture);
    frames.complete = size != sizes.end() && read >= size->second;
    return known.emplace(architecture, std::move(frames)).first->second;
}

// The name of the kernel of the host stub `stub` of this shared object (its symbol in the symbol table of the file;
// empty when it has none).
TENEX_KERNEL_CODE_HIDDEN inline std::string host_kernel_name(const void* stub) {
    static std::mutex mutex;
    static bool read = false;
    static std::map<uint64_t, std::string> names;
    static uintptr_t base = 0;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!read) {
        read = true;
        // (Windows: the file of a module is a PE image without the ELF symbol table read here; no names)
#if !defined(_WIN32)
        Dl_info info{};
        if (dladdr(reinterpret_cast<const void*>(&code_kernels), &info) != 0 && info.dli_fname != nullptr) {
            base = reinterpret_cast<uintptr_t>(info.dli_fbase);
            std::ifstream file(info.dli_fname, std::ios::binary);
            const std::string elf((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            const std::vector<ElfSection> sections = elf_sections(elf);
            const ElfSection* table = nullptr;
            for (const ElfSection& section : sections)
                if (section.type == 2) table = &section;                 // (SHT_SYMTAB)
            if (table == nullptr)
                for (const ElfSection& section : sections)
                    if (section.type == 11) table = &section;            // (SHT_DYNSYM)
            if (table != nullptr)
                for (const auto& symbol : elf_symbols(elf, sections, *table))
                    if (symbol.second != 0 && !symbol.first.empty()) names.emplace(symbol.second, symbol.first);
        }
#endif
    }
    const auto found = names.find(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stub) - base));
    return found == names.end() ? std::string() : found->second;
}

}  // namespace tenex_code
