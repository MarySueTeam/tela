// Heap on the card: random allocations are aligned and disjoint, a kernel-written pattern survives park + restore at the
// same pointers, and the card's free memory shows the pages released while parked and after reset.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/ring.h"

namespace {

using check::require;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t k_integrated_dirty_max_bytes = std::size_t(2) << 30;

std::size_t free_bytes() {
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return free;
}

bool is_integrated() {
  int device = 0, integrated = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device));
  return integrated != 0;
}

struct Buffer {
  std::uint32_t* pointer;
  std::size_t words;
  std::uint32_t seed;
};

__global__ void fill_kernel(std::uint32_t* out, std::size_t words, std::uint32_t seed) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < words) out[i] = std::uint32_t(i) * 2654435761u + seed;
}

void fill(cudaStream_t stream, const Buffer& buffer) {
  fill_kernel<<<unsigned((buffer.words + 255) / 256), 256, 0, stream>>>(buffer.pointer, buffer.words, buffer.seed);
  CUDA_CHECK(cudaGetLastError());
}

void require_pattern(const Buffer& buffer, const std::string& when) {
  std::vector<std::uint32_t> host(buffer.words);
  CUDA_CHECK(cudaMemcpy(host.data(), buffer.pointer, buffer.words * 4, cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < buffer.words; ++i)
    if (host[i] != std::uint32_t(i) * 2654435761u + buffer.seed) throw std::runtime_error("pattern changed " + when + " at word " + std::to_string(i));
}

// Dirties the pages a heap just gave back: take everything free, fill it with 0xFF, release it. If restore only
// looked right because the old pages were still holding the data, the next check fails.
void dirty_free_pages() {
  void* memory = nullptr;
  const std::size_t free = free_bytes();
  const std::size_t avail = free > 256 * MiB ? free - 256 * MiB : 0;
  const std::size_t bytes = is_integrated() ? std::min(avail, k_integrated_dirty_max_bytes) : avail;
  if (bytes == 0) return;
  CUDA_CHECK(cudaMalloc(&memory, bytes));
  CUDA_CHECK(cudaMemset(memory, 0xFF, bytes));
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(memory));
}

void test_random_allocations(std::mt19937& random) {
  h3::Heap heap;
  const std::size_t aligns[] = {1, 16, 256, 4096, 2 * MiB};
  std::vector<std::pair<std::uintptr_t, std::size_t>> ranges;
  for (int i = 0; i < 200; ++i) {
    const std::size_t bytes = std::uniform_int_distribution<std::size_t>(1, 5 * MiB)(random);
    const std::size_t align = aligns[std::uniform_int_distribution<int>(0, 4)(random)];
    const std::uintptr_t address = std::uintptr_t(heap.alloc(bytes, align));
    require(address % align == 0, "allocation " + std::to_string(i) + " not aligned");
    ranges.push_back({address, bytes});
    require(heap.mapped() >= heap.used() && heap.mapped() - heap.used() < 2 * MiB, "mapped - used is 2 MiB or more after allocation " + std::to_string(i));
  }
  std::sort(ranges.begin(), ranges.end());
  for (std::size_t i = 1; i < ranges.size(); ++i) require(ranges[i - 1].first + ranges[i - 1].second <= ranges[i].first, "two allocations overlap");
}

void test_park_restore_reset(std::mt19937& random) {
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  h3::Heap heap;
  std::vector<Buffer> buffers;
  auto add_buffers = [&](int count) {
    for (int i = 0; i < count; ++i) {
      const std::size_t words = std::uniform_int_distribution<std::size_t>(1, 40 * MiB / 4)(random);
      buffers.push_back({static_cast<std::uint32_t*>(heap.alloc(words * 4)), words, std::uint32_t(random())});
      fill(stream, buffers.back());
    }
  };
  const bool counts_pages = !is_integrated();
  const std::size_t free_before = free_bytes();
  add_buffers(40);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::size_t used = heap.used(), mapped = heap.mapped(), free_held = free_bytes();
  if (counts_pages) require(free_before - free_held >= mapped, "the heap's pages are not taken from the card");

  heap.park(stream);
  require(heap.is_parked() && heap.used() == used, "park changed used() or did not set is_parked()");
  const std::size_t free_parked = free_bytes();
  if (counts_pages)
    require(free_parked - free_held >= mapped - 64 * MiB, "park did not free the pages: only " + std::to_string((free_parked - free_held) / MiB) + " MiB came back of " + std::to_string(mapped / MiB));
  dirty_free_pages();
  heap.restore(stream);
  require(!heap.is_parked() && heap.used() == used, "restore changed used() or left is_parked()");
  if (counts_pages) require(free_held - free_bytes() <= 64 * MiB, "restore did not take the pages back");
  for (std::size_t i = 0; i < buffers.size(); ++i) require_pattern(buffers[i], "after restore, buffer " + std::to_string(i));

  // A heap that grew since its first park needs a bigger pinned buffer for the next one.
  add_buffers(10);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  heap.park(stream);
  dirty_free_pages();
  heap.restore(stream);
  for (std::size_t i = 0; i < buffers.size(); ++i) require_pattern(buffers[i], "after park, restore of the grown heap, buffer " + std::to_string(i));

  heap.reset();
  require(heap.used() == 0 && heap.mapped() == 0 && !heap.is_parked(), "reset left bytes behind");
  require(free_bytes() >= free_before - 64 * MiB, "reset did not free the pages");
  buffers.clear();
  add_buffers(5);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (const Buffer& buffer : buffers) require_pattern(buffer, "after reset and a new allocation");

  heap.park(stream);
  heap.reset();  // reset while parked drops the parked data and leaves an empty, usable heap
  require(heap.used() == 0 && !heap.is_parked(), "reset while parked left the heap parked");
  Buffer again{static_cast<std::uint32_t*>(heap.alloc(1 * MiB)), 1 * MiB / 4, 7};
  fill(stream, again);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require_pattern(again, "after reset while parked");
  CUDA_CHECK(cudaStreamDestroy(stream));
}

void test_partial_residency(std::mt19937& random) {
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  h3::Heap heap;
  // Allocate 6 blocks separated by align_granularity(), mimicking DiT block layout.
  constexpr int k_blocks = 6;
  std::vector<Buffer> blocks;
  std::vector<std::size_t> offsets(k_blocks), sizes(k_blocks);
  for (int i = 0; i < k_blocks; ++i) {
    heap.align_granularity();
    offsets[i] = heap.used();
    const std::size_t words = (3 * MiB + std::size_t(i) * 512 * 1024) / 4;
    blocks.push_back({static_cast<std::uint32_t*>(heap.alloc(words * 4)), words, std::uint32_t(random())});
    fill(stream, blocks.back());
    sizes[i] = heap.used() - offsets[i];
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::size_t full_mapped = heap.mapped();

  // Shrink to first 3 blocks: blocks 0..2 stay mapped & intact; blocks 3..5 are unmapped and readable via host_at().
  heap.set_resident(offsets[3], stream);
  require(!heap.is_parked() && heap.mapped() == offsets[3], "set_resident(offsets[3]) mapped wrong byte count");
  for (int i = 0; i < 3; ++i) require_pattern(blocks[i], "after shrink to 3 blocks, block " + std::to_string(i));
  for (int i = 3; i < k_blocks; ++i) {
    const auto* host_words = reinterpret_cast<const std::uint32_t*>(heap.host_at(offsets[i]));
    for (std::size_t w = 0; w < blocks[i].words; ++w)
      if (host_words[w] != std::uint32_t(w) * 2654435761u + blocks[i].seed)
        throw std::runtime_error("host_at mismatch for evicted block " + std::to_string(i) + " word " + std::to_string(w));
  }

  // Park from partial residency (must reuse host snapshot without error), dirty GPU pages, then grow to 5 blocks and full.
  heap.park(stream);
  require(heap.is_parked() && heap.mapped() == 0, "park from partial residency failed");
  dirty_free_pages();
  heap.set_resident(offsets[5], stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(!heap.is_parked() && heap.mapped() == offsets[5], "partial restore to 5 blocks mapped wrong byte count");
  for (int i = 0; i < 5; ++i) require_pattern(blocks[i], "after partial restore to 5 blocks, block " + std::to_string(i));

  heap.restore(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(!heap.is_parked() && heap.mapped() == full_mapped, "full restore from 5 blocks failed");
  for (int i = 0; i < k_blocks; ++i) require_pattern(blocks[i], "after full restore, block " + std::to_string(i));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

struct EnvGuard {
  const char* name;
  std::string prev;
  EnvGuard(const char* n, const char* value) : name(n), prev(h3::os::env_var(n)) {
    if (value) h3::os::set_env(name, value);
    else h3::os::unset_env(name);
  }
  ~EnvGuard() {
    if (prev.empty()) h3::os::unset_env(name);
    else h3::os::set_env(name, prev.c_str());
  }
};

void verify_pageable_heap_and_ring(std::mt19937& random) {
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  h3::Heap heap;
  constexpr std::size_t words = 2 * MiB / 4;
  constexpr std::size_t bytes = words * 4;
  Buffer resident{static_cast<std::uint32_t*>(heap.alloc(bytes)), words, std::uint32_t(random())};
  fill(stream, resident);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  heap.align_granularity();
  const std::size_t tail_off = heap.used();
  heap.reserve_host(tail_off + 3 * bytes);
  require(!heap.is_host_pinned(), "pageable fallback heap must report !is_host_pinned()");

  std::vector<std::size_t> piece_offs(3);
  std::vector<std::uint32_t> piece_seeds(3);
  for (int p = 0; p < 3; ++p) {
    heap.align_granularity();
    piece_offs[p] = heap.used();
    (void)heap.alloc_unmapped(bytes);
    auto* dst = reinterpret_cast<std::uint32_t*>(heap.host_mut_at(piece_offs[p]));
    piece_seeds[p] = std::uint32_t(random());
    for (std::size_t i = 0; i < words; ++i) dst[i] = std::uint32_t(i) * 2654435761u + piece_seeds[p];
  }

  h3::Pieces pieces;
  pieces.slot_bytes = bytes;
  for (int p = 0; p < 3; ++p) pieces.copies.push_back({h3::Copy{heap.host_at(piece_offs[p]), 0, bytes}});
  std::byte* dev_ring = nullptr;
  CUDA_CHECK(cudaMalloc(&dev_ring, 2 * bytes));
  {
    h3::Ring ring(pieces, 2, dev_ring, stream);
    ring.prefetch();
    for (int p = 0; p < 3; ++p) {
      const std::byte* slot = ring.acquire(p);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      require_pattern(Buffer{reinterpret_cast<std::uint32_t*>(const_cast<std::byte*>(slot)), words, piece_seeds[p]},
                      "pageable Ring piece " + std::to_string(p));
      ring.release(p);
    }
  }
  CUDA_CHECK(cudaFree(dev_ring));

  heap.park(stream);
  require(heap.is_parked(), "pageable heap park failed");
  dirty_free_pages();
  heap.restore(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(!heap.is_parked(), "pageable heap restore failed");
  require_pattern(resident, "after pageable park/restore resident");
  for (int p = 0; p < 3; ++p)
    require_pattern(Buffer{reinterpret_cast<std::uint32_t*>(heap.base_address() + piece_offs[p]), words, piece_seeds[p]},
                    "after pageable park/restore tail " + std::to_string(p));
  CUDA_CHECK(cudaStreamDestroy(stream));
  require(cudaGetLastError() == cudaSuccess, "pageable heap fallback left sticky CUDA error");
}

void test_pageable_host_fallback(std::mt19937& random) {
  if (h3::os::host_mem_available_bytes() >= std::size_t(1024) * MiB && h3::os::env_var("H3_HOST_PIN_LIMIT_MB").empty()) {
    h3::Heap pinned_heap;
    pinned_heap.reserve_host(4 * MiB);
    require(pinned_heap.is_host_pinned(), "normal Heap::reserve_host must stay pinned when RAM permits");
  }
  {
    EnvGuard ram("H3_HOST_RAM_MB", nullptr);
    EnvGuard limit("H3_HOST_PIN_LIMIT_MB", "0");
    h3::Pinned buf(4 * MiB, true);
    require(!buf.is_pinned(), "H3_HOST_PIN_LIMIT_MB=0 must fall back to pageable host memory");
    require(std::string_view(buf.fallback_reason()) == "host_pin_limit", "expected host_pin_limit fallback reason");
    verify_pageable_heap_and_ring(random);
  }
  {
    EnvGuard limit("H3_HOST_PIN_LIMIT_MB", nullptr);
    EnvGuard ram("H3_HOST_RAM_MB", "1");
    h3::Pinned buf(4 * MiB, true);
    require(!buf.is_pinned(), "low host RAM must fall back to pageable host memory without throwing");
    require(std::string_view(buf.fallback_reason()) == "low_host_ram", "expected low_host_ram fallback reason");
    verify_pageable_heap_and_ring(random);
  }
}

}  // namespace

int main() {
  return check::run("core_heap", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    std::mt19937 random(20261127);
    test_random_allocations(random);
    test_park_restore_reset(random);
    test_partial_residency(random);
    test_pageable_host_fallback(random);
  });
}
