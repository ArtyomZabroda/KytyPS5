#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/drawPrepPool.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;
// GPU-modified ranges come as many small scattered islands, so a readback widens to a window.
constexpr uint64_t DownloadWindowSize = 512 * 1024;

// Diagnostics for Thread_Gpu sleeps; enabled with KYTY_GPU_WAIT_STATS=1.
const bool g_gpu_wait_stats_enabled = std::getenv("KYTY_GPU_WAIT_STATS") != nullptr;
const bool g_cache_stats_enabled    = [] {
	const char* v = std::getenv("KYTY_CACHE_STATS");
	return v != nullptr && v[0] != '\0' && v[0] != '0';
}();

struct BufferObtainStats {
	uint64_t total                 = 0;
	uint64_t stream_hit            = 0;
	uint64_t stream_new            = 0;
	uint64_t page_memo_hit         = 0;
	uint64_t obtain_memo_hit       = 0;
	uint64_t written_memo_hit      = 0;
	uint64_t synced_hit            = 0;
	uint64_t sync_call             = 0;
	uint64_t miss_cpu_epoch_zero   = 0;
	uint64_t miss_cpu_epoch_diff   = 0;
	uint64_t miss_buf_epoch_diff   = 0;
	uint64_t miss_tag_or_bits      = 0;
	uint64_t is_written_total      = 0;
	uint64_t is_texel_total        = 0;
	uint64_t first_buf_epoch       = 0;
	uint64_t first_sync_epoch      = 0;
	uint64_t first_gpu_clean_epoch = 0;
	bool     have_first_epochs     = false;
	std::chrono::steady_clock::time_point window_start = std::chrono::steady_clock::now();
};

BufferObtainStats g_obtain_stats;

void MaybeReportObtainStats(uint64_t buf_epoch, uint64_t sync_epoch, uint64_t gpu_clean_epoch) {
	auto& s = g_obtain_stats;
	if (!s.have_first_epochs) {
		s.first_buf_epoch       = buf_epoch;
		s.first_sync_epoch      = sync_epoch;
		s.first_gpu_clean_epoch = gpu_clean_epoch;
		s.have_first_epochs     = true;
	}
	if ((s.total & 4095u) != 0) {
		return;
	}
	const auto now = std::chrono::steady_clock::now();
	const auto elapsed_ms =
	    std::chrono::duration_cast<std::chrono::milliseconds>(now - s.window_start).count();
	if (elapsed_ms < 5000) {
		return;
	}
	const double pct = s.total > 0 ? 100.0 / static_cast<double>(s.total) : 0.0;
	std::printf(
	    "[CacheStats:BufferObtain] %.1fs total=%llu (w=%llu texel=%llu) "
	    "hits{page=%.1f%%(%llu) memo=%.1f%%(%llu) written=%.1f%%(%llu) stream=%.1f%%(%llu) "
	    "synced=%.1f%%(%llu)} stream_new=%llu sync_call=%.1f%%(%llu) "
	    "memo_miss{cpu0=%llu cpu_diff=%llu buf_diff=%llu tag=%llu} "
	    "epochs{buf=+%llu sync=+%llu gpu_clean=+%llu}\n",
	    static_cast<double>(elapsed_ms) / 1000.0, static_cast<unsigned long long>(s.total),
	    static_cast<unsigned long long>(s.is_written_total),
	    static_cast<unsigned long long>(s.is_texel_total),
	    static_cast<double>(s.page_memo_hit) * pct,
	    static_cast<unsigned long long>(s.page_memo_hit),
	    static_cast<double>(s.obtain_memo_hit) * pct,
	    static_cast<unsigned long long>(s.obtain_memo_hit),
	    static_cast<double>(s.written_memo_hit) * pct,
	    static_cast<unsigned long long>(s.written_memo_hit),
	    static_cast<double>(s.stream_hit) * pct,
	    static_cast<unsigned long long>(s.stream_hit),
	    static_cast<double>(s.synced_hit) * pct,
	    static_cast<unsigned long long>(s.synced_hit),
	    static_cast<unsigned long long>(s.stream_new),
	    static_cast<double>(s.sync_call) * pct,
	    static_cast<unsigned long long>(s.sync_call),
	    static_cast<unsigned long long>(s.miss_cpu_epoch_zero),
	    static_cast<unsigned long long>(s.miss_cpu_epoch_diff),
	    static_cast<unsigned long long>(s.miss_buf_epoch_diff),
	    static_cast<unsigned long long>(s.miss_tag_or_bits),
	    static_cast<unsigned long long>(buf_epoch - s.first_buf_epoch),
	    static_cast<unsigned long long>(sync_epoch - s.first_sync_epoch),
	    static_cast<unsigned long long>(gpu_clean_epoch - s.first_gpu_clean_epoch));
	std::fflush(stdout);
	s              = {};
	s.window_start = now;
}
// KYTY_ASYNC_READBACK=0 disables proactive downloads of buffers the guest reads back.
const bool g_async_readback_enabled = [] {
	const char* env = std::getenv("KYTY_ASYNC_READBACK");
	return env == nullptr || env[0] != '0';
}();
// KYTY_STICKY_CPU_DIRTY=0 disables keeping hot never-GPU-written pages CPU-dirty across uploads.
const bool g_sticky_cpu_dirty_enabled = [] {
	const char* env = std::getenv("KYTY_STICKY_CPU_DIRTY");
	return env == nullptr || env[0] != '0';
}();

struct ReadbackBufStat {
	uint64_t buffer_size = 0;
	uint64_t calls       = 0;
	uint64_t write_calls = 0;
	uint64_t read_calls  = 0;
	uint64_t wait_ns     = 0;
	uint64_t total_bytes = 0;
	uint64_t copy_ranges = 0;
};

struct ReadMemoryStats {
	std::chrono::steady_clock::time_point window_start = std::chrono::steady_clock::now();
	uint64_t                              calls_total = 0, calls_write = 0, calls_read = 0;
	uint64_t downloads_total = 0, downloads_write = 0, downloads_read = 0;
	uint64_t skipped_not_gpu_dirty = 0;
	uint64_t total_download_bytes = 0, total_copy_ranges = 0;
	uint64_t sched_wait_ns = 0, sched_wait_max_ns = 0, prio_wait_ns = 0, total_dl_ns = 0;
	uint64_t async_wait_cnt = 0, async_wait_ns = 0, async_wait_max_ns = 0;
	uint64_t pending_async_hits = 0, attempt0_started = 0, attempt1_retries = 0;
	uint64_t sync_fallbacks = 0, exact_byte_clean = 0;
	std::unordered_map<uint64_t, ReadbackBufStat> per_buffer;
};

struct DownloadTiming {
	uint64_t bytes = 0, copy_ranges = 0, sched_wait_ns = 0, prio_wait_ns = 0;
};

thread_local DownloadTiming g_last_dl_timing;
ReadMemoryStats             g_read_memory_stats;

void MaybeReportReadMemoryStats(ReadMemoryStats& s) {
	const auto now = std::chrono::steady_clock::now();
	if (now - s.window_start < std::chrono::seconds(5)) {
		return;
	}
	const double secs = std::chrono::duration<double>(now - s.window_start).count();
	std::fprintf(stderr,
	             "[GpuWaitStats:ReadMemory] window=%.1fs calls=%" PRIu64 " (write=%" PRIu64
	             " read=%" PRIu64 ") downloads=%" PRIu64 " (write=%" PRIu64 " read=%" PRIu64
	             ") skipped_not_gpu_dirty=%" PRIu64 " bytes=%.1fMiB ranges=%" PRIu64
	             " total_dl=%.2fms sched_wait=%.2fms (max %.2fms) prio_wait=%.2fms"
	             " async_wait=%.2fms (n=%" PRIu64 " max=%.2fms)"
	             " diag{pending=%" PRIu64 " a0_new=%" PRIu64 " a1_retry=%" PRIu64
	             " sync_fb=%" PRIu64 " exact_clean=%" PRIu64 "}\n",
	             secs, s.calls_total, s.calls_write, s.calls_read, s.downloads_total,
	             s.downloads_write, s.downloads_read, s.skipped_not_gpu_dirty,
	             static_cast<double>(s.total_download_bytes) / (1024.0 * 1024.0),
	             s.total_copy_ranges, static_cast<double>(s.total_dl_ns) / 1e6,
	             static_cast<double>(s.sched_wait_ns) / 1e6,
	             static_cast<double>(s.sched_wait_max_ns) / 1e6,
	             static_cast<double>(s.prio_wait_ns) / 1e6,
	             static_cast<double>(s.async_wait_ns) / 1e6, s.async_wait_cnt,
	             static_cast<double>(s.async_wait_max_ns) / 1e6, s.pending_async_hits,
	             s.attempt0_started, s.attempt1_retries, s.sync_fallbacks, s.exact_byte_clean);
	std::vector<std::pair<uint64_t, ReadbackBufStat>> sorted(s.per_buffer.begin(),
	                                                         s.per_buffer.end());
	std::sort(sorted.begin(), sorted.end(),
	          [](const auto& a, const auto& b) { return a.second.wait_ns > b.second.wait_ns; });
	for (size_t i = 0; i < sorted.size() && i < 8; ++i) {
		const auto& [addr, b] = sorted[i];
		std::fprintf(stderr,
		             "  buf=0x%" PRIx64 " size=%" PRIu64 "KiB calls=%" PRIu64 " (w=%" PRIu64
		             " r=%" PRIu64 ") wait=%.2fms bytes=%.1fKiB ranges=%" PRIu64 "\n",
		             addr, b.buffer_size / 1024, b.calls, b.write_calls, b.read_calls,
		             static_cast<double>(b.wait_ns) / 1e6, static_cast<double>(b.total_bytes) / 1024.0,
		             b.copy_ranges);
	}
	std::fflush(stderr);
	s = ReadMemoryStats {};
}

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write) {
	const auto [mapped, offset] = staging.Map(size, alignment);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	// Large transfers use the same one-time host allocation as ordinary buffer uploads.
	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

} // namespace

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	InvalidateReadOnlySyncCache();
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		// Copy waits for ring reuse and flushes the fresh host data before submission.
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		auto& command = m_scheduler.Current();
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer        = buffer.Handle();
		before.offset        = destination_offset;
		before.size          = chunk;
		command.PipelineBarrier2(vk::DependencyFlagBits::eByRegion, {}, std::span {&before, 1}, {});
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.CopyBuffer(m_staging_buffer.Handle(), buffer.Handle(), std::span {&copy, 1});
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		command.PipelineBarrier2(vk::DependencyFlagBits::eByRegion, {}, std::span {&after, 1}, {});
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	auto& buffer = m_slot_buffers[id];
	if constexpr (!insert) {
		// Only removing/merging an existing buffer invalidates cached BufferIds; inserting a
		// non-overlapping buffer cannot alias any previously cached BufferId.
		m_buffer_set_epoch++;
	}
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			m_page_table[page] = id;
		} else {
			m_page_table[page] = {};
		}
	}
	const auto size_pages = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		m_buffers.emplace(buffer.CpuAddress(), id);
		m_total_used_memory += buffer.Size();
		buffer.lru_id        = m_lru_cache.Insert(id, m_gc_tick);
		buffer.lru_tick      = m_gc_tick;
		buffer.last_gpu_tick = m_scheduler.CurrentTick();
		std::vector<vk::DeviceAddress> addresses;
		addresses.reserve(size_pages);
		for (uint64_t i = 0; i < size_pages; ++i) {
			addresses.push_back(buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS));
		}
		WriteDataBuffer(m_bda_pagetable_buffer, table_offset,
		                addresses.data(), addresses.size() * sizeof(vk::DeviceAddress));
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		m_total_used_memory -= buffer.Size();
		m_lru_cache.Free(buffer.lru_id);
		m_bda_pagetable_buffer.Fill(table_offset,
		                            size_pages * sizeof(vk::DeviceAddress), 0);
		buffer.is_deleted = true;
	}
}

void BufferCache::TouchBuffer(Buffer& buffer) {
	if (buffer.lru_tick < m_gc_tick) {
		buffer.lru_tick = m_gc_tick;
		m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
	}
	buffer.last_gpu_tick = m_scheduler.CurrentTick();
}

void BufferCache::DeleteBuffer(BufferId id) {
	InvalidateReadOnlySyncCache();
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] { m_slot_buffers.erase(id); });
	} else {
		m_slot_buffers.erase(id);
	}
}

template <bool async>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
                                       uint64_t completion_id) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	const auto                  buffer_address = buffer.CpuAddress();
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    // Pages an earlier asynchronous download carries have no unqueued dirty bytes.
		    if (m_gpu_modified_ranges.Intersects(address, bytes) ||
		        !HasPendingAsyncRange(address, bytes)) {
			    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
			                                           "buffer download");
		    }
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    // Start each packed range on its own 64-byte cache line.
			    total_size += Common::AlignUp(end - start, 64);
		    });
		    {
			    std::unique_lock lock(m_gpu_modified_mutex);
			    m_gpu_modified_ranges.Subtract(address, bytes);
		    }
		    ForgetColorMetadataChecks(address, bytes);
	    });
	if (copies.empty()) {
		return false;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);

	auto download = m_download_buffer.MapDownload(total_size, 64);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	auto& command = m_scheduler.Current();
	command.EndRendering();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	command.PipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eTransfer, {}, {},
	                        std::span {&before, 1}, {});
	command.CopyBuffer(buffer.Handle(), download.buffer->Handle(), copies);

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = total_size;
	command.PipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eAllCommands |
	                            vk::PipelineStageFlagBits::eHost,
	                        {}, {}, std::span {&after, 1}, {});
	// Copies are ordered by guest address and may have gaps between them.
	const auto first_offset = copies.front().srcOffset;
	const auto end_offset   = copies.back().srcOffset + copies.back().size;
	if (g_gpu_wait_stats_enabled) {
		g_last_dl_timing.bytes       = total_size;
		g_last_dl_timing.copy_ranges = copies.size();
	}
	auto publish = [this, completion_id, total_size, buffer_address, copies = std::move(copies),
	                download = std::move(download)] {
		download.buffer->Invalidate(download.offset, total_size);
		for (const auto& copy: copies) {
			Libs::LibKernel::Memory::WriteBacking(
			    buffer_address + copy.srcOffset,
			    download.mapped + (copy.dstOffset - download.offset), copy.size);
		}
		if (completion_id != 0) {
			std::lock_guard lock(m_completed_async_mutex);
			m_completed_async_ids.push_back(completion_id);
		}
	};
	if constexpr (async) {
		m_scheduler.DeferPriorityOperation(
		    std::move(publish),
		    GuestRange {.address = buffer_address + first_offset, .size = end_offset - first_offset});
	} else {
		const auto tick = m_scheduler.CurrentTick();
		if (g_gpu_wait_stats_enabled) {
			const auto t0 = std::chrono::steady_clock::now();
			m_scheduler.Wait(tick);
			const auto t1 = std::chrono::steady_clock::now();
			m_scheduler.WaitPriorityOperations(tick);
			const auto t2 = std::chrono::steady_clock::now();
			g_last_dl_timing.sched_wait_ns =
			    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
			g_last_dl_timing.prio_wait_ns =
			    std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
		} else {
			m_scheduler.Wait(tick);
			m_scheduler.WaitPriorityOperations(tick);
		}
		publish();
	}
	return true;
}

void BufferCache::TrackReadbackWrite(const Buffer& buffer, BufferId id, uint64_t vaddr,
                                     uint64_t size) {
	if (!g_async_readback_enabled || buffer.readback_hits < READBACK_PROMOTE_HITS) {
		return;
	}
	if (!m_pending_readback_flushes.empty()) {
		auto& last = m_pending_readback_flushes.back();
		if (last.id == id && vaddr <= last.vaddr + last.size && last.vaddr <= vaddr + size) {
			const auto end = std::max(last.vaddr + last.size, vaddr + size);
			last.vaddr     = std::min(last.vaddr, vaddr);
			last.size      = end - last.vaddr;
			return;
		}
	}
	m_pending_readback_flushes.push_back({id, vaddr, size});
}

bool BufferCache::HasPendingAsyncRange(uint64_t vaddr, uint64_t size) const noexcept {
	return PendingAsyncTickForRange(vaddr, size) != 0;
}

bool BufferCache::HasPendingAsyncExactRange(uint64_t vaddr, uint64_t size) const noexcept {
	for (const auto& download: m_pending_async_downloads) {
		for (const auto& range: download.exact_ranges) {
			if (range.address < vaddr + size && vaddr < range.End()) {
				return true;
			}
		}
	}
	return false;
}

uint64_t BufferCache::PendingAsyncTickForRange(uint64_t vaddr, uint64_t size) const noexcept {
	uint64_t tick = 0;
	for (const auto& download: m_pending_async_downloads) {
		for (const auto& range: download.ranges) {
			if (range.address < vaddr + size && vaddr < range.End()) {
				tick = std::max(tick, download.tick);
				break;
			}
		}
	}
	return tick;
}

void BufferCache::WaitPendingAsyncRange(uint64_t vaddr, uint64_t size) {
	const auto tick = PendingAsyncTickForRange(vaddr, size);
	if (tick == 0) {
		return;
	}
	if (tick == m_scheduler.CurrentTick()) {
		m_scheduler.Flush();
	}
	// Queued downloads belong to command buffers already submitted by BufferFlush.
	m_scheduler.WaitPriorityOperations(tick);
	DrainCompletedAsyncDownloads();
}

void BufferCache::UnmarkCleanGpuPages(uint64_t begin, uint64_t end) {
	const auto aligned_begin = Common::AlignDown(begin, TRACKER_PAGE_SIZE);
	const auto aligned_end   = Common::AlignUp(end, TRACKER_PAGE_SIZE);
	uint64_t   run_begin     = 0;
	uint64_t   run_end       = 0;
	const auto flush_run     = [&] {
		if (run_end > run_begin) {
			m_memory_tracker.UnmarkRegionAsGpuModified(run_begin, run_end - run_begin);
		}
		run_begin = run_end = 0;
	};
	for (auto page = aligned_begin; page < aligned_end; page += TRACKER_PAGE_SIZE) {
		if (m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) ||
		    HasPendingAsyncRange(page, TRACKER_PAGE_SIZE)) {
			flush_run();
			continue;
		}
		if (run_end == page && run_end > run_begin) {
			run_end += TRACKER_PAGE_SIZE;
		} else {
			flush_run();
			run_begin = page;
			run_end   = page + TRACKER_PAGE_SIZE;
		}
	}
	flush_run();
}

void BufferCache::DrainCompletedAsyncDownloads() {
	if (m_pending_async_downloads.empty()) {
		return;
	}
	std::vector<uint64_t> done;
	{
		std::lock_guard lock(m_completed_async_mutex);
		if (m_completed_async_ids.empty()) {
			return;
		}
		done.swap(m_completed_async_ids);
	}
	std::vector<GuestRange> released;
	{
		std::unique_lock lock(m_gpu_modified_mutex);
		for (const auto id: done) {
			const auto it = std::ranges::find(m_pending_async_downloads, id,
			                                  &PendingAsyncDownload::id);
			if (it == m_pending_async_downloads.end()) {
				continue;
			}
			released.insert(released.end(), it->ranges.begin(), it->ranges.end());
			m_pending_async_downloads.erase(it);
		}
	}
	// A page stays guarded while newer GPU bytes or another download still depend on it.
	for (const auto& range: released) {
		UnmarkCleanGpuPages(range.address, range.End());
	}
}

void BufferCache::FlushAsyncDownloads() {
	DrainCompletedAsyncDownloads();
	if (m_pending_readback_flushes.empty()) {
		return;
	}
	auto flushes = std::move(m_pending_readback_flushes);
	m_pending_readback_flushes.clear();
	if (!m_scheduler.Active()) {
		return;
	}
	for (const auto& flush: flushes) {
		if (IsBufferInvalid(flush.id)) {
			continue;
		}
		auto&      buffer = m_slot_buffers[flush.id];
		const auto start  = std::max(flush.vaddr, buffer.CpuAddress());
		const auto end    = std::min(flush.vaddr + flush.size, buffer.CpuAddress() + buffer.Size());
		if (start >= end || !m_gpu_modified_ranges.Intersects(start, end - start)) {
			continue;
		}
		std::vector<GuestRange> ranges;
		std::vector<GuestRange> exact_ranges;
		m_gpu_modified_ranges.ForEachInRange(start, end - start, [&](uint64_t first, uint64_t last) {
			exact_ranges.push_back({first, last - first});
			const auto begin = Common::AlignDown(first, TRACKER_PAGE_SIZE);
			const auto limit = Common::AlignUp(last, TRACKER_PAGE_SIZE);
			if (!ranges.empty() && begin <= ranges.back().End()) {
				ranges.back().size = std::max(ranges.back().End(), limit) - ranges.back().address;
			} else {
				ranges.push_back({begin, limit - begin});
			}
		});
		const auto span_begin = std::max(ranges.front().address, buffer.CpuAddress());
		const auto span_end   = std::min(ranges.back().End(), buffer.CpuAddress() + buffer.Size());
		const auto id         = m_next_async_download_id++;
		{
			std::unique_lock lock(m_gpu_modified_mutex);
			m_pending_async_downloads.push_back(
			    {id, 0, std::move(ranges), std::move(exact_ranges)});
		}
		if (DownloadBufferMemory<true>(buffer, span_begin, span_end - span_begin, id)) {
			m_pending_async_downloads.back().tick = m_scheduler.CurrentTick();
		} else {
			std::unique_lock lock(m_gpu_modified_mutex);
			m_pending_async_downloads.pop_back();
		}
	}
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_bda_pagetable_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                             BDA_PAGETABLE_SIZE),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 512 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache) {
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	m_scheduler.BeginCommand();
	for (auto* buffer: {&m_bda_pagetable_buffer, m_fault_manager.GetFaultBuffer()}) {
		buffer->Fill(0, buffer->Size(), 0);
	}
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr int64_t GiB              = 1024ll * 1024 * 1024;
	constexpr int64_t target_threshold = 8 * GiB;
	const auto        budget =
	    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
	const auto threshold = std::min(budget, target_threshold);
	const auto expected  = std::min(budget - 6 * threshold / 10, budget - GiB);
	const auto critical  = std::min(budget - 2 * threshold / 10, budget - GiB / 2);
	m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
	m_critical_gc_memory = static_cast<uint64_t>(std::max<int64_t>(critical, 2 * GiB));
}

BufferCache::~BufferCache() {
	if (!m_pending_async_downloads.empty() && m_scheduler.Active()) {
		m_scheduler.Wait(m_scheduler.CurrentTick());
		m_scheduler.DrainPriorityOperations();
		DrainCompletedAsyncDownloads();
	}
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size, bool is_guest_fault) {
	const uint32_t fault_tick =
	    (is_guest_fault && g_sticky_cpu_dirty_enabled)
	        ? static_cast<uint32_t>(std::max<uint64_t>(1, m_scheduler.CurrentTick()))
	        : 0;
	m_memory_tracker.InvalidateRegion(
	    vaddr, size, [this, vaddr, size] { ReadMemory(vaddr, size, true); }, fault_tick);
	QueueBdaSync(vaddr, size);
}

void BufferCache::ResetStickyRange(uint64_t vaddr, uint64_t size) {
	m_memory_tracker.ResetStickyState(vaddr, size);
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write) {
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	if (g_async_readback_enabled && !GuestGpu::IsGpuThread() &&
	    !DrawPrepWorkerPool::IsWorkerThread()) {
		uint64_t prev_guest_wait_ns = 0;
		for (int attempt = 0;; ++attempt) {
			uint64_t wait_tick = 0;
			m_scheduler.Context().GetGpu().SendCommandSync([&] {
				auto& stats = g_read_memory_stats;
				if (g_gpu_wait_stats_enabled && prev_guest_wait_ns != 0) {
					++stats.async_wait_cnt;
					stats.async_wait_ns += prev_guest_wait_ns;
					stats.async_wait_max_ns = std::max(stats.async_wait_max_ns, prev_guest_wait_ns);
					prev_guest_wait_ns      = 0;
				}
				if (is_write && !IsRegionRegistered(vaddr, size)) {
					wait_tick = 0;
					return;
				}
				auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
				if (g_gpu_wait_stats_enabled && attempt == 0) {
					++stats.calls_total;
					++(is_write ? stats.calls_write : stats.calls_read);
				}
				DrainCompletedAsyncDownloads();
				if (const uint64_t pending_tick = PendingAsyncTickForRange(vaddr, size);
				    pending_tick != 0) {
					if (attempt < 2) {
						if (g_gpu_wait_stats_enabled) {
							if (attempt == 0) {
								++stats.pending_async_hits;
							} else {
								++stats.attempt1_retries;
							}
						}
						if (pending_tick == m_scheduler.CurrentTick()) {
							m_scheduler.Flush();
						}
						wait_tick = pending_tick;
						return;
					}
					WaitPendingAsyncRange(vaddr, size);
				}
				if (IsRegionGpuModified(vaddr, size)) {
					if (g_gpu_wait_stats_enabled && attempt == 0 &&
					    !m_gpu_modified_ranges.Intersects(vaddr, size)) {
						++stats.exact_byte_clean;
					}
					const auto start =
					    std::max(Common::AlignDown(vaddr, DownloadWindowSize), buffer.CpuAddress());
					const auto end = std::min(std::max(start + DownloadWindowSize, vaddr + size),
					                          buffer.CpuAddress() + buffer.Size());
					if (attempt < 2 && m_scheduler.Active()) {
						std::vector<GuestRange> ranges;
						std::vector<GuestRange> exact_ranges;
						m_gpu_modified_ranges.ForEachInRange(
						    start, end - start, [&](uint64_t first, uint64_t last) {
							    exact_ranges.push_back({first, last - first});
							    const auto begin = Common::AlignDown(first, TRACKER_PAGE_SIZE);
							    const auto limit = Common::AlignUp(last, TRACKER_PAGE_SIZE);
							    if (!ranges.empty() && begin <= ranges.back().End()) {
								    ranges.back().size =
								        std::max(ranges.back().End(), limit) - ranges.back().address;
							    } else {
								    ranges.push_back({begin, limit - begin});
							    }
						    });
						if (!ranges.empty()) {
							const auto id = m_next_async_download_id++;
							if (g_gpu_wait_stats_enabled) {
								g_last_dl_timing = {};
							}
							{
								std::unique_lock lock(m_gpu_modified_mutex);
								m_pending_async_downloads.push_back(
								    {id, 0, std::move(ranges), std::move(exact_ranges)});
							}
							if (DownloadBufferMemory<true>(buffer, start, end - start, id)) {
								const auto tick = m_scheduler.CurrentTick();
								m_pending_async_downloads.back().tick = tick;
								if (buffer.readback_hits < UINT32_MAX) ++buffer.readback_hits;
								m_scheduler.Flush();
								if (g_gpu_wait_stats_enabled) {
									if (attempt == 0) {
										++stats.attempt0_started;
									} else {
										++stats.attempt1_retries;
									}
									const auto& t = g_last_dl_timing;
									++stats.downloads_total;
									++(is_write ? stats.downloads_write : stats.downloads_read);
									stats.total_download_bytes += t.bytes;
									stats.total_copy_ranges += t.copy_ranges;
									auto& b       = stats.per_buffer[buffer.CpuAddress()];
									b.buffer_size = buffer.Size();
									++b.calls;
									++(is_write ? b.write_calls : b.read_calls);
									b.total_bytes += t.bytes;
									b.copy_ranges += t.copy_ranges;
								}
								wait_tick = tick;
								return;
							} else {
								std::unique_lock lock(m_gpu_modified_mutex);
								m_pending_async_downloads.pop_back();
							}
						}
					}
					if (g_gpu_wait_stats_enabled) {
						++stats.sync_fallbacks;
						g_last_dl_timing = {};
						const auto t0    = std::chrono::steady_clock::now();
						const bool done  = DownloadBufferMemory<false>(buffer, start, end - start);
						const auto dl_ns = static_cast<uint64_t>(
						    std::chrono::duration_cast<std::chrono::nanoseconds>(
						        std::chrono::steady_clock::now() - t0)
						        .count());
						if (done) {
							if (buffer.readback_hits < UINT32_MAX) ++buffer.readback_hits;
							const auto& t = g_last_dl_timing;
							++stats.downloads_total;
							++(is_write ? stats.downloads_write : stats.downloads_read);
							stats.total_download_bytes += t.bytes;
							stats.total_copy_ranges += t.copy_ranges;
							stats.sched_wait_ns += t.sched_wait_ns;
							stats.sched_wait_max_ns =
							    std::max(stats.sched_wait_max_ns, t.sched_wait_ns);
							stats.prio_wait_ns += t.prio_wait_ns;
							stats.total_dl_ns += dl_ns;
							auto& b       = stats.per_buffer[buffer.CpuAddress()];
							b.buffer_size = buffer.Size();
							++b.calls;
							++(is_write ? b.write_calls : b.read_calls);
							b.wait_ns += t.sched_wait_ns + t.prio_wait_ns;
							b.total_bytes += t.bytes;
							b.copy_ranges += t.copy_ranges;
							UnmarkCleanGpuPages(start, end);
						}
					} else if (DownloadBufferMemory<false>(buffer, start, end - start)) {
						if (buffer.readback_hits < UINT32_MAX) ++buffer.readback_hits;
						UnmarkCleanGpuPages(start, end);
					}
				} else if (g_gpu_wait_stats_enabled && attempt == 0) {
					++stats.skipped_not_gpu_dirty;
				}
				if (g_gpu_wait_stats_enabled) {
					MaybeReportReadMemoryStats(stats);
				}
				if (is_write) {
					m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
					QueueBdaSync(vaddr, size);
				}
				wait_tick = 0;
			});
			if (wait_tick == 0) {
				return;
			}
			if (g_gpu_wait_stats_enabled) {
				const auto t0 = std::chrono::steady_clock::now();
				m_scheduler.WaitPriorityOperations(wait_tick);
				prev_guest_wait_ns = static_cast<uint64_t>(
				    std::chrono::duration_cast<std::chrono::nanoseconds>(
				        std::chrono::steady_clock::now() - t0)
				        .count());
			} else {
				m_scheduler.WaitPriorityOperations(wait_tick);
			}
		}
	}
	auto read_fn = [this, vaddr, size, is_write] {
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			return;
		}
		auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
		auto& stats  = g_read_memory_stats;
		if (g_gpu_wait_stats_enabled) {
			++stats.calls_total;
			++(is_write ? stats.calls_write : stats.calls_read);
		}
		DrainCompletedAsyncDownloads();
		if (!m_pending_async_downloads.empty()) {
			if (g_gpu_wait_stats_enabled) {
				const bool had_pending = HasPendingAsyncRange(vaddr, size);
				const auto t0          = std::chrono::steady_clock::now();
				WaitPendingAsyncRange(vaddr, size);
				if (had_pending) {
					const auto wait_ns = static_cast<uint64_t>(
					    std::chrono::duration_cast<std::chrono::nanoseconds>(
					        std::chrono::steady_clock::now() - t0)
					        .count());
					++stats.async_wait_cnt;
					stats.async_wait_ns += wait_ns;
					stats.async_wait_max_ns = std::max(stats.async_wait_max_ns, wait_ns);
				}
			} else {
				WaitPendingAsyncRange(vaddr, size);
			}
		}
		if (IsRegionGpuModified(vaddr, size)) {
			const auto start =
			    std::max(Common::AlignDown(vaddr, DownloadWindowSize), buffer.CpuAddress());
			const auto end = std::min(std::max(start + DownloadWindowSize, vaddr + size),
			                          buffer.CpuAddress() + buffer.Size());
			if (g_gpu_wait_stats_enabled) {
				g_last_dl_timing = {};
				const auto t0    = std::chrono::steady_clock::now();
				const bool done  = DownloadBufferMemory<false>(buffer, start, end - start);
				const auto dl_ns = static_cast<uint64_t>(
				    std::chrono::duration_cast<std::chrono::nanoseconds>(
				        std::chrono::steady_clock::now() - t0)
				        .count());
				if (done) {
					if (buffer.readback_hits < UINT32_MAX) ++buffer.readback_hits;
					const auto& t = g_last_dl_timing;
					++stats.downloads_total;
					++(is_write ? stats.downloads_write : stats.downloads_read);
					stats.total_download_bytes += t.bytes;
					stats.total_copy_ranges += t.copy_ranges;
					stats.sched_wait_ns += t.sched_wait_ns;
					stats.sched_wait_max_ns = std::max(stats.sched_wait_max_ns, t.sched_wait_ns);
					stats.prio_wait_ns += t.prio_wait_ns;
					stats.total_dl_ns += dl_ns;
					auto& b       = stats.per_buffer[buffer.CpuAddress()];
					b.buffer_size = buffer.Size();
					++b.calls;
					++(is_write ? b.write_calls : b.read_calls);
					b.wait_ns += t.sched_wait_ns + t.prio_wait_ns;
					b.total_bytes += t.bytes;
					b.copy_ranges += t.copy_ranges;
					UnmarkCleanGpuPages(start, end);
				}
			} else if (DownloadBufferMemory<false>(buffer, start, end - start)) {
				if (buffer.readback_hits < UINT32_MAX) ++buffer.readback_hits;
				UnmarkCleanGpuPages(start, end);
			}
		} else if (g_gpu_wait_stats_enabled) {
			++stats.skipped_not_gpu_dirty;
		}
		if (g_gpu_wait_stats_enabled) {
			MaybeReportReadMemoryStats(stats);
		}
		if (is_write) {
			m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
			QueueBdaSync(vaddr, size);
		}
	};
	if (DrawPrepWorkerPool::IsWorkerThread()) {
		DrawPrepWorkerPool::TryRunOnGpuThread(std::move(read_fn));
		return;
	}
	m_scheduler.Context().GetGpu().SendCommandSync(std::move(read_fn));
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request\n");
	}
	auto& memo =
	    m_find_memo[((vaddr >> CACHING_PAGEBITS) * 0x9e3779b97f4a7c15ull) >> (64u - FIND_MEMO_BITS)];
	if (memo.buffer_epoch == m_buffer_set_epoch && vaddr >= memo.start &&
	    vaddr + size <= memo.end) {
		return memo.id;
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			memo = {buffer.CpuAddress(), buffer.CpuAddress() + buffer.Size(), m_buffer_set_epoch,
			        *owner};
			return *owner;
		}
	}
	const auto  id     = CreateBuffer(vaddr, size);
	const auto& buffer = m_slot_buffers[id];
	memo = {buffer.CpuAddress(), buffer.CpuAddress() + buffer.Size(), m_buffer_set_epoch, id};
	return id;
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		if (!has_stream_leap && (stream_score += buffer.StreamScore()) > StreamLeapThreshold) {
			has_stream_leap = true;
			// Reserve space in the incoming stream's direction of growth.
			// The old buffer extending left of the request predicts growth to the right, and vice versa.
			if (expands_left) {
				end += std::min(StreamLeapSize, (vaddr < LOWER_ADDRESS_SIZE ? LOWER_ADDRESS_SIZE
				                                       : LibKernel::Memory::kExtendedMemoryBase +
				                                             LibKernel::Memory::kExtendedMemorySize) - end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(StreamLeapSize, begin - minimum);
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	new_buffer.readback_hits = std::max(new_buffer.readback_hits, overlap.readback_hits);
	new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
	                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	DeleteBuffer(overlap_id);
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	InvalidateReadOnlySyncCache();
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	const auto overlap = ResolveOverlaps(vaddr, size);

	const auto id = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, overlap.begin,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, overlap.end - overlap.begin);
	const auto& buffer = m_slot_buffers[id];
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
	}
	Register(id);
	return id;
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer, bool* out_kept_sticky) {
	if (out_kept_sticky != nullptr) {
		*out_kept_sticky = false;
	}
	// Read-only lookups on clean ranges have nothing to upload: skip region creation/locking.
	if (!is_written && !m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		if (is_texel_buffer) {
			return SynchronizeBufferFromImage(buffer, vaddr, size);
		}
		return false;
	}
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	// Draw/dispatch bindings always clean and re-protect CPU-dirty pages: leaving them sticky here
	// would re-upload them on every EndDrawWindow() boundary. Sticky pages are restricted to
	// SynchronizeBda(), which runs at submission/BDA boundaries.
	const MemoryTracker::UploadScope upload_scope(!is_written && m_scheduler.HostCopies() != nullptr &&
	                                              m_staging_buffer.IsCoherent() &&
	                                              GuestGpu::IsGpuThread());
	(void)m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, buffer.Offset(address), bytes);
		    total_size += bytes;
	    },
	    [&]() noexcept {
		    const BufferUpload upload {&buffer, copies.size()};
		    UploadCopies({&upload, 1}, copies, total_size);
	    });
	if (is_texel_buffer && !is_written) {
		return SynchronizeBufferFromImage(buffer, vaddr, size);
	}
	return false;
}

void BufferCache::UploadCopies(std::span<const BufferUpload> uploads,
                               std::span<vk::BufferCopy> copies, uint64_t total_size) {
	if (copies.empty()) {
		return;
	}
	const auto tick = m_scheduler.CurrentTick();
	for (const auto& upload: uploads) {
		upload.buffer->last_gpu_tick = tick;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);

	auto*      host_copies = m_scheduler.HostCopies();
	const auto ring        = m_staging_buffer.Mapped();
	const bool hand_over =
	    host_copies != nullptr && m_staging_buffer.IsCoherent() && GuestGpu::IsGpuThread();
	const auto source = UploadMemory(
	    m_graphics, m_scheduler, m_staging_buffer, total_size, 4,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		    const bool in_ring =
		        hand_over && mapped >= ring.data() && mapped < ring.data() + ring.size();
		    // KYTY_ASYNC_REPROTECT: queue deferred write protections on Thread_HostCopy strictly
		    // ahead of the backing copies when every copy goes through HostCopyQueue; otherwise
		    // apply them synchronously on Thread_Gpu before copying.
		    if (auto& deferred = MemoryTracker::DeferredProtects(); !deferred.empty()) {
			    bool can_queue = in_ring;
			    if (can_queue) {
				    size_t scan_first = 0;
				    for (const auto& upload: uploads) {
					    for (const auto& copy: copies.subspan(scan_first, upload.end - scan_first)) {
						    const auto address = upload.buffer->CpuAddress() + copy.dstOffset;
						    if (LibKernel::Memory::FindBackingPointer(address, copy.size) ==
						        nullptr) {
							    can_queue = false;
							    break;
						    }
					    }
					    if (!can_queue) {
						    break;
					    }
					    scan_first = upload.end;
				    }
			    }
			    for (const auto& item: deferred) {
				    if (can_queue) {
					    host_copies->Call(
					        [](void* manager, uint64_t address, uint64_t size) {
						        static_cast<RegionManager*>(manager)->ApplyDeferredProtection(
						            address, size);
					        },
					        item.manager, item.address, item.size);
				    } else {
					    item.manager->ApplyDeferredProtection(item.address, item.size);
				    }
			    }
			    deferred.clear();
		    }
		    size_t first = 0;
		    for (const auto& upload: uploads) {
			    for (auto& copy: copies.subspan(first, upload.end - first)) {
				    const auto  address = upload.buffer->CpuAddress() + copy.dstOffset;
				    const void* backing =
				        in_ring ? LibKernel::Memory::FindBackingPointer(address, copy.size)
				                : nullptr;
				    if (backing != nullptr) {
					    host_copies->Copy(mapped + copy.srcOffset, backing, copy.size);
				    } else if (!LibKernel::Memory::CopySparseMemory(
				                   address, mapped + copy.srcOffset, copy.size)) {
					    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				    }
				    copy.srcOffset += base_offset;
			    }
			    first = upload.end;
		    }
	    });
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const vk::MemoryBarrier before {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                 vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite,
	    .dstAccessMask = vk::AccessFlagBits::eTransferWrite};
	command.PipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                        std::span {&before, 1}, {}, {});
	size_t first = 0;
	for (const auto& upload: uploads) {
		command.CopyBuffer(source.first->Handle(), upload.buffer->Handle(),
		                   copies.subspan(first, upload.end - first));
		first = upload.end;
	}
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                                                vk::AccessFlagBits::eMemoryWrite};
	command.PipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eAllCommands,
	                        vk::DependencyFlagBits::eByRegion, std::span {&after, 1}, {}, {});
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));
	if (g_cache_stats_enabled) {
		++g_obtain_stats.total;
		if (is_written) ++g_obtain_stats.is_written_total;
		if (is_texel_buffer) ++g_obtain_stats.is_texel_total;
		MaybeReportObtainStats(m_buffer_set_epoch, m_sync_epoch, RegionManager::GpuCleanEpoch());
	}

	if (!is_written && size <= CACHING_PAGESIZE &&
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size) &&
	    m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		// Within one draw window the guest has no signal to rewrite the range. A copy made in this
		// tick at most an eighth of a lap ago is nearly a lap ahead of the ring's writes, like a
		// fresh copy, even if the draw's preparation submits the tick.
		auto& copy = m_stream_copies[(vaddr * 0x9e3779b97f4a7c15ull) >> (64u - STREAM_COPY_BITS)];
		const auto tick = m_scheduler.CurrentTick();
		if (copy.vaddr == vaddr && copy.size == size && copy.window == m_draw_window &&
		    copy.tick == tick &&
		    m_stream_buffer.Position() - copy.position <= m_stream_buffer.Size() / 8) {
			if (g_cache_stats_enabled) ++g_obtain_stats.stream_hit;
			return {&m_stream_buffer, copy.offset};
		}
		const auto alignment = std::max<uint64_t>(
		    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
		auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
		if (mapped != nullptr) {
			auto*       host_copies = m_scheduler.HostCopies();
			const void* backing     = (host_copies != nullptr && m_stream_buffer.IsCoherent() &&
			                           GuestGpu::IsGpuThread())
			                              ? LibKernel::Memory::FindBackingPointer(vaddr, size)
			                              : nullptr;
			if (backing != nullptr) {
				host_copies->Copy(mapped, backing, size);
			} else if (!LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
				EXIT("BufferCache: failed to read sparse guest buffer memory\n");
			}
			m_stream_buffer.Commit();
			copy = {vaddr, size, m_draw_window, tick, offset, m_stream_buffer.Position()};
			if (g_cache_stats_enabled) ++g_obtain_stats.stream_new;
			return {&m_stream_buffer, offset};
		}
	}

	const bool     plain_read = !is_written && !is_texel_buffer;
	const auto     page       = vaddr >> CACHING_PAGEBITS;
	const bool     in_page    = plain_read && ((vaddr + size - 1) >> CACHING_PAGEBITS) == page;
	PageMemoSet*   page_set   = nullptr;
	ObtainMemoSet* memo_set   = nullptr;
	uint64_t       cpu_epoch  = 0;
	uint32_t       page_bits  = 0;
	if (plain_read) {
		// Read before any lookup/sync: a CPU write after this point advances the shard epoch.
		cpu_epoch = m_memory_tracker.CpuDirtyEpoch(vaddr, size);
		if (in_page) {
			page_set = &m_page_memo[(page * 0x9e3779b97f4a7c15ull) >> (64u - PAGE_MEMO_BITS)];
			const auto first = (vaddr & (CACHING_PAGESIZE - 1)) / TRACKER_PAGE_SIZE;
			const auto last  = ((vaddr + size - 1) & (CACHING_PAGESIZE - 1)) / TRACKER_PAGE_SIZE;
			page_bits        = ((2u << last) - 1u) & ~((1u << first) - 1u);
			if (cpu_epoch != 0) {
				for (uint32_t way = 0; way < 2u; ++way) {
					const auto& pm = page_set->ways[way];
					if (pm.page == page && pm.buffer_epoch == m_buffer_set_epoch &&
					    pm.cpu_epoch == cpu_epoch && (pm.clean & page_bits) == page_bits) {
						if (g_cache_stats_enabled) ++g_obtain_stats.page_memo_hit;
						auto& buffer = m_slot_buffers[pm.id];
						TouchBuffer(buffer);
						return {&buffer, vaddr - pm.buffer_address};
					}
				}
			}
			if (g_cache_stats_enabled) {
				if (cpu_epoch == 0) {
					++g_obtain_stats.miss_cpu_epoch_zero;
				} else {
					bool matched_page = false;
					bool buf_diff     = false;
					for (const auto& pm: page_set->ways) {
						if (pm.page == page && (pm.clean & page_bits) == page_bits) {
							matched_page = true;
							buf_diff     = (pm.buffer_epoch != m_buffer_set_epoch);
							break;
						}
					}
					if (!matched_page) ++g_obtain_stats.miss_tag_or_bits;
					else if (buf_diff) ++g_obtain_stats.miss_buf_epoch_diff;
					else ++g_obtain_stats.miss_cpu_epoch_diff;
				}
			}
		} else {
			const auto hash = (vaddr ^ (size * 0x9e3779b97f4a7c15ull)) * 0x9e3779b97f4a7c15ull;
			memo_set        = &m_obtain_memo[hash >> (64u - OBTAIN_MEMO_BITS)];
			if (cpu_epoch != 0) {
				for (uint32_t way = 0; way < 2u; ++way) {
					const auto& m = memo_set->ways[way];
					if (m.vaddr == vaddr && m.size == size &&
					    m.buffer_epoch == m_buffer_set_epoch && m.cpu_epoch == cpu_epoch) {
						if (g_cache_stats_enabled) ++g_obtain_stats.obtain_memo_hit;
						auto& buffer = m_slot_buffers[m.id];
						TouchBuffer(buffer);
						return {&buffer, m.offset};
					}
				}
			}
			if (g_cache_stats_enabled) {
				if (cpu_epoch == 0) {
					++g_obtain_stats.miss_cpu_epoch_zero;
				} else {
					bool matched_tag = false;
					bool buf_diff    = false;
					for (const auto& m: memo_set->ways) {
						if (m.vaddr == vaddr && m.size == size) {
							matched_tag = true;
							buf_diff    = (m.buffer_epoch != m_buffer_set_epoch);
							break;
						}
					}
					if (!matched_tag) ++g_obtain_stats.miss_tag_or_bits;
					else if (buf_diff) ++g_obtain_stats.miss_buf_epoch_diff;
					else ++g_obtain_stats.miss_cpu_epoch_diff;
				}
			}
		}
	}

	WrittenMemo* written           = nullptr;
	uint64_t     written_cpu_epoch = 0;
	uint64_t     written_gpu_epoch = 0;
	if (is_written) {
		const auto hash   = (vaddr ^ (size * 0x9e3779b97f4a7c15ull)) * 0x9e3779b97f4a7c15ull;
		written           = &m_written_memo[hash >> (64u - WRITTEN_MEMO_BITS)];
		written_cpu_epoch = RegionManager::CpuDirtyEpoch();
		written_gpu_epoch = RegionManager::GpuCleanEpoch();
		if (written->vaddr == vaddr && written->size == size &&
		    written->buffer_epoch == m_buffer_set_epoch &&
		    written->cpu_epoch == written_cpu_epoch &&
		    written->gpu_epoch == written_gpu_epoch &&
		    (IsBufferInvalid(id) || id == written->id)) {
			if (g_cache_stats_enabled) ++g_obtain_stats.written_memo_hit;
			auto& buffer = m_slot_buffers[written->id];
			TouchBuffer(buffer);
			InvalidateReadOnlySyncCache();
			{
				std::unique_lock lock(m_gpu_modified_mutex);
				m_gpu_modified_ranges.Add(vaddr, size);
			}
			TrackReadbackWrite(buffer, written->id, vaddr, size);
			ForgetColorMetadataChecks(vaddr, size);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);

	const auto record_read_memo = [&]() noexcept {
		if (!plain_read || cpu_epoch == 0 || m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
			return;
		}
		if (page_set != nullptr) {
			const auto page_address = page << CACHING_PAGEBITS;
			for (auto& pm: page_set->ways) {
				if (pm.page == page && pm.buffer_epoch == m_buffer_set_epoch &&
				    pm.cpu_epoch == cpu_epoch && pm.id == id) {
					pm.clean |= page_bits;
					return;
				}
			}
			if (buffer.IsInBounds(page_address, CACHING_PAGESIZE)) {
				const bool all_clean =
				    !m_memory_tracker.IsRegionCpuModified(page_address, CACHING_PAGESIZE);
				const uint32_t way = page_set->next_way;
				page_set->next_way = static_cast<uint8_t>(way ^ 1u);
				page_set->ways[way] = {.page           = page,
				                       .buffer_epoch   = m_buffer_set_epoch,
				                       .cpu_epoch      = cpu_epoch,
				                       .buffer_address = buffer.CpuAddress(),
				                       .id             = id,
				                       .clean          = all_clean ? ALL_PAGE_BITS : page_bits};
			}
		} else if (memo_set != nullptr) {
			uint32_t way = memo_set->next_way;
			for (uint32_t w = 0; w < 2u; ++w) {
				if (memo_set->ways[w].vaddr == vaddr && memo_set->ways[w].size == size) {
					way = w;
					break;
				}
			}
			if (way == memo_set->next_way) {
				memo_set->next_way = static_cast<uint8_t>(way ^ 1u);
			}
			memo_set->ways[way] = {.vaddr        = vaddr,
			                       .size         = size,
			                       .buffer_epoch = m_buffer_set_epoch,
			                       .cpu_epoch    = cpu_epoch,
			                       .offset       = buffer.Offset(vaddr),
			                       .id           = id};
		}
	};

	if (plain_read && m_draw_window != 0) {
		const uint64_t end = vaddr + size;
		if (buffer.synced_epoch == m_sync_epoch) {
			if (vaddr >= buffer.synced_vaddr && end <= buffer.synced_end) {
				if (g_cache_stats_enabled) ++g_obtain_stats.synced_hit;
				record_read_memo();
				return {&buffer, buffer.Offset(vaddr)};
			}
			if (vaddr < buffer.synced_vaddr && end >= buffer.synced_vaddr &&
			    end <= buffer.synced_end) {
				(void)SynchronizeBuffer(buffer, vaddr, buffer.synced_vaddr - vaddr, false, false);
				buffer.synced_vaddr = vaddr;
				record_read_memo();
				return {&buffer, buffer.Offset(vaddr)};
			}
			if (vaddr >= buffer.synced_vaddr && vaddr <= buffer.synced_end &&
			    end > buffer.synced_end) {
				(void)SynchronizeBuffer(buffer, buffer.synced_end, end - buffer.synced_end, false,
				                        false);
				buffer.synced_end = end;
				record_read_memo();
				return {&buffer, buffer.Offset(vaddr)};
			}
			if (vaddr < buffer.synced_vaddr && end > buffer.synced_end) {
				(void)SynchronizeBuffer(buffer, vaddr, buffer.synced_vaddr - vaddr, false, false);
				(void)SynchronizeBuffer(buffer, buffer.synced_end, end - buffer.synced_end, false,
				                        false);
				buffer.synced_vaddr = vaddr;
				buffer.synced_end   = end;
				record_read_memo();
				return {&buffer, buffer.Offset(vaddr)};
			}
		}
		const uint64_t hash =
		    ((vaddr ^ (size * 0x9e3779b97f4a7c15ull)) * 0x9e3779b97f4a7c15ull) >>
		    (64u - SYNCED_RANGE_BITS);
		auto& entry = m_synced_ranges[hash];
		if (entry.epoch == m_sync_epoch && entry.id == id && vaddr >= entry.vaddr &&
		    end <= entry.end) {
			if (g_cache_stats_enabled) ++g_obtain_stats.synced_hit;
			record_read_memo();
			return {&buffer, buffer.Offset(vaddr)};
		}
		if (g_cache_stats_enabled) ++g_obtain_stats.sync_call;
		(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
		entry = {id, vaddr, end, m_sync_epoch};
		if (buffer.synced_epoch != m_sync_epoch || size > buffer.synced_end - buffer.synced_vaddr) {
			buffer.synced_vaddr = vaddr;
			buffer.synced_end   = end;
			buffer.synced_epoch = m_sync_epoch;
		}
		record_read_memo();
		return {&buffer, buffer.Offset(vaddr)};
	}
	if (g_cache_stats_enabled) ++g_obtain_stats.sync_call;
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer);
	if (is_written) {
		InvalidateReadOnlySyncCache();
		{
			std::unique_lock lock(m_gpu_modified_mutex);
			m_gpu_modified_ranges.Add(vaddr, size);
		}
		TrackReadbackWrite(buffer, id, vaddr, size);
		ForgetColorMetadataChecks(vaddr, size);
		if (written != nullptr) {
			*written = {.vaddr        = vaddr,
			            .size         = size,
			            .buffer_epoch = m_buffer_set_epoch,
			            .cpu_epoch    = written_cpu_epoch,
			            .gpu_epoch    = written_gpu_epoch,
			            .id           = id};
		}
	} else {
		record_read_memo();
	}
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}

	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
	});
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	InvalidateReadOnlySyncCache();
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	(void)m_texture_cache.ClearMeta(vaddr);
	if (!IsRegionGpuModified(vaddr, size)) {
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true);
	dst->Fill(dst_offset, size, value);
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	InvalidateReadOnlySyncCache();
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	// A copy into whole levels of a GPU-written image lands on its GPU contents, not stale guest
	// bytes, while no buffer holds the range.
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		return;
	}
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		return;
	}

	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size);
	}
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	// Cached buffers are ordered and non-overlapping. The last buffer beginning before the query
	// end is therefore the only possible intersection.
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

uint64_t BufferCache::LastGpuTickInRegion(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	uint64_t max_tick = 0;
	auto     it       = m_buffers.upper_bound(vaddr);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < vaddr + size; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		if (buffer.CpuAddress() + buffer.Size() > vaddr) {
			max_tick = std::max(max_tick, buffer.last_gpu_tick);
		}
	}
	return max_tick;
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	for (auto& checked: m_checked_color_metadata) {
		checked.Subtract(vaddr, size);
	}
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	if (GuestGpu::IsGpuThread()) {
		return m_gpu_modified_ranges.Intersects(vaddr, size) ||
		       HasPendingAsyncExactRange(vaddr, size);
	}
	std::shared_lock lock(m_gpu_modified_mutex);
	return m_gpu_modified_ranges.Intersects(vaddr, size) || HasPendingAsyncExactRange(vaddr, size);
}

bool BufferCache::HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Contains(vaddr, size);
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::RunGarbageCollector() {
	DrainCompletedAsyncDownloads();
	const auto tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}

	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t age        = std::min<uint64_t>(aggressive ? 80 : 160, tick);
	const size_t   limit      = aggressive ? 64 : 32;

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		// Pages a queued download still carries cannot be released or evicted before it lands.
		WaitPendingAsyncRange(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges, buffer.CpuAddress(),
		                                           buffer.Size(), "garbage collection");
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty && !aggressive) {
			return false;
		}
		if (dirty) {
			EXIT_NOT_IMPLEMENTED(!DownloadBufferMemory<true>(buffer, buffer.CpuAddress(), buffer.Size()));
			dirty_buffers.push_back(id);
		} else {
			m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
			DeleteBuffer(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	// Publish all queued downloads before releasing their tracked pages and owners.
	const auto completion_tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.UnmarkRegionAsGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		Unregister(id);
		m_slot_buffers.erase(id);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::QueueBdaSync(uint64_t vaddr, uint64_t size) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::lock_guard lock(m_bda_sync_mutex);
	m_bda_sync.Add(begin, end - begin);
}

void BufferCache::SynchronizeBda(const RangeSet& mapped) {
	const auto queued = [this] {
		std::lock_guard lock(m_bda_sync_mutex);
		return std::exchange(m_bda_sync, {});
	}();
	const uint32_t sticky_tick =
	    g_sticky_cpu_dirty_enabled
	        ? static_cast<uint32_t>(std::max<uint64_t>(1, m_scheduler.CurrentTick()))
	        : 0;
	RangeSet                    kept_ranges;
	std::vector<vk::BufferCopy> copies;
	std::vector<BufferUpload>   uploads;
	uint64_t                    total_size = 0;
	queued.ForEach([&](uint64_t begin, uint64_t end) {
		mapped.ForEachInRange(begin, end - begin, [&](uint64_t start, uint64_t finish) {
			auto it = m_buffers.upper_bound(start);
			if (it != m_buffers.begin()) {
				--it;
			}
			for (; it != m_buffers.end() && it->first < finish; ++it) {
				auto&      buffer = m_slot_buffers[it->second];
				const auto first  = std::max(buffer.CpuAddress(), start);
				const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), finish);
				if (first < last) {
					// Reads follow every range's protection; a write in between re-queues its page.
					const bool kept_sticky = m_memory_tracker.ForEachUploadRange(
					    first, last - first, false,
					    [&](uint64_t address, uint64_t bytes) noexcept {
						    if (uploads.empty() || uploads.back().buffer != &buffer) {
							    uploads.push_back({&buffer, 0});
						    }
						    copies.emplace_back(total_size, buffer.Offset(address), bytes);
						    uploads.back().end = copies.size();
						    total_size += bytes;
					    },
					    []() noexcept {}, sticky_tick);
					if (kept_sticky) {
						kept_ranges.Add(first, last - first);
					}
				}
			}
		});
	});
	if (!kept_ranges.Empty()) {
		std::lock_guard lock(m_bda_sync_mutex);
		kept_ranges.ForEach([&](uint64_t begin, uint64_t end) { m_bda_sync.Add(begin, end - begin); });
	}
	UploadCopies(uploads, copies, total_size);
}

} // namespace Libs::Graphics
