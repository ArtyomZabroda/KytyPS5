#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/faultManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include <array>
#include <deque>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class CommandScheduler;
class TextureCache;

using BufferId = Common::SlotId;
inline constexpr BufferId NULL_BUFFER_ID {0};

class BufferCache {
public:
	static constexpr uint32_t CACHING_PAGEBITS  = 14;
	static constexpr uint64_t CACHING_PAGESIZE  = uint64_t {1} << CACHING_PAGEBITS;
	static constexpr uint64_t CACHING_NUMPAGES  = (LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemorySize) >> CACHING_PAGEBITS;
	static constexpr uint64_t BDA_PAGETABLE_SIZE =
	    CACHING_NUMPAGES * sizeof(vk::DeviceAddress);

	static constexpr uint64_t PageIndex(uint64_t address) {
		return (address < LOWER_ADDRESS_SIZE
		            ? address
		            : address - LibKernel::Memory::kExtendedMemoryBase + LOWER_ADDRESS_SIZE) >>
		       CACHING_PAGEBITS;
	}
	static constexpr uint64_t GuestAddress(uint64_t offset) {
		return offset < LOWER_ADDRESS_SIZE
		           ? offset
		           : offset - LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemoryBase;
	}

	BufferCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	            TextureCache& texture_cache);
	~BufferCache();
	KYTY_CLASS_NO_COPY(BufferCache);

	void                   InvalidateMemory(uint64_t vaddr, uint64_t size, bool is_guest_fault = false);
	void                   ResetStickyRange(uint64_t vaddr, uint64_t size);
	void                   ReadMemory(uint64_t vaddr, uint64_t size, bool is_write = false);
	// Ends the draw window, whose draws share the stream copies of CPU-written ranges.
	void EndDrawWindow() noexcept {
		m_draw_window++;
		m_sync_epoch++;
	}
	void                   InvalidateReadOnlySyncCache() noexcept { m_sync_epoch++; }
	[[nodiscard]] uint64_t DrawWindow() const noexcept { return m_draw_window; }
	[[nodiscard]] uint64_t BufferSetEpoch() const noexcept { return m_buffer_set_epoch; }
	[[nodiscard]] Buffer&  GetBuffer(BufferId id) { return m_slot_buffers[id]; }
	[[nodiscard]] BufferId FindBuffer(uint64_t vaddr, uint64_t size);
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBuffer(uint64_t vaddr, uint64_t size,
	                                                        bool     is_written,
	                                                        bool     is_texel_buffer = false,
	                                                        BufferId id              = {});
	[[nodiscard]] StreamBuffer&                GetUtilityBuffer(MemoryUsage usage) noexcept {
		switch (usage) {
			case MemoryUsage::Upload: return m_staging_buffer;
			case MemoryUsage::Stream: return m_stream_buffer;
			case MemoryUsage::Download: return m_download_buffer;
			case MemoryUsage::DeviceLocal: return m_device_buffer;
		}
		EXIT("BufferCache: invalid utility-buffer usage\n");
	}
	[[nodiscard]] const Buffer* GetGdsBuffer() const noexcept { return &m_gds_buffer; }
	[[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept { return &m_bda_pagetable_buffer; }
	[[nodiscard]] Buffer* GetFaultBuffer() noexcept { return m_fault_manager.GetFaultBuffer(); }
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBufferForImage(uint64_t vaddr, uint64_t size);
	void FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds);
	void CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
	                bool src_gds);
	// Cache-index and exact dirty-range queries require GPU-thread serialization.
	[[nodiscard]] bool     IsRegionRegistered(uint64_t vaddr, uint64_t size);
	[[nodiscard]] uint64_t LastGpuTickInRegion(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	// Color metadata the GPU found free of the clear keys in `keys` (bits of code >> 5) stays so
	// until a GPU write or download.
	void               MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys);
	[[nodiscard]] bool IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const;
	void               ProcessFaultBuffer();
	// Uploads the CPU-dirty bytes of the queued ranges `mapped` covers behind one barrier pair.
	void SynchronizeBda(const RangeSet& mapped);
	// Queue after the range's state change becomes visible, or a drain could consume it first.
	void               QueueBdaSync(uint64_t vaddr, uint64_t size);
	void               RunGarbageCollector();
	// Queues downloads of GPU-written ranges of buffers the guest keeps reading back. Call
	// right before the current command buffer is submitted.
	void FlushAsyncDownloads();
	// Releases the pages of finished asynchronous downloads to the guest.
	void DrainCompletedAsyncDownloads();

private:
	friend struct BufferCacheTestAccess;

	bool IsBufferInvalid(BufferId id) const { return !id || m_slot_buffers[id].is_deleted; }

	using BufferMap = std::map<uint64_t, BufferId>;
	struct OverlapResult {
		BufferMap::iterator first;
		BufferMap::iterator last;
		uint64_t            begin;
		uint64_t            end;
		bool                has_stream_leap;
	};

	// Copies [previous upload's end, end) go to `buffer`.
	struct BufferUpload {
		Buffer* buffer;
		size_t  end;
	};

	// The stream copy of a CPU-written range, in a slot picked by its address.
	struct StreamCopy {
		uint64_t vaddr    = 0;
		uint64_t size     = 0;
		uint64_t window   = 0;
		uint64_t tick     = 0;
		uint64_t offset   = 0;
		uint64_t position = 0;
	};
	static constexpr uint32_t STREAM_COPY_BITS = 10;

	using PageTable = MultiLevelPageTable<BufferId, CACHING_PAGEBITS, 44, 20>;
	static_assert(CACHING_PAGESIZE == (uint64_t {1} << PageTable::kPageBits));
	void WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source, uint64_t size);
	void TouchBuffer(Buffer& buffer);
	[[nodiscard]] OverlapResult ResolveOverlaps(uint64_t vaddr, uint64_t size);
	void JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score);
	[[nodiscard]] BufferId CreateBuffer(uint64_t vaddr, uint64_t size);
	void                   Register(BufferId id);
	void Unregister(BufferId id);
	template <bool insert>
	void ChangeRegister(BufferId id);
	void DeleteBuffer(BufferId id);
	[[nodiscard]] bool SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                     bool is_written, bool is_texel_buffer,
	                                     bool* out_kept_sticky = nullptr);
	void UploadCopies(std::span<const BufferUpload> uploads, std::span<vk::BufferCopy> copies,
	                  uint64_t total_size);
	[[nodiscard]] bool SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// Synchronous downloads publish before returning; asynchronous callers wait before reuse.
	// A nonzero `completion_id` is reported to DrainCompletedAsyncDownloads once published.
	template <bool async>
	[[nodiscard]] bool DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                        uint64_t completion_id = 0);

	static constexpr uint32_t READBACK_PROMOTE_HITS = 2;
	struct PendingReadbackFlush {
		BufferId id {};
		uint64_t vaddr = 0;
		uint64_t size  = 0;
	};
	// Page-aligned ranges whose GPU bytes a queued download carries to the guest, plus exact
	// GPU-written byte ranges for lock-free/shared-lock false-sharing checks.
	struct PendingAsyncDownload {
		uint64_t                id   = 0;
		uint64_t                tick = 0;
		std::vector<GuestRange> ranges;
		std::vector<GuestRange> exact_ranges;
	};
	void TrackReadbackWrite(const Buffer& buffer, BufferId id, uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool     HasPendingAsyncRange(uint64_t vaddr, uint64_t size) const noexcept;
	[[nodiscard]] bool     HasPendingAsyncExactRange(uint64_t vaddr, uint64_t size) const noexcept;
	[[nodiscard]] uint64_t PendingAsyncTickForRange(uint64_t vaddr, uint64_t size) const noexcept;
	void WaitPendingAsyncRange(uint64_t vaddr, uint64_t size);
	void UnmarkCleanGpuPages(uint64_t begin, uint64_t end);

	std::vector<PendingReadbackFlush> m_pending_readback_flushes;
	std::deque<PendingAsyncDownload>  m_pending_async_downloads;
	uint64_t                          m_next_async_download_id = 1;
	std::mutex                        m_completed_async_mutex;
	std::vector<uint64_t>             m_completed_async_ids;
	void               ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size);

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	FaultManager                                      m_fault_manager;
	Buffer                                            m_gds_buffer;
	Buffer                                            m_bda_pagetable_buffer;
	Common::SlotVector<Buffer>                        m_slot_buffers;
	Common::LeastRecentlyUsedCache<BufferId, uint64_t> m_lru_cache;
	BufferMap                                         m_buffers;
	PageTable                                         m_page_table;
	mutable std::shared_mutex                         m_gpu_modified_mutex;
	RangeSet                                          m_gpu_modified_ranges;
	// One per TileManager::ColorClearSlots key slot.
	std::array<RangeSet, 8>                           m_checked_color_metadata;
	MemoryTracker                                     m_memory_tracker;
	std::mutex                                        m_bda_sync_mutex;
	RangeSet                                          m_bda_sync;
	StreamBuffer                                      m_staging_buffer;
	StreamBuffer                                      m_stream_buffer;
	StreamBuffer                                      m_download_buffer;
	StreamBuffer                                      m_device_buffer;
	struct SyncedRange {
		BufferId id {};
		uint64_t vaddr = 0;
		uint64_t end   = 0;
		uint64_t epoch = 0;
	};
	static constexpr uint32_t SYNCED_RANGE_BITS = 8;
	static constexpr uint32_t PAGE_MEMO_BITS    = 12;
	static constexpr uint32_t OBTAIN_MEMO_BITS  = 12;
	static constexpr uint32_t WRITTEN_MEMO_BITS = 10;
	static constexpr uint32_t ALL_PAGE_BITS =
	    (1u << (CACHING_PAGESIZE / TRACKER_PAGE_SIZE)) - 1u;

	struct PageMemo {
		uint64_t page           = 0;
		uint64_t buffer_epoch   = 0;
		uint64_t cpu_epoch      = 0;
		uint64_t buffer_address = 0;
		BufferId id {};
		uint32_t clean          = 0;
	};
	struct PageMemoSet {
		std::array<PageMemo, 2> ways {};
		uint8_t                 next_way = 0;
	};
	struct ObtainMemo {
		uint64_t vaddr        = 0;
		uint64_t size         = 0;
		uint64_t buffer_epoch = 0;
		uint64_t cpu_epoch    = 0;
		uint64_t offset       = 0;
		BufferId id {};
	};
	struct ObtainMemoSet {
		std::array<ObtainMemo, 2> ways {};
		uint8_t                   next_way = 0;
	};
	struct WrittenMemo {
		uint64_t vaddr        = 0;
		uint64_t size         = 0;
		uint64_t buffer_epoch = 0;
		uint64_t cpu_epoch    = 0;
		uint64_t gpu_epoch    = 0;
		BufferId id {};
	};

	static constexpr uint32_t FIND_MEMO_BITS = 11;
	struct FindMemo {
		uint64_t start        = 0;
		uint64_t end          = 0;
		uint64_t buffer_epoch = 0;
		BufferId id {};
	};

	std::array<StreamCopy, 1u << STREAM_COPY_BITS>       m_stream_copies {};
	std::array<SyncedRange, 1u << SYNCED_RANGE_BITS>     m_synced_ranges {};
	std::array<PageMemoSet, 1u << PAGE_MEMO_BITS>        m_page_memo {};
	std::array<ObtainMemoSet, 1u << OBTAIN_MEMO_BITS>    m_obtain_memo {};
	std::array<WrittenMemo, 1u << WRITTEN_MEMO_BITS>     m_written_memo {};
	std::array<FindMemo, 1u << FIND_MEMO_BITS>           m_find_memo {};
	uint64_t                                          m_draw_window      = 0;
	uint64_t                                          m_sync_epoch       = 1;
	uint64_t                                          m_buffer_set_epoch = 1;
	TextureCache&                                     m_texture_cache;
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t m_trigger_gc_memory  = 1ull * 1024 * 1024 * 1024;
	uint64_t m_critical_gc_memory = 2ull * 1024 * 1024 * 1024;
	uint64_t m_gc_tick            = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
