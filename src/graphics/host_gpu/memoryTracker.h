#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_

#include "common/assert.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/regionManager.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class MemoryTracker final {
public:
	explicit MemoryTracker(PageManager& page_manager);
	~MemoryTracker();

	KYTY_CLASS_NO_COPY(MemoryTracker);

	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] uint64_t CpuDirtyEpoch(uint64_t vaddr, uint64_t size) const noexcept {
		if (size == 0 || size > TRACKER_ADDRESS_SIZE || vaddr > TRACKER_ADDRESS_SIZE - size) {
			return 0;
		}
		uint64_t epoch     = 0;
		uint64_t remaining = size;
		uint64_t index     = vaddr / TRACKER_REGION_SIZE;
		uint64_t offset    = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto  bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			const auto* manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr) {
				return 0;
			}
			epoch += manager->ShardCpuDirtyEpoch(offset, bytes);
			remaining -= bytes;
			offset = 0;
			index++;
		}
		return epoch;
	}
	void               MarkRegionAsCpuModified(uint64_t vaddr, uint64_t size);
	void               UnmarkRegionAsGpuModified(uint64_t vaddr, uint64_t size);
	// Removes protection from a range and flushes GPU-owned data when required.
	// When `fault_tick != 0`, records the access as a genuine guest write fault for sticky-dirty
	// tracking under the same shard lock.
	template <typename Flush>
	void InvalidateRegion(uint64_t vaddr, uint64_t size, Flush&& on_flush,
	                      uint32_t fault_tick = 0) noexcept {
		static_assert(std::is_invocable_v<Flush&>);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			const bool should_flush = [&] {
				// Perform both the GPU modification check and CPU state change with the lock in
				// case the GPU thread is racing to mark the page modified. If a flush is needed,
				// on_flush performs the CPU state change.
				RegionManager::ShardLockGuard lock(*manager, offset, bytes);
				if (manager->IsModified<DirtySource::Gpu>(offset, bytes)) {
					return true;
				}
				if (fault_tick != 0) {
					manager->NoteGuestWriteFault(offset, fault_tick);
				}
				manager->ChangeState<DirtySource::Cpu, true>(offset, bytes);
				return false;
			}();
			if (should_flush) {
				on_flush();
			}
		});
	}

	void ResetStickyState(uint64_t vaddr, uint64_t size) {
		Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			RegionManager::ShardLockGuard lock(*manager, offset, bytes);
			manager->ResetStickyState(offset, bytes);
		});
	}
#if KYTY_BUILD == KYTY_BUILD_DEBUG
	void ValidateGpuDirtyPages(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                           const char* operation) const noexcept;
	void ValidateGpuDirtyOwnership(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                               const char* operation);
#else
	void ValidateGpuDirtyPages(const RangeSet&, uint64_t, uint64_t, const char*) const noexcept {}
	void ValidateGpuDirtyOwnership(const RangeSet&, uint64_t, uint64_t, const char*) {}
#endif

	template <bool clear, typename Func>
	void ForEachDownloadRange(uint64_t vaddr, uint64_t size, Func&& func) {
		static_assert(std::is_nothrow_invocable_v<Func&, uint64_t, uint64_t>);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			RegionManager::ShardLockGuard lock(*manager, offset, bytes);
			manager->ForEachModifiedRange<DirtySource::Gpu, false>(offset, bytes, func);
			if constexpr (clear) {
				manager->ChangeState<DirtySource::Gpu, false>(offset, bytes);
			}
		});
	}

	struct DeferredProtect {
		RegionManager* manager = nullptr;
		uint64_t       address = 0;
		uint64_t       size    = 0;
	};

	class UploadScope final {
	public:
		explicit UploadScope(bool enable = true) noexcept : m_enabled(enable && AsyncReprotectEnabled()) {
			if (m_enabled) {
				++s_upload_scope_depth;
			}
		}
		~UploadScope() {
			if (m_enabled) {
				--s_upload_scope_depth;
				if (s_upload_scope_depth == 0) {
					ApplyDeferredProtections();
				}
			}
		}
		KYTY_CLASS_NO_COPY(UploadScope);

	private:
		bool m_enabled = false;
	};

	[[nodiscard]] static std::vector<DeferredProtect>& DeferredProtects() noexcept {
		return s_deferred_protects;
	}

	static void ApplyDeferredProtections() {
		auto& deferred = s_deferred_protects;
		if (deferred.empty()) {
			return;
		}
		for (const auto& item: deferred) {
			item.manager->ApplyDeferredProtection(item.address, item.size);
		}
		deferred.clear();
	}

	// When `!is_written && sticky_tick != 0`, hot never-GPU-written pages remain CPU-dirty
	// (unprotected) across uploads; returns whether any page in the range was kept sticky.
	template <typename RangeFunc, typename UploadFunc>
	bool ForEachUploadRange(uint64_t vaddr, uint64_t size, bool is_written, RangeFunc&& range_func,
	                        UploadFunc&& upload_func, uint32_t sticky_tick = 0) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, uint64_t, uint64_t>);
		static_assert(std::is_nothrow_invocable_v<UploadFunc&>);
		const bool defer_read  = !is_written && s_upload_scope_depth > 0;
		const bool fast_write  = is_written && s_upload_scope_depth > 0;
		bool       kept_sticky = false;
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			if (!is_written && !manager->IsModified<DirtySource::Cpu>(offset, bytes)) {
				return;
			}
			manager->LockShards(offset, bytes);
			std::vector<PageManager::DeferredRange> local_ranges;
			if (defer_read || fast_write) {
				PageManager::SetDeferredWriteProtectSink(&local_ranges);
			}
			if (!is_written && sticky_tick != 0) {
				kept_sticky |= manager->ForEachCpuDirtyRangeKeepingSticky(offset, bytes, sticky_tick,
				                                                          range_func);
			} else {
				manager->ForEachModifiedRange<DirtySource::Cpu, true>(offset, bytes, range_func);
			}
			if (defer_read || fast_write) {
				PageManager::SetDeferredWriteProtectSink(nullptr);
			}
			if (defer_read) {
				for (const auto& r: local_ranges) {
					manager->BeginDeferredProtection();
					s_deferred_protects.push_back({manager, r.address, r.size});
				}
			}
			if (fast_write) {
				// Transition directly to GPU-dirty (single PROT_NONE mprotect, skipping the
				// intermediate PROT_READ mprotect) and release shard locks before upload_func().
				manager->ChangeState<DirtySource::Gpu, true>(offset, bytes);
				manager->UnlockShards(offset, bytes);
			} else if (!is_written) {
				manager->UnlockShards(offset, bytes);
			}
		});
		upload_func();
		ApplyDeferredProtections();
		if (is_written && !fast_write) {
			Iterate<false>(vaddr, size,
			               [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
				               manager->ChangeState<DirtySource::Gpu, true>(offset, bytes);
				               manager->UnlockShards(offset, bytes);
			               });
		}
		return kept_sticky;
	}

private:
	static constexpr size_t REGION_COUNT = TRACKER_ADDRESS_SIZE / TRACKER_REGION_SIZE;

	template <bool create, typename Func>
	bool Iterate(uint64_t vaddr, uint64_t size, Func&& func) {
		ValidateRange(vaddr, size);
		using Result = std::invoke_result_t<Func, RegionManager*, uint64_t, uint64_t>;
		constexpr bool returns_bool = std::is_same_v<Result, bool>;
		uint64_t       remaining    = size;
		uint64_t       index        = vaddr / TRACKER_REGION_SIZE;
		uint64_t       offset       = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			auto*      manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr && create) {
				manager = GetOrCreateRegion(index);
			}
			if (manager != nullptr) {
				if constexpr (returns_bool) {
					if (func(manager, offset, bytes)) {
						return true;
					}
				} else {
					func(manager, offset, bytes);
				}
			}
			remaining -= bytes;
			offset = 0;
			index++;
		}
		return false;
	}

	static void    ValidateRange(uint64_t vaddr, uint64_t size);
	RegionManager* GetOrCreateRegion(uint64_t index);

	static bool AsyncReprotectEnabled() noexcept {
		static const bool enabled = [] {
			const char* env = std::getenv("KYTY_ASYNC_REPROTECT");
			return env == nullptr || env[0] != '0';
		}();
		return enabled;
	}

	inline static thread_local uint32_t                     s_upload_scope_depth = 0;
	inline static thread_local std::vector<DeferredProtect> s_deferred_protects;

	std::unique_ptr<std::atomic<RegionManager*>[]> m_regions;
	std::vector<std::unique_ptr<RegionManager>>    m_region_storage;
	std::mutex                                     m_region_mutex;
	PageManager&                                   m_page_manager;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
