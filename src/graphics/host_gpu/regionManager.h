#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_

#include "common/assert.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#undef MemoryBarrier
#elif defined(__APPLE__)
#include <pthread.h>
#include <sched.h>
#elif defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

class TrackingSpinLock final {
public:
	void lock() noexcept {
		const auto thread = CurrentThread();
		uint32_t   spins  = 0;
		while (m_lock.test_and_set(std::memory_order_acquire)) {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			// Wait on reads, so the holder's cache line is not written until the lock is free.
			while (m_lock.test(std::memory_order_relaxed)) {
				if (spins < SPINS_BEFORE_YIELD) {
					spins++;
#if defined(__x86_64__) || defined(_M_X64)
					_mm_pause();
#elif defined(_M_ARM64)
					__yield();
#elif defined(__aarch64__)
					asm volatile("yield");
#endif
				} else {
					for (int i = 0; i < 32; ++i) {
#if defined(__x86_64__) || defined(_M_X64)
						_mm_pause();
#elif defined(_M_ARM64)
						__yield();
#elif defined(__aarch64__)
						asm volatile("yield");
#endif
					}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
					SwitchToThread();
#else
					sched_yield();
#endif
				}
			}
		}
		m_owner.store(thread, std::memory_order_relaxed);
	}
	void unlock() noexcept {
		EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) != CurrentThread());
		m_owner.store(0, std::memory_order_relaxed);
		m_lock.clear(std::memory_order_release);
	}

private:
	static constexpr uint32_t SPINS_BEFORE_YIELD = 512;
	static uint32_t CurrentThread() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		return GetCurrentThreadId();
#elif defined(__APPLE__)
		// mach thread port is a nonzero per-thread id (0 is the "no owner" sentinel).
		static thread_local const uint32_t tid =
		    static_cast<uint32_t>(pthread_mach_thread_np(pthread_self()));
		return tid;
#elif defined(__linux__)
		static thread_local const uint32_t tid = static_cast<uint32_t>(::syscall(SYS_gettid));
		return tid;
#else
		EXIT("region tracking thread identity is unsupported on this platform\n");
#endif
	}

	std::atomic_flag     m_lock = ATOMIC_FLAG_INIT;
	std::atomic_uint32_t m_owner {0};
};

static_assert(std::atomic_uint32_t::is_always_lock_free);

class RegionManager final {
public:
	class ShardLockGuard final {
	public:
		ShardLockGuard(RegionManager& manager, uint64_t offset, uint64_t size) noexcept
		    : m_manager(manager), m_offset(offset), m_size(size) {
			m_manager.LockShards(m_offset, m_size);
		}
		~ShardLockGuard() { m_manager.UnlockShards(m_offset, m_size); }

		KYTY_CLASS_NO_COPY(ShardLockGuard);

	private:
		RegionManager& m_manager;
		uint64_t       m_offset;
		uint64_t       m_size;
	};

	RegionManager(PageManager& page_manager, uint64_t cpu_addr)
	    : m_page_manager(page_manager), m_cpu_addr(cpu_addr) {
		m_cpu_dirty.Fill();
		s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
	}

	KYTY_CLASS_NO_COPY(RegionManager);

	[[nodiscard]] static uint64_t CpuDirtyEpoch() noexcept {
		return s_cpu_dirty_epoch.load(std::memory_order_acquire);
	}

	[[nodiscard]] static uint64_t GpuCleanEpoch() noexcept {
		return s_gpu_clean_epoch.load(std::memory_order_acquire);
	}

	[[nodiscard]] uint64_t ShardCpuDirtyEpoch(uint64_t offset, uint64_t size) const noexcept {
		if (m_deferred_protects.load(std::memory_order_acquire) != 0) {
			return 0;
		}
		if (offset == 0 && size == TRACKER_REGION_SIZE) {
			return m_region_cpu_dirty_epoch.load(std::memory_order_acquire);
		}
		const auto [first, last] = GetShardRange(offset, size);
		uint64_t epoch = 0;
		for (size_t s = first; s < last; ++s) {
			epoch += m_shards[s].cpu_dirty_epoch.load(std::memory_order_acquire);
		}
		return epoch;
	}

	void BeginDeferredProtection() noexcept {
		m_deferred_protects.fetch_add(1, std::memory_order_acq_rel);
	}

	[[nodiscard]] bool DeferredProtectionPending() const noexcept {
		return m_deferred_protects.load(std::memory_order_acquire) != 0;
	}

	void ApplyDeferredProtection(uint64_t vaddr, uint64_t size) {
		m_page_manager.ReapplyProtection(vaddr, size);
		if (vaddr >= m_cpu_addr && vaddr < m_cpu_addr + TRACKER_REGION_SIZE && size != 0) {
			const uint64_t offset = vaddr - m_cpu_addr;
			const uint64_t bytes  = std::min(size, TRACKER_REGION_SIZE - offset);
			const auto [first, last] = GetShardRange(offset, bytes);
			for (size_t s = first; s < last; ++s) {
				m_shards[s].cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
			}
			m_region_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
		}
		m_deferred_protects.fetch_sub(1, std::memory_order_acq_rel);
	}

	void LockShards(uint64_t offset, uint64_t size) noexcept {
		const auto [first, last] = GetShardRange(offset, size);
		for (size_t s = first; s < last; ++s) {
			m_shards[s].lock.lock();
		}
	}

	void UnlockShards(uint64_t offset, uint64_t size) noexcept {
		const auto [first, last] = GetShardRange(offset, size);
		for (size_t s = last; s > first; --s) {
			m_shards[s - 1].lock.unlock();
		}
	}

	template <DirtySource source>
	[[nodiscard]] bool IsModified(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return GetBits<source>().Any(start, end);
	}

	template <DirtySource source, bool enable>
	void ChangeState(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		if constexpr (source == DirtySource::Cpu && enable) {
			if (m_gpu_dirty.Any(start, end)) {
				EXIT("CPU dirty state conflicts with GPU dirty state\n");
			}
		}
		auto&      bits = GetBits<source>();
		RegionBits changed = enable ? RegionBits(~bits, start, end) : RegionBits(bits, start, end);
		if constexpr (enable) {
			bits.SetRange(start, end);
		} else {
			bits.UnsetRange(start, end);
		}
		if constexpr (source == DirtySource::Cpu) {
			if constexpr (enable) {
				const auto first_shard = start / TRACKER_SHARD_PAGES;
				const auto last_shard  = (end - 1) / TRACKER_SHARD_PAGES + 1;
				for (size_t s = first_shard; s < last_shard; ++s) {
					m_shards[s].cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
				}
				m_region_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
				s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
			}
			UpdateProtection<!enable, false>(changed);
		} else {
			if constexpr (enable) {
				m_gpu_ever_written.SetRange(start, end);
				m_sticky_cpu.UnsetRange(start, end);
				ClearHotStreaks(start, end);
			} else {
				const auto first_shard = start / TRACKER_SHARD_PAGES;
				const auto last_shard  = (end - 1) / TRACKER_SHARD_PAGES + 1;
				for (size_t s = first_shard; s < last_shard; ++s) {
					m_shards[s].gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				}
				s_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
			}
			UpdateProtection<enable, true>(changed);
		}
	}

	template <DirtySource source, bool clear, typename Func>
	void ForEachModifiedRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      bits         = GetBits<source>();
		if (!bits.Any(start, end)) {
			return;
		}
		RegionBits mask(bits, start, end);
		if constexpr (clear) {
			bits.UnsetRange(start, end);
			if constexpr (source == DirtySource::Cpu) {
				m_sticky_cpu.UnsetRange(start, end);
				UpdateProtection<true, false>(mask);
			} else {
				const auto first_shard = start / TRACKER_SHARD_PAGES;
				const auto last_shard  = (end - 1) / TRACKER_SHARD_PAGES + 1;
				for (size_t s = first_shard; s < last_shard; ++s) {
					m_shards[s].gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				}
				s_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				UpdateProtection<false, true>(mask);
			}
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	// Records a genuine guest write fault on the page containing `offset` (caller holds shard lock).
	void NoteGuestWriteFault(uint64_t offset, uint32_t tick) {
		const size_t page = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		if (m_gpu_ever_written.Get(page)) {
			return;
		}
		const size_t s     = page / TRACKER_SHARD_PAGES;
		const size_t local = page % TRACKER_SHARD_PAGES;
		auto&        hot   = m_shards[s].hot;
		if (!hot) {
			hot = std::make_unique<HotShardState>();
		}
		const uint32_t last_clean = hot->last_clean_tick[local];
		if (last_clean != 0 && tick >= last_clean &&
		    (tick - last_clean) <= STICKY_FAULT_WINDOW_TICKS) {
			if (hot->fault_streak[local] < STICKY_PROMOTE_STREAK) {
				++hot->fault_streak[local];
			}
		} else {
			hot->fault_streak[local] = 1;
		}
	}

	// Consumes CPU-dirty ranges while keeping hot, never-GPU-written pages CPU-dirty (unprotected)
	// so repeated per-frame guest writes avoid mprotect/TLB-shootdown/SIGSEGV churn. Every
	// STICKY_PROBE_PERIOD ticks a sticky page is cleaned and re-protected once to probe activity.
	// Caller holds shard locks for [offset, offset + size).
	template <typename Func>
	bool ForEachCpuDirtyRangeKeepingSticky(uint64_t offset, uint64_t size, uint32_t tick,
	                                       Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		if (!m_cpu_dirty.Any(start, end)) {
			return false;
		}
		RegionBits mask(m_cpu_dirty, start, end);
		RegionBits to_protect;
		bool       kept_any = false;
		for (const auto [first, last]: mask) {
			for (size_t p = first; p < last; ++p) {
				const size_t s     = p / TRACKER_SHARD_PAGES;
				const size_t local = p % TRACKER_SHARD_PAGES;
				auto*        hot   = m_shards[s].hot.get();
				bool         keep  = false;
				if (!m_gpu_ever_written.Get(p) && !m_gpu_dirty.Get(p) && hot != nullptr) {
					if (m_sticky_cpu.Get(p)) {
						if (hot->last_sticky_tick[local] != tick) {
							hot->last_sticky_tick[local] = tick;
							if (hot->probe_countdown[local] > 0) {
								--hot->probe_countdown[local];
							}
						}
						keep = hot->probe_countdown[local] > 0;
					} else if (hot->fault_streak[local] >= STICKY_PROMOTE_STREAK) {
						m_sticky_cpu.Set(p);
						hot->probe_countdown[local]  = STICKY_PROBE_PERIOD;
						hot->last_sticky_tick[local] = tick;
						keep                         = true;
					}
				}
				if (keep) {
					kept_any = true;
				} else {
					m_cpu_dirty.Unset(p);
					m_sticky_cpu.Unset(p);
					to_protect.Set(p);
					if (hot != nullptr) {
						hot->last_clean_tick[local] = tick;
					}
				}
			}
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
		UpdateProtection<true, false>(to_protect);
		return kept_any;
	}

	// Resets sticky and GPU-ever-written history for recycled/unmapped guest ranges (caller holds
	// shard locks).
	void ResetStickyState(uint64_t offset, uint64_t size) noexcept {
		const auto [start, end] = GetPageRange(offset, size);
		m_gpu_ever_written.UnsetRange(start, end);
		m_sticky_cpu.UnsetRange(start, end);
		const size_t first_shard = start / TRACKER_SHARD_PAGES;
		const size_t last_shard  = (end - 1) / TRACKER_SHARD_PAGES + 1;
		for (size_t s = first_shard; s < last_shard; ++s) {
			auto* hot = m_shards[s].hot.get();
			if (hot == nullptr) {
				continue;
			}
			const size_t shard_base = s * TRACKER_SHARD_PAGES;
			const size_t lo         = std::max(start, shard_base) - shard_base;
			const size_t hi         = std::min(end, shard_base + TRACKER_SHARD_PAGES) - shard_base;
			for (size_t local = lo; local < hi; ++local) {
				hot->last_clean_tick[local]  = 0;
				hot->last_sticky_tick[local] = 0;
				hot->fault_streak[local]     = 0;
				hot->probe_countdown[local]  = 0;
			}
		}
	}

private:
	static constexpr uint32_t STICKY_FAULT_WINDOW_TICKS = 4;
	static constexpr uint8_t  STICKY_PROMOTE_STREAK     = 3;
	static constexpr uint8_t  STICKY_PROBE_PERIOD       = 12;

	struct HotShardState {
		std::array<uint32_t, TRACKER_SHARD_PAGES> last_clean_tick {};
		std::array<uint32_t, TRACKER_SHARD_PAGES> last_sticky_tick {};
		std::array<uint8_t, TRACKER_SHARD_PAGES>  fault_streak {};
		std::array<uint8_t, TRACKER_SHARD_PAGES>  probe_countdown {};
	};

	struct alignas(64) Shard {
		TrackingSpinLock               lock;
		std::atomic<uint64_t>          cpu_dirty_epoch {1};
		std::atomic<uint64_t>          gpu_clean_epoch {1};
		std::unique_ptr<HotShardState> hot;
	};

	void ClearHotStreaks(size_t start, size_t end) noexcept {
		const size_t first_shard = start / TRACKER_SHARD_PAGES;
		const size_t last_shard  = (end - 1) / TRACKER_SHARD_PAGES + 1;
		for (size_t s = first_shard; s < last_shard; ++s) {
			auto* hot = m_shards[s].hot.get();
			if (hot == nullptr) {
				continue;
			}
			const size_t shard_base = s * TRACKER_SHARD_PAGES;
			const size_t lo         = std::max(start, shard_base) - shard_base;
			const size_t hi         = std::min(end, shard_base + TRACKER_SHARD_PAGES) - shard_base;
			for (size_t local = lo; local < hi; ++local) {
				hot->fault_streak[local]    = 0;
				hot->probe_countdown[local] = 0;
			}
		}
	}

	// CPU-dirty pages are not write-watched; GPU-dirty pages are read-watched.
	template <bool track, bool is_read>
	void UpdateProtection(RegionBits& changed) {
		if (!changed.None()) {
			m_page_manager.UpdatePageWatchersForRegion<track, is_read>(m_cpu_addr, changed);
		}
	}

	template <DirtySource source>
	RegionBits& GetBits() {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	template <DirtySource source>
	const RegionBits& GetBits() const {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	[[nodiscard]] static std::pair<size_t, size_t> GetPageRange(uint64_t offset, uint64_t size) {
		return {static_cast<size_t>(offset / TRACKER_PAGE_SIZE),
		        static_cast<size_t>((offset + size + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE)};
	}

	[[nodiscard]] static std::pair<size_t, size_t> GetShardRange(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		return {start / TRACKER_SHARD_PAGES, (end - 1) / TRACKER_SHARD_PAGES + 1};
	}

	PageManager&                           m_page_manager;
	uint64_t                               m_cpu_addr = 0;
	RegionBits                             m_cpu_dirty;
	RegionBits                             m_gpu_dirty;
	RegionBits                             m_gpu_ever_written;
	RegionBits                             m_sticky_cpu;
	std::array<Shard, TRACKER_REGION_SHARDS> m_shards {};
	std::atomic<uint64_t>                  m_region_cpu_dirty_epoch {1};
	std::atomic<uint32_t>                  m_deferred_protects {0};
	inline static std::atomic<uint64_t>    s_cpu_dirty_epoch {1};
	inline static std::atomic<uint64_t>    s_gpu_clean_epoch {1};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
