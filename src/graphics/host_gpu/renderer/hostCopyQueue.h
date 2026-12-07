#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HOSTCOPYQUEUE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HOSTCOPYQUEUE_H_

#include "common/alignment.h"
#include "common/common.h"
#include "common/profiler.h"
#include "common/threads.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace Libs::Graphics {

// Dedicated host-to-WC-device copy worker for Thread_Gpu.
//
// Thread_Gpu batches memcpy jobs into an SPSC ring and hands them off to Thread_HostCopy, keeping
// write-combined (WC) bus drains and large guest->staging copies off Thread_Gpu. Completion is
// tracked by a monotonic counter published with a release store after _mm_sfence().
//
// Synchronization contract:
//  - Before vkQueueSubmit, the submitting thread calls WaitFor(host_copy_seq) (where host_copy_seq
//    was returned by Flush() on Thread_Gpu when recording the submit).
//  - Before unmapping guest memory or running a synchronous guest-visible readback, Thread_Gpu
//    calls Drain() so no pending Copy() reads from memory the guest may overwrite or unmap.
class HostCopyQueue {
public:
	static constexpr size_t BatchSize = 32;
	static constexpr size_t RingSlots = 2048; // Must be power of two.

	HostCopyQueue()
	    : m_ring(std::make_unique<std::byte[]>(RingChunkSize * RingChunks)),
	      m_thread([this] { Run(); }) {}

	~HostCopyQueue() {
		(void)Flush();
		{
			std::lock_guard lock(m_wake_mutex);
			m_stopping.store(true, std::memory_order_release);
		}
		m_wake_cv.notify_all();
		if (m_thread.joinable()) {
			m_thread.join();
		}
	}

	KYTY_CLASS_NO_COPY(HostCopyQueue);

	// Producer (Thread_Gpu): queues a copy from persistent backing memory into mapped WC memory.
	void Copy(void* destination, const void* source, size_t size) {
		if (size == 0) {
			return;
		}
		QueueJob({destination, source, size, nullptr});
		m_source_copies = m_queued + m_pending.count;
	}

	// Producer (Thread_Gpu): queues call(context, a, b) on Thread_HostCopy in strict FIFO order
	// with copies (used by KYTY_ASYNC_REPROTECT to apply mprotect ahead of the backing copies).
	void Call(void (*call)(void*, uint64_t, uint64_t), void* context, uint64_t a, uint64_t b) {
		QueueJob({reinterpret_cast<void*>(a), context, static_cast<size_t>(b), call});
		m_source_copies = m_queued + m_pending.count;
	}

	// Producer (Thread_Gpu): stages short-lived host bytes in a cached ring so Thread_Gpu avoids
	// writing to WC memory directly.
	void CopyInline(void* destination, const void* source, size_t size) {
		if (size == 0) {
			return;
		}
		if (size > RingChunkSize) {
			std::memcpy(destination, source, size);
			return;
		}
		if (m_ring_offset + size > RingChunkSize) {
			NextRingChunk();
		}
		auto* staged = m_ring.get() + m_ring_chunk * RingChunkSize + m_ring_offset;
		std::memcpy(staged, source, size);
		m_ring_offset += Common::AlignUp(size, size_t {16});
		m_ring_users[m_ring_chunk] = m_queued + m_pending.count + 1;
		QueueJob({destination, staged, size, nullptr});
	}

	// Producer (Thread_Gpu): publishes any gathered batch and returns the total queued job count.
	uint64_t Flush() {
		if (m_pending.count != 0) {
			m_queued += m_pending.count;
			PushBatch(m_pending, true);
			m_pending.count = 0;
		} else {
			WakeIfSleeping();
		}
		return m_queued;
	}

	// Any thread (Thread_VkRecord / Thread_Gpu): waits until at least `count` jobs completed.
	void WaitFor(uint64_t count) noexcept {
		if (m_completed.load(std::memory_order_acquire) >= count) {
			return;
		}
		// Short spin before blocking on CV for low-latency submit handoff.
		for (int i = 0; i < 64; ++i) {
			if (m_completed.load(std::memory_order_acquire) >= count) {
				return;
			}
			CpuPause();
		}
		std::unique_lock lock(m_done_mutex);
		m_done_waiters.fetch_add(1, std::memory_order_seq_cst);
		m_done_cv.wait(lock, [this, count] {
			return m_completed.load(std::memory_order_acquire) >= count;
		});
		m_done_waiters.fetch_sub(1, std::memory_order_relaxed);
	}

	// Producer (Thread_Gpu): waits until all Copy() jobs reading backing memory have completed.
	void Drain() {
		if (m_completed.load(std::memory_order_acquire) >= m_source_copies) {
			return;
		}
		(void)Flush();
		WaitFor(m_source_copies);
	}

private:
	static constexpr size_t RingChunkSize = size_t {128} << 10u;
	static constexpr size_t RingChunks    = 64; // 8 MiB cached staging ring.

	using CallFn = void (*)(void*, uint64_t, uint64_t);

	struct Job {
		void*       dst  = nullptr;
		const void* src  = nullptr;
		size_t      size = 0;
		CallFn      call = nullptr;
	};

	struct Batch {
		std::array<Job, BatchSize> jobs {};
		size_t                     count = 0;
	};

	static inline void CpuPause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
		_mm_pause();
#endif
	}

	void QueueJob(const Job& job) {
		m_pending.jobs[m_pending.count++] = job;
		if (m_pending.count == BatchSize) {
			m_queued += m_pending.count;
			PushBatch(m_pending, false);
			m_pending.count = 0;
		}
	}

	void WakeIfSleeping() {
		if (m_sleeping.load(std::memory_order_seq_cst)) {
			{
				std::lock_guard lock(m_wake_mutex);
			}
			m_wake_cv.notify_one();
		}
	}

	void NextRingChunk() {
		m_ring_chunk  = (m_ring_chunk + 1) % RingChunks;
		m_ring_offset = 0;
		const uint64_t needed = m_ring_users[m_ring_chunk];
		if (needed != 0 && m_completed.load(std::memory_order_acquire) < needed) {
			(void)Flush();
			WaitFor(needed);
		}
	}

	void PushBatch(const Batch& batch, bool force_wake) {
		const uint64_t head = m_head.load(std::memory_order_relaxed);
		uint64_t       tail = m_tail.load(std::memory_order_acquire);
		while (head - tail >= RingSlots) {
			WakeIfSleeping();
			CpuPause();
			tail = m_tail.load(std::memory_order_acquire);
		}
		m_slots[head & (RingSlots - 1)] = batch;
		m_head.store(head + 1, std::memory_order_seq_cst);
		// Avoid waking Thread_HostCopy on every single small batch when it is sleeping: wake once
		// at least 4 batches (128 copies) are queued, or immediately on Flush() before Submit/Drain.
		if (force_wake || (head + 1 - tail) >= 4) {
			WakeIfSleeping();
		}
	}

	void Run() {
		KYTY_PROFILER_THREAD("Thread_HostCopy");
		Common::Thread::ScopedHostThreadRole role(Common::Thread::HostThreadRole::GpuWorker);

		uint64_t done = 0;
		for (;;) {
			uint64_t tail = m_tail.load(std::memory_order_relaxed);
			if (tail == m_head.load(std::memory_order_acquire)) {
				// Thread_HostCopy shares the GpuWorker CPU with Thread_VkRecord, so avoid a long
				// timed spin that would starve Thread_VkRecord; do only a brief pause check before
				// sleeping.
				bool got_work = false;
				for (int i = 0; i < 32; ++i) {
					if (tail != m_head.load(std::memory_order_acquire)) {
						got_work = true;
						break;
					}
					if (m_stopping.load(std::memory_order_acquire)) {
						return;
					}
					CpuPause();
				}
				if (!got_work) {
					std::unique_lock lock(m_wake_mutex);
					m_sleeping.store(true, std::memory_order_seq_cst);
					m_wake_cv.wait(lock, [this, tail] {
						return tail != m_head.load(std::memory_order_acquire) ||
						       m_stopping.load(std::memory_order_acquire);
					});
					m_sleeping.store(false, std::memory_order_relaxed);
					if (tail == m_head.load(std::memory_order_acquire) &&
					    m_stopping.load(std::memory_order_acquire)) {
						return;
					}
				}
			}

			// Drain all currently available batches before fencing once.
			const uint64_t head = m_head.load(std::memory_order_acquire);
			while (tail < head) {
				const auto& batch = m_slots[tail & (RingSlots - 1)];
				for (size_t i = 0; i < batch.count; ++i) {
					const auto& job = batch.jobs[i];
					if (job.call != nullptr) {
						job.call(const_cast<void*>(job.src), reinterpret_cast<uint64_t>(job.dst),
						         static_cast<uint64_t>(job.size));
					} else {
						std::memcpy(job.dst, job.src, job.size);
					}
				}
				done += batch.count;
				++tail;
			}
			m_tail.store(tail, std::memory_order_release);
#if defined(__x86_64__) || defined(_M_X64)
			// Drain write-combining buffers before publishing completion to vkQueueSubmit.
			_mm_sfence();
#endif
			m_completed.store(done, std::memory_order_seq_cst);
			if (m_done_waiters.load(std::memory_order_seq_cst) != 0) {
				{
					std::lock_guard lock(m_done_mutex);
				}
				m_done_cv.notify_all();
			}
		}
	}

	std::array<Batch, RingSlots> m_slots {};
	alignas(64) std::atomic<uint64_t> m_head {0};
	alignas(64) std::atomic<uint64_t> m_tail {0};
	alignas(64) std::atomic<uint64_t> m_completed {0};

	std::mutex              m_wake_mutex;
	std::condition_variable m_wake_cv;
	std::atomic<bool>       m_sleeping {false};
	std::atomic<bool>       m_stopping {false};

	std::mutex              m_done_mutex;
	std::condition_variable m_done_cv;
	std::atomic<size_t>     m_done_waiters {0};

	// Producer-only state (Thread_Gpu).
	alignas(64) Batch                m_pending {};
	uint64_t                         m_queued        = 0;
	uint64_t                         m_source_copies = 0;
	std::unique_ptr<std::byte[]>     m_ring;
	std::array<uint64_t, RingChunks> m_ring_users {};
	size_t                           m_ring_chunk  = 0;
	size_t                           m_ring_offset = 0;

	std::thread m_thread;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HOSTCOPYQUEUE_H_
