#include "graphics/host_gpu/renderer/drawPrepPool.h"

#include "common/profiler.h"
#include "common/threads.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace Libs::Graphics {

namespace {

constexpr size_t  kChunkSize             = 2;
constexpr int64_t kDefaultMaxSpinUs      = 64;
constexpr int64_t kMinAdaptiveSpinUs     = 16;
constexpr int64_t kInitialAdaptiveSpinUs = 24;
constexpr int64_t kIdleGraceSpinCapUs    = 24;

int64_t ResolveMaxSpinUs() {
	if (const char* env = std::getenv("KYTY_DRAW_PREP_SPIN_US"); env != nullptr) {
		char*      end = nullptr;
		const long val = std::strtol(env, &end, 10);
		if (end != env) {
			return std::clamp<int64_t>(val, 0, 250);
		}
	}
	return kDefaultMaxSpinUs;
}

size_t ResolveWorkerCount() {
	if (const char* env = std::getenv("KYTY_DRAW_PREP_WORKERS"); env != nullptr) {
		char*      end = nullptr;
		const long val = std::strtol(env, &end, 10);
		if (end != env) {
			return static_cast<size_t>(std::clamp<long>(val, 0, 6));
		}
	}
	return static_cast<size_t>(std::clamp(Common::Thread::GetRecommendedGpuWorkerCount(), 0, 6));
}

inline void CpuPause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#endif
}

} // namespace

DrawPrepWorkerPool::DrawPrepWorkerPool() {
	const size_t count = ResolveWorkerCount();
	m_workers.reserve(count);
	for (size_t i = 0; i < count; ++i) {
		m_workers.emplace_back(
		    [this, i](std::stop_token stop) { WorkerLoop(std::move(stop), i); });
	}
}

DrawPrepWorkerPool::~DrawPrepWorkerPool() {
	{
		std::lock_guard lock(m_mutex);
		m_stopping.store(true, std::memory_order_release);
		m_generation.fetch_add(1, std::memory_order_seq_cst);
	}
	m_cv.notify_all();
	for (auto& worker: m_workers) {
		worker.request_stop();
		if (worker.joinable()) {
			worker.join();
		}
	}
}

namespace {
thread_local DrawPrepWorkerPool* t_current_pool = nullptr;

struct ScopedCurrentPool {
	explicit ScopedCurrentPool(DrawPrepWorkerPool* pool) noexcept : prev(t_current_pool) { t_current_pool = pool; }
	~ScopedCurrentPool() { t_current_pool = prev; }
	DrawPrepWorkerPool* prev;
};
} // namespace

bool DrawPrepWorkerPool::IsWorkerThread() noexcept {
	return t_current_pool != nullptr;
}

bool DrawPrepWorkerPool::TryRunOnGpuThread(Common::UniqueFunction<void>&& fn) {
	DrawPrepWorkerPool* const pool = t_current_pool;
	if (pool == nullptr) {
		return false;
	}
	FaultRequest req;
	req.fn = std::move(fn);
	{
		std::lock_guard lock(pool->m_fault_mutex);
		pool->m_fault_queue.push_back(&req);
		pool->m_has_fault_requests.store(true, std::memory_order_release);
	}
	pool->m_fault_cv.notify_one();

	std::unique_lock lock(req.mutex);
	req.cv.wait(lock, [&req] { return req.done; });
	return true;
}

void DrawPrepWorkerPool::ServiceFaultRequests() {
	for (;;) {
		FaultRequest* req = nullptr;
		{
			std::lock_guard lock(m_fault_mutex);
			if (m_fault_queue.empty()) {
				m_has_fault_requests.store(false, std::memory_order_release);
				return;
			}
			req = m_fault_queue.front();
			m_fault_queue.pop_front();
			if (m_fault_queue.empty()) {
				m_has_fault_requests.store(false, std::memory_order_release);
			}
		}
		req->fn();
		{
			std::lock_guard lock(req->mutex);
			req->done = true;
		}
		req->cv.notify_one();
	}
}

void DrawPrepWorkerPool::ConfigurePipeline(size_t ring_size, PipelineItemFn fn, void* ctx) {
	m_pipe_ring_size = ring_size;
	m_pipe_fn        = fn;
	m_pipe_ctx       = ctx;
}

void DrawPrepWorkerPool::PublishPipelineItem(uint64_t new_produce_idx) {
	m_pipe_active.store(true, std::memory_order_relaxed);
	m_pipe_produce_idx.store(new_produce_idx, std::memory_order_seq_cst);
	if (m_sleeping_workers.load(std::memory_order_seq_cst) != 0) {
		{
			std::lock_guard lock(m_mutex);
		}
		m_cv.notify_one();
	}
}

bool DrawPrepWorkerPool::TryClaimPipelineItem(uint64_t expected_idx) {
	uint64_t expected = expected_idx;
	return m_pipe_claim_idx.compare_exchange_strong(
	    expected, expected_idx + 1, std::memory_order_acq_rel, std::memory_order_acquire);
}

bool DrawPrepWorkerPool::TryClaimAnyPipelineItem(uint64_t& claimed_idx) {
	uint64_t idx = m_pipe_claim_idx.load(std::memory_order_acquire);
	while (idx < m_pipe_produce_idx.load(std::memory_order_acquire)) {
		if (m_pipe_claim_idx.compare_exchange_weak(idx, idx + 1, std::memory_order_acq_rel,
		                                           std::memory_order_acquire)) {
			claimed_idx = idx;
			return true;
		}
	}
	return false;
}

void DrawPrepWorkerPool::WaitPipelineIdle() {
	m_pipe_active.store(false, std::memory_order_release);
	while (m_pipe_in_flight.load(std::memory_order_acquire) != 0) {
		if (m_has_fault_requests.load(std::memory_order_acquire)) {
			ServiceFaultRequests();
		} else {
			CpuPause();
		}
	}
	ServiceFaultRequests();
}

void DrawPrepWorkerPool::PollFaultRequests() {
	if (m_has_fault_requests.load(std::memory_order_acquire)) {
		ServiceFaultRequests();
	}
}

void DrawPrepWorkerPool::DrainWork(size_t worker_idx) {
	const size_t total = m_count;
	TaskFn const fn    = m_task_fn;
	void* const  ctx   = m_task_ctx;
	for (;;) {
		const size_t begin = m_next_index.fetch_add(kChunkSize, std::memory_order_relaxed);
		if (begin >= total) {
			break;
		}
		const size_t end = std::min(begin + kChunkSize, total);
		for (size_t i = begin; i < end; ++i) {
			fn(ctx, worker_idx, i);
			if (worker_idx == m_workers.size() && m_has_fault_requests.load(std::memory_order_acquire)) {
				ServiceFaultRequests();
			}
		}
	}
}

void DrawPrepWorkerPool::WorkerLoop(std::stop_token stop, size_t worker_idx) {
	KYTY_PROFILER_THREAD("Thread_DrawPrep");
	Common::Thread::ScopedHostThreadRole role(Common::Thread::HostThreadRole::GpuPoolWorker);
	ScopedCurrentPool                     pool_scope(this);

	const int64_t max_spin_us      = ResolveMaxSpinUs();
	int64_t       adaptive_spin_us = std::min<int64_t>(max_spin_us, kInitialAdaptiveSpinUs);
	uint64_t      seen_generation  = 0;
	for (;;) {
		auto has_work = [&] {
			return m_generation.load(std::memory_order_acquire) != seen_generation ||
			       m_pipe_claim_idx.load(std::memory_order_acquire) <
			           m_pipe_produce_idx.load(std::memory_order_acquire);
		};
		bool got_work = has_work();
		if (!got_work && max_spin_us > 0 && Common::Thread::ShouldGpuPoolSpin()) {
			const bool    pipe_active = m_pipe_active.load(std::memory_order_acquire);
			const int64_t budget_us =
			    pipe_active ? adaptive_spin_us
			                : std::min<int64_t>(adaptive_spin_us, kIdleGraceSpinCapUs);
			if (budget_us > 0) {
				const auto spin_start = std::chrono::steady_clock::now();
				const auto budget_ns  = std::chrono::microseconds(budget_us);
				for (;;) {
					for (int spin = 0; spin < 64; ++spin) {
						if (m_stopping.load(std::memory_order_acquire) || stop.stop_requested()) {
							return;
						}
						if (has_work()) {
							got_work = true;
							break;
						}
						CpuPause();
					}
					const auto elapsed = std::chrono::steady_clock::now() - spin_start;
					if (got_work || elapsed >= budget_ns) {
						const auto elapsed_ns =
						    std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
						if (elapsed_ns > 0) {
							Common::Thread::RecordGpuPoolSpinNs(static_cast<uint64_t>(elapsed_ns));
						}
						break;
					}
				}
				if (got_work) {
					adaptive_spin_us = std::min<int64_t>(max_spin_us, adaptive_spin_us + 8);
				} else {
					adaptive_spin_us = std::max<int64_t>(kMinAdaptiveSpinUs, adaptive_spin_us / 2);
				}
			}
		}

		if (!got_work) {
			std::unique_lock lock(m_mutex);
			m_sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
			m_cv.wait(lock, [this, &stop, &has_work] {
				return m_stopping.load(std::memory_order_acquire) || stop.stop_requested() ||
				       has_work();
			});
			m_sleeping_workers.fetch_sub(1, std::memory_order_relaxed);
		}

		if (m_stopping.load(std::memory_order_acquire) || stop.stop_requested()) {
			return;
		}

		if (m_pipe_claim_idx.load(std::memory_order_acquire) <
		    m_pipe_produce_idx.load(std::memory_order_acquire)) {
			m_pipe_in_flight.fetch_add(1, std::memory_order_acq_rel);
			for (;;) {
				uint64_t idx = m_pipe_claim_idx.load(std::memory_order_acquire);
				if (idx >= m_pipe_produce_idx.load(std::memory_order_acquire)) {
					break;
				}
				if (m_pipe_claim_idx.compare_exchange_weak(idx, idx + 1, std::memory_order_acq_rel,
				                                           std::memory_order_acquire)) {
					m_pipe_fn(m_pipe_ctx, worker_idx, idx & (m_pipe_ring_size - 1));
				}
			}
			m_pipe_in_flight.fetch_sub(1, std::memory_order_release);
		}

		if (m_generation.load(std::memory_order_acquire) != seen_generation) {
			seen_generation = m_generation.load(std::memory_order_acquire);
			DrainWork(worker_idx);
			m_active_workers.fetch_sub(1, std::memory_order_release);
		}
	}
}

void DrawPrepWorkerPool::Dispatch(size_t count, TaskFn fn, void* ctx) {
	m_task_fn  = fn;
	m_task_ctx = ctx;
	m_count    = count;
	m_next_index.store(0, std::memory_order_relaxed);
	m_active_workers.store(m_workers.size(), std::memory_order_release);

	m_generation.fetch_add(1, std::memory_order_seq_cst);
	if (m_sleeping_workers.load(std::memory_order_seq_cst) != 0) {
		{
			std::lock_guard lock(m_mutex);
		}
		m_cv.notify_all();
	}

	DrainWork(m_workers.size());

	while (m_active_workers.load(std::memory_order_acquire) != 0) {
		if (m_has_fault_requests.load(std::memory_order_acquire)) {
			ServiceFaultRequests();
		} else {
			CpuPause();
		}
	}
	ServiceFaultRequests();
}

} // namespace Libs::Graphics
