#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREPPOOL_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREPPOOL_H_

#include "common/uniqueFunction.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace Libs::Graphics {

// Persistent worker pool for read-only draw preparation, sized and scheduled via CoreScheduler.
class DrawPrepWorkerPool {
public:
	DrawPrepWorkerPool();
	~DrawPrepWorkerPool();

	DrawPrepWorkerPool(const DrawPrepWorkerPool&)            = delete;
	DrawPrepWorkerPool& operator=(const DrawPrepWorkerPool&) = delete;

	[[nodiscard]] size_t WorkerCount() const noexcept { return m_workers.size(); }

	[[nodiscard]] static bool IsWorkerThread() noexcept;
	static bool               TryRunOnGpuThread(Common::UniqueFunction<void>&& fn);

	using PipelineItemFn = void (*)(void* ctx, size_t worker_idx, size_t slot_idx);
	void ConfigurePipeline(size_t ring_size, PipelineItemFn fn, void* ctx);
	void PublishPipelineItem(uint64_t new_produce_idx);
	bool TryClaimPipelineItem(uint64_t expected_idx);
	bool TryClaimAnyPipelineItem(uint64_t& claimed_idx);
	void WaitPipelineIdle();
	void PollFaultRequests();

	// Invokes `fn(worker_idx, item_idx)` for `item_idx` in [0, count).
	// Calling thread participates with `worker_idx == WorkerCount()`.
	template <typename Fn>
	void ParallelFor(size_t count, Fn&& fn) {
		if (m_workers.empty() || count < 8) {
			for (size_t i = 0; i < count; ++i) {
				fn(0, i);
			}
			return;
		}
		auto invoker = +[](void* ctx, size_t worker_idx, size_t item_idx) {
			(*static_cast<Fn*>(ctx))(worker_idx, item_idx);
		};
		Dispatch(count, invoker, &fn);
	}

private:
	using TaskFn = void (*)(void* ctx, size_t worker_idx, size_t item_idx);

	void WorkerLoop(std::stop_token stop, size_t worker_idx);
	void Dispatch(size_t count, TaskFn fn, void* ctx);
	void DrainWork(size_t worker_idx);
	void ServiceFaultRequests();

	struct FaultRequest {
		Common::UniqueFunction<void> fn;
		std::mutex                   mutex;
		std::condition_variable      cv;
		bool                         done = false;
	};

	std::vector<std::jthread> m_workers;
	std::mutex                m_mutex;
	std::condition_variable   m_cv;
	std::atomic<uint64_t>     m_generation {0};
	std::atomic<bool>         m_stopping {false};
	std::atomic<size_t>       m_sleeping_workers {0};

	TaskFn              m_task_fn  = nullptr;
	void*               m_task_ctx = nullptr;
	size_t              m_count    = 0;
	std::atomic<size_t> m_next_index {0};
	std::atomic<size_t> m_active_workers {0};

	PipelineItemFn        m_pipe_fn        = nullptr;
	void*                 m_pipe_ctx       = nullptr;
	size_t                m_pipe_ring_size = 0;
	std::atomic<uint64_t> m_pipe_produce_idx {0};
	std::atomic<uint64_t> m_pipe_claim_idx {0};
	std::atomic<size_t>   m_pipe_in_flight {0};
	std::atomic<bool>     m_pipe_active {false};

	std::mutex                 m_fault_mutex;
	std::condition_variable    m_fault_cv;
	std::deque<FaultRequest*>  m_fault_queue;
	std::atomic<bool>          m_has_fault_requests {false};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREPPOOL_H_
