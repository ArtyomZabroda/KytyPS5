#include "graphics/host_gpu/renderer/commandScheduler.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>

#if defined(__linux__)
#include <pthread.h>
#endif

namespace Libs::Graphics {

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;

namespace {

const bool g_sched_wait_stats_enabled = [] {
	const char* env = std::getenv("KYTY_GPU_WAIT_STATS");
	return env != nullptr && std::strcmp(env, "0") != 0;
}();

struct SchedWaitStats {
	std::mutex                            mutex;
	std::chrono::steady_clock::time_point window_start = std::chrono::steady_clock::now();
	uint64_t                              master_wait_n = 0, master_wait_ns = 0, master_wait_max_ns = 0;
	uint64_t                              drain_record_n = 0, drain_record_ns = 0, drain_record_max_ns = 0;
	uint64_t                              acquire_chunk_n = 0, acquire_chunk_ns = 0, acquire_chunk_max_ns = 0;
	uint64_t                              prio_wait_n = 0, prio_wait_ns = 0, prio_wait_max_ns = 0;
};

SchedWaitStats g_sched_wait_stats;

void RecordSchedWait(uint64_t SchedWaitStats::*count_ptr, uint64_t SchedWaitStats::*ns_ptr,
                     uint64_t SchedWaitStats::*max_ptr, std::chrono::steady_clock::time_point t0) {
	const auto ns = static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
	        .count());
	std::lock_guard lock(g_sched_wait_stats.mutex);
	++(g_sched_wait_stats.*count_ptr);
	g_sched_wait_stats.*ns_ptr += ns;
	if (ns > g_sched_wait_stats.*max_ptr) {
		g_sched_wait_stats.*max_ptr = ns;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - g_sched_wait_stats.window_start < std::chrono::seconds(5)) {
		return;
	}
	const double secs = std::chrono::duration<double>(now - g_sched_wait_stats.window_start).count();
	std::fprintf(
	    stderr,
	    "[GpuWaitStats:Scheduler] window=%.1fs master_wait{n=%" PRIu64 " total=%.2fms max=%.2fms}"
	    " drain_record{n=%" PRIu64 " total=%.2fms max=%.2fms}"
	    " acquire_chunk{n=%" PRIu64 " total=%.2fms max=%.2fms}"
	    " prio_wait{n=%" PRIu64 " total=%.2fms max=%.2fms}\n",
	    secs, g_sched_wait_stats.master_wait_n,
	    static_cast<double>(g_sched_wait_stats.master_wait_ns) / 1e6,
	    static_cast<double>(g_sched_wait_stats.master_wait_max_ns) / 1e6,
	    g_sched_wait_stats.drain_record_n,
	    static_cast<double>(g_sched_wait_stats.drain_record_ns) / 1e6,
	    static_cast<double>(g_sched_wait_stats.drain_record_max_ns) / 1e6,
	    g_sched_wait_stats.acquire_chunk_n,
	    static_cast<double>(g_sched_wait_stats.acquire_chunk_ns) / 1e6,
	    static_cast<double>(g_sched_wait_stats.acquire_chunk_max_ns) / 1e6,
	    g_sched_wait_stats.prio_wait_n,
	    static_cast<double>(g_sched_wait_stats.prio_wait_ns) / 1e6,
	    static_cast<double>(g_sched_wait_stats.prio_wait_max_ns) / 1e6);
	std::fflush(stderr);
	g_sched_wait_stats.window_start         = now;
	g_sched_wait_stats.master_wait_n        = 0;
	g_sched_wait_stats.master_wait_ns       = 0;
	g_sched_wait_stats.master_wait_max_ns   = 0;
	g_sched_wait_stats.drain_record_n       = 0;
	g_sched_wait_stats.drain_record_ns      = 0;
	g_sched_wait_stats.drain_record_max_ns  = 0;
	g_sched_wait_stats.acquire_chunk_n      = 0;
	g_sched_wait_stats.acquire_chunk_ns     = 0;
	g_sched_wait_stats.acquire_chunk_max_ns = 0;
	g_sched_wait_stats.prio_wait_n          = 0;
	g_sched_wait_stats.prio_wait_ns         = 0;
	g_sched_wait_stats.prio_wait_max_ns     = 0;
}

} // namespace

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master)
    : m_graphics(graphics), m_master(master) {
	EXIT_IF(graphics.queue_family == static_cast<uint32_t>(-1));
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = graphics.queue_family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = graphics.device.createCommandPool(&create, nullptr, &m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
}

size_t CommandScheduler::CommandPool::Grow() {
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit(uint64_t tick) {
	auto       gpu_tick = m_master.KnownGpuTick();
	const auto search   = [this, &gpu_tick, tick](size_t begin, size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index]) {
				m_ticks[index] = tick;
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow();
		m_ticks[*found] = tick;
	}

	m_hint = (*found + 1) % m_ticks.size();
	return m_buffers[*found];
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics,
                                   bool async_record)
    : m_master(graphics), m_context(context), m_graphics(graphics),
      m_command_pool(graphics, m_master), m_command(*this),
      m_priority_thread([this](std::stop_token stop) { PriorityOperationsThread(stop); }),
      m_async_record(async_record) {
	if (m_async_record) {
		constexpr size_t InitialChunks = 4;
		m_free_chunks.reserve(InitialChunks);
		for (size_t i = 0; i < InitialChunks; ++i) {
			auto chunk      = std::make_unique<RecordChunk>();
			chunk->data     = std::make_unique<std::byte[]>(RecordChunk::DefaultSize);
			chunk->capacity = RecordChunk::DefaultSize;
			m_free_chunks.push_back(std::move(chunk));
		}
		m_allocated_chunks = InitialChunks;
		m_write_chunk      = AcquireChunk(RecordChunk::DefaultSize);
		const char* env    = std::getenv("KYTY_HOST_COPY_THREAD");
		if (env == nullptr || env[0] != '0') {
			m_host_copies = std::make_unique<HostCopyQueue>();
		}
		m_record_thread = std::jthread([this](std::stop_token stop) { RecordThread(stop); });
	}
}

CommandScheduler::~CommandScheduler() {
	Shutdown();
}

void CommandScheduler::Shutdown() {
	{
		std::unique_lock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			// A priority callback cannot join its own runner, while a normal callback can be
			// executing inside the shutdown owner's final PopPendingOperations. The owning
			// thread will finish shutdown after this callback returns.
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			m_operation_available.wait(
			    lock, [this] { return m_operation_state == OperationState::Closed; });
			return;
		}
		m_operation_state = OperationState::Draining;
	}
	if (!m_command.IsInvalid()) {
		Submit();
	}
	DrainRecordThread();
	if (m_async_record) {
		{
			std::lock_guard lock(m_record_mutex);
			m_record_thread.request_stop();
		}
		m_record_cv.notify_all();
		if (m_record_thread.joinable()) {
			m_record_thread.join();
		}
	}
	m_host_copies.reset();
	m_master.Wait(CurrentTick() - 1);
	PopPendingOperations();
	DrainPriorityOperations();
	m_priority_thread.request_stop();
	m_operation_available.notify_all();
	if (m_priority_thread.joinable()) {
		m_priority_thread.join();
	}
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(!m_pending_operations.empty() || !m_priority_operations.empty() ||
		        m_priority_active_tick != 0);
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
}

void CommandScheduler::Begin(HW::Context& registers, HW::UserConfig& user_config,
                             HW::Shader& shaders) {
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	m_command.Bind(registers, user_config, shaders);

	if (m_command.IsInvalid()) {
		BeginNext();
	}
}

void CommandScheduler::Flush() {
	SubmitInfo submit;
	Flush(submit);
}

void CommandScheduler::Flush(SubmitInfo& submit) {
	Submit(submit);
	BeginNext();
}

void CommandScheduler::Finish() {
	CheckActive();
	if (!m_command.IsInvalid()) {
		Submit();
	}
	DrainRecordThread();
	if (g_sched_wait_stats_enabled) {
		const auto t0 = std::chrono::steady_clock::now();
		m_master.Wait(CurrentTick() - 1);
		RecordSchedWait(&SchedWaitStats::master_wait_n, &SchedWaitStats::master_wait_ns,
		                &SchedWaitStats::master_wait_max_ns, t0);
	} else {
		m_master.Wait(CurrentTick() - 1);
	}
	BeginNext();
	PopPendingOperations();
}

void CommandScheduler::Wait(uint64_t tick) {
	EXIT_IF(tick > CurrentTick());
	if (tick == CurrentTick()) {
		CheckActive();
		// A stream-buffer wrap can wait while a draw is being prepared through a reference to
		// Current(). The wrapper stays stable while its pooled Vulkan buffer is retired. Deferred
		// resources are released only at the next GPU operation boundary.
		const auto submitted_tick = Submit();
		EXIT_IF(submitted_tick != tick);
		DrainRecordThread();
		if (g_sched_wait_stats_enabled) {
			const auto t0 = std::chrono::steady_clock::now();
			m_master.Wait(tick);
			RecordSchedWait(&SchedWaitStats::master_wait_n, &SchedWaitStats::master_wait_ns,
			                &SchedWaitStats::master_wait_max_ns, t0);
		} else {
			m_master.Wait(tick);
		}
		BeginNext();
	} else {
		if (m_async_record && tick > m_submitted_tick.load(std::memory_order_acquire)) {
			DrainRecordThread();
		}
		if (g_sched_wait_stats_enabled) {
			const auto t0 = std::chrono::steady_clock::now();
			m_master.Wait(tick);
			RecordSchedWait(&SchedWaitStats::master_wait_n, &SchedWaitStats::master_wait_ns,
			                &SchedWaitStats::master_wait_max_ns, t0);
		} else {
			m_master.Wait(tick);
		}
	}
}

void CommandScheduler::PopPendingOperations() {
	for (;;) {
		PendingOperation operation;
		{
			std::lock_guard lock(m_operation_mutex);
			if (m_pending_operations.empty() || !IsFree(m_pending_operations.front().tick)) {
				return;
			}
			operation = std::move(m_pending_operations.front());
			m_pending_operations.pop();
		}
		WaitPriorityOperations(operation.tick);
		RunOperation(std::move(operation.callback));
	}
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), false);
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation,
                                              std::optional<GuestRange> range) {
	QueueOperation(std::move(operation), true, range);
}

void CommandScheduler::QueueOperation(Common::UniqueFunction<void>&& operation, bool priority,
                                      std::optional<GuestRange> affected_range) {
	CheckActive();
	EXIT_IF(!operation);
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		PendingOperation pending {std::move(operation), CurrentTick(), affected_range};
		if (priority) {
			m_priority_operations.push_back(std::move(pending));
		} else {
			m_pending_operations.push(std::move(pending));
		}
		lock.unlock();
		if (priority) {
			m_operation_available.notify_one();
		}
		return;
	}
	if (g_deferred_callback_scheduler != this) {
		m_operation_available.wait(lock,
		                           [this] { return m_operation_state == OperationState::Closed; });
	}
	lock.unlock();
	operation();
}

bool CommandScheduler::HasPendingPriorityOperations(std::optional<GuestRange> range) {
	return PendingPriorityOperationTick(range) != 0;
}

uint64_t CommandScheduler::PendingPriorityOperationTick(std::optional<GuestRange> range) {
	std::lock_guard lock(m_operation_mutex);
	if (!range) {
		uint64_t max_tick = m_priority_active_tick;
		for (const auto& operation: m_priority_operations) {
			max_tick = std::max(max_tick, operation.tick);
		}
		return max_tick;
	}
	if (range->size == 0) {
		return 0;
	}
	const auto overlaps = [&range](const std::optional<GuestRange>& affected) {
		if (!affected.has_value()) {
			return true;
		}
		return affected->size != 0 && affected->address < range->End() &&
		       range->address < affected->End();
	};
	uint64_t max_tick =
	    (m_priority_active_tick != 0 && overlaps(m_priority_active_range)) ? m_priority_active_tick : 0;
	for (const auto& operation: m_priority_operations) {
		if (overlaps(operation.affected_range)) {
			max_tick = std::max(max_tick, operation.tick);
		}
	}
	return max_tick;
}

void CommandScheduler::PriorityOperationsThread(std::stop_token stop) {
	Common::Thread::ScopedHostThreadRole role(Common::Thread::HostThreadRole::GpuWorker);
	while (!stop.stop_requested()) {
		PendingOperation operation;
		{
			std::unique_lock lock(m_operation_mutex);
			m_operation_available.wait(lock, [this, &stop] {
				return stop.stop_requested() || !m_priority_operations.empty();
			});
			if (stop.stop_requested()) {
				return;
			}
			operation = std::move(m_priority_operations.front());
			m_priority_operations.pop_front();
			m_priority_active_tick = operation.tick;
			m_priority_active_range = operation.affected_range;
		}
		m_master.Wait(operation.tick);
		if (!stop.stop_requested()) {
			RunOperation(std::move(operation.callback));
		}
		{
			std::lock_guard lock(m_operation_mutex);
			m_priority_active_tick = 0;
			m_priority_active_range.reset();
		}
		m_operation_available.notify_all();
	}
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(
	    lock, [this] { return m_priority_operations.empty() && m_priority_active_tick == 0; });
}

void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	auto             pred = [this, tick] {
        const bool active_before_or_at =
            m_priority_active_tick != 0 && m_priority_active_tick <= tick;
        const bool queued_before_or_at =
            !m_priority_operations.empty() && m_priority_operations.front().tick <= tick;
        return !active_before_or_at && !queued_before_or_at;
	};
	if (g_sched_wait_stats_enabled && !pred()) {
		const auto t0 = std::chrono::steady_clock::now();
		m_operation_available.wait(lock, pred);
		RecordSchedWait(&SchedWaitStats::prio_wait_n, &SchedWaitStats::prio_wait_ns,
		                &SchedWaitStats::prio_wait_max_ns, t0);
	} else {
		m_operation_available.wait(lock, pred);
	}
}

void CommandScheduler::RunOperation(Common::UniqueFunction<void>&& operation) {
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFree(tick);
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

CommandBuffer& CommandScheduler::Current() {
	EXIT_IF(m_command.IsInvalid());
	return m_command;
}

CommandBuffer& CommandScheduler::BeginCommand() {
	EXIT_IF(!m_command.IsInvalid());
	m_command.m_active                  = true;
	m_command.m_rendering               = false;
	m_command.m_bound_graphics_pipeline = nullptr;
	m_command.m_bound_index_buffer      = nullptr;
	m_dynamic_state.Invalidate();

	const uint64_t tick = CurrentTick();
	if (m_async_record) {
		auto* payload = AllocRecord(RecordOp::BeginCommandBuffer, sizeof(tick));
		std::memcpy(payload, &tick, sizeof(tick));
	} else {
		m_command.m_buffer = m_command_pool.Commit(tick);
		m_command.Begin();
	}
	return m_command;
}

void CommandScheduler::SubmitDirect(SubmitInfo submit, uint64_t tick) {
	m_command.End();
	const auto buffer   = m_command.m_buffer;
	auto&      graphics = m_graphics;
	EXIT_IF(graphics.queue == nullptr);

	vk::Result result;
	{
		Common::LockGuard lock(graphics.queue_mutex);
		submit.AddSignal(m_master.Handle(), tick);

		vk::TimelineSemaphoreSubmitInfo timeline_info {};
		timeline_info.waitSemaphoreValueCount   = submit.num_wait_semaphores;
		timeline_info.pWaitSemaphoreValues      = submit.wait_ticks.data();
		timeline_info.signalSemaphoreValueCount = submit.num_signal_semaphores;
		timeline_info.pSignalSemaphoreValues    = submit.signal_ticks.data();

		vk::SubmitInfo submit_info {};
		submit_info.pNext                = &timeline_info;
		submit_info.waitSemaphoreCount   = submit.num_wait_semaphores;
		submit_info.pWaitSemaphores      = submit.wait_semaphores.data();
		submit_info.pWaitDstStageMask    = submit.wait_stages.data();
		submit_info.commandBufferCount   = 1;
		submit_info.pCommandBuffers      = &buffer;
		submit_info.signalSemaphoreCount = submit.num_signal_semaphores;
		submit_info.pSignalSemaphores    = submit.signal_semaphores.data();

		result = graphics.queue.submit(1, &submit_info, nullptr);
	}

	if (result != vk::Result::eSuccess) {
		EXIT("vkQueueSubmit failed: %s, tick=%" PRIu64 "\n", vk::to_string(result).c_str(), tick);
	}

	m_command.m_buffer = nullptr;
	m_submitted_tick.store(tick, std::memory_order_release);
}

uint64_t CommandScheduler::Submit(SubmitInfo submit) {
	EXIT_IF(m_command.IsInvalid());

	m_command.EndRendering();
	const uint64_t tick = m_master.NextTick();
	m_command.m_active  = false;
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);

	const uint64_t host_copy_seq = m_host_copies ? m_host_copies->Flush() : 0;
	if (m_async_record) {
		struct SubmitPayload {
			uint64_t   tick;
			uint64_t   host_copy_seq;
			SubmitInfo submit;
		};
		auto* payload = AllocRecord(RecordOp::SubmitCommandBuffer, sizeof(SubmitPayload));
		const SubmitPayload data {tick, host_copy_seq, submit};
		std::memcpy(payload, &data, sizeof(data));
		FlushRecordChunk(true);
		if (submit.num_wait_semaphores > 0 || submit.num_signal_semaphores > 0) {
			DrainRecordThread();
		}
	} else {
		if (m_host_copies && host_copy_seq != 0) {
			m_host_copies->WaitFor(host_copy_seq);
		}
		SubmitDirect(submit, tick);
	}
	return tick;
}

void CommandScheduler::BeginNext() {
	CheckActive();
	BeginCommand();
}

std::unique_ptr<CommandScheduler::RecordChunk> CommandScheduler::AcquireChunk(size_t min_capacity) {
	if (min_capacity > RecordChunk::DefaultSize) {
		auto chunk      = std::make_unique<RecordChunk>();
		chunk->data     = std::make_unique<std::byte[]>(min_capacity);
		chunk->capacity = min_capacity;
		return chunk;
	}
	std::unique_lock lock(m_record_mutex);
	for (;;) {
		if (!m_free_chunks.empty()) {
			auto chunk = std::move(m_free_chunks.back());
			m_free_chunks.pop_back();
			chunk->used = 0;
			return chunk;
		}
		if (m_allocated_chunks < RecordChunk::MaxNormalChunks) {
			++m_allocated_chunks;
			lock.unlock();
			auto chunk      = std::make_unique<RecordChunk>();
			chunk->data     = std::make_unique<std::byte[]>(RecordChunk::DefaultSize);
			chunk->capacity = RecordChunk::DefaultSize;
			return chunk;
		}
		++m_record_waiters;
		if (g_sched_wait_stats_enabled) {
			const auto t0 = std::chrono::steady_clock::now();
			m_record_cv.wait(lock, [this] { return !m_free_chunks.empty(); });
			RecordSchedWait(&SchedWaitStats::acquire_chunk_n, &SchedWaitStats::acquire_chunk_ns,
			                &SchedWaitStats::acquire_chunk_max_ns, t0);
		} else {
			m_record_cv.wait(lock, [this] { return !m_free_chunks.empty(); });
		}
		--m_record_waiters;
	}
}

void CommandScheduler::FlushRecordChunk(bool force) {
	if (!m_async_record || !m_write_chunk || m_write_chunk->used == 0) {
		return;
	}
	if (!force && m_write_chunk->used < RecordChunk::AutoFlushBytes) {
		return;
	}
	auto chunk = std::move(m_write_chunk);
	bool should_notify = false;
	{
		std::lock_guard lock(m_record_mutex);
		m_record_queue.push_back(std::move(chunk));
		should_notify = m_record_sleeping;
	}
	if (should_notify) {
		m_record_cv.notify_one();
	}
}

void CommandScheduler::FlushRecordChunkIfLarge() {
	FlushRecordChunk(false);
}

void CommandScheduler::DrainRecordThread() {
	if (!m_async_record) {
		return;
	}
	FlushRecordChunk(true);
	std::unique_lock lock(m_record_mutex);
	if (m_record_queue.empty() && !m_record_busy) {
		return;
	}
	++m_record_waiters;
	if (g_sched_wait_stats_enabled) {
		const auto t0 = std::chrono::steady_clock::now();
		m_record_cv.wait(lock, [this] { return m_record_queue.empty() && !m_record_busy; });
		RecordSchedWait(&SchedWaitStats::drain_record_n, &SchedWaitStats::drain_record_ns,
		                &SchedWaitStats::drain_record_max_ns, t0);
	} else {
		m_record_cv.wait(lock, [this] { return m_record_queue.empty() && !m_record_busy; });
	}
	--m_record_waiters;
}

std::byte* CommandScheduler::AllocRecord(RecordOp op, size_t payload_bytes) {
	const size_t total = Common::AlignUp(sizeof(RecordHeader) + payload_bytes, 8);
	if (total > RecordChunk::DefaultSize) {
		FlushRecordChunk(true);
		m_write_chunk = AcquireChunk(total);
	} else if (!m_write_chunk || m_write_chunk->used + total > m_write_chunk->capacity) {
		FlushRecordChunk(true);
		m_write_chunk = AcquireChunk(RecordChunk::DefaultSize);
	}
	std::byte* ptr = m_write_chunk->data.get() + m_write_chunk->used;
	m_write_chunk->used += total;
	const RecordHeader hdr {op, 0, 0, static_cast<uint32_t>(total)};
	std::memcpy(ptr, &hdr, sizeof(hdr));
	return ptr + sizeof(RecordHeader);
}

void CommandScheduler::RecordThread(std::stop_token stop) {
	KYTY_PROFILER_THREAD("Thread_VkRecord");
#if defined(__linux__)
	pthread_setname_np(pthread_self(), "Thread_VkRecord");
#endif
	Common::Thread::ScopedHostThreadRole role(Common::Thread::HostThreadRole::GpuWorker);
	for (;;) {
		std::unique_ptr<RecordChunk> chunk;
		{
			std::unique_lock lock(m_record_mutex);
			if (m_record_queue.empty() && !stop.stop_requested()) {
				m_record_sleeping = true;
				m_record_cv.wait(lock, [this, &stop] {
					return !m_record_queue.empty() || stop.stop_requested();
				});
				m_record_sleeping = false;
			}
			if (m_record_queue.empty()) {
				return;
			}
			chunk = std::move(m_record_queue.front());
			m_record_queue.pop_front();
			m_record_busy = true;
		}

		ReplayChunk(*chunk);

		bool should_notify = false;
		{
			std::lock_guard lock(m_record_mutex);
			if (chunk->capacity == RecordChunk::DefaultSize) {
				chunk->used = 0;
				m_free_chunks.push_back(std::move(chunk));
			}
			m_record_busy = false;
			should_notify = m_record_waiters > 0;
		}
		if (should_notify) {
			m_record_cv.notify_all();
		}
	}
}

namespace {

template <typename T>
T ReadPod(const std::byte*& ptr) {
	T value;
	std::memcpy(&value, ptr, sizeof(T));
	ptr += Common::AlignUp(sizeof(T), 8);
	return value;
}

template <typename T>
std::span<const T> ReadSpan(const std::byte*& ptr, uint32_t count) {
	if (count == 0) {
		return {};
	}
	const auto* data = reinterpret_cast<const T*>(ptr);
	ptr += Common::AlignUp(sizeof(T) * count, 8);
	return {data, count};
}

} // namespace

void CommandScheduler::ReplayChunk(const RecordChunk& chunk) {
	std::vector<vk::WriteDescriptorSet> scratch_writes;
	size_t                              offset = 0;
	while (offset < chunk.used) {
		const std::byte* base = chunk.data.get() + offset;
		RecordHeader     hdr {};
		std::memcpy(&hdr, base, sizeof(hdr));
		const std::byte* ptr = base + sizeof(RecordHeader);

		switch (hdr.op) {
			case RecordOp::BeginCommandBuffer: {
				const auto tick    = ReadPod<uint64_t>(ptr);
				m_command.m_buffer = m_command_pool.Commit(tick);
				m_command.Begin();
				break;
			}
			case RecordOp::SubmitCommandBuffer: {
				struct SubmitPayload {
					uint64_t   tick;
					uint64_t   host_copy_seq;
					SubmitInfo submit;
				};
				const auto payload = ReadPod<SubmitPayload>(ptr);
				if (m_host_copies && payload.host_copy_seq != 0) {
					m_host_copies->WaitFor(payload.host_copy_seq);
				}
				SubmitDirect(payload.submit, payload.tick);
				break;
			}
			case RecordOp::BeginRendering: {
				const auto state = ReadPod<RenderState>(ptr);
				m_command.BeginRenderingDirect(state);
				break;
			}
			case RecordOp::EndRendering: {
				m_command.EndRenderingDirect();
				break;
			}
			case RecordOp::BindPipeline: {
				struct Payload {
					vk::PipelineBindPoint bind_point;
					vk::Pipeline          pipeline;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.bindPipeline(p.bind_point, p.pipeline);
				break;
			}
			case RecordOp::BindVertexBuffers2: {
				struct Payload {
					uint32_t first_binding;
					uint32_t binding_count;
				};
				const auto p       = ReadPod<Payload>(ptr);
				const auto buffers = ReadSpan<vk::Buffer>(ptr, p.binding_count);
				const auto offsets = ReadSpan<vk::DeviceSize>(ptr, p.binding_count);
				const auto sizes   = ReadSpan<vk::DeviceSize>(ptr, p.binding_count);
				m_command.m_buffer.bindVertexBuffers2(p.first_binding, p.binding_count,
				                                      buffers.data(), offsets.data(), sizes.data(),
				                                      nullptr);
				break;
			}
			case RecordOp::BindIndexBuffer: {
				struct Payload {
					vk::Buffer     buffer;
					vk::DeviceSize offset;
					vk::IndexType  type;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.bindIndexBuffer(p.buffer, p.offset, p.type);
				break;
			}
			case RecordOp::PushConstants: {
				struct Payload {
					vk::PipelineLayout   layout;
					vk::ShaderStageFlags stage_flags;
					uint32_t             offset;
					uint32_t             size;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.pushConstants(p.layout, p.stage_flags, p.offset, p.size, ptr);
				break;
			}
			case RecordOp::PushDescriptorSet:
			case RecordOp::UpdateAndBindDescriptorSet: {
				struct Payload {
					vk::PipelineBindPoint bind_point;
					vk::PipelineLayout    layout;
					uint32_t              set_index;
					vk::DescriptorSet     dst_set;
					uint32_t              write_count;
					uint32_t              buffer_count;
					uint32_t              image_count;
				};
				const auto p             = ReadPod<Payload>(ptr);
				const auto writes_src    = ReadSpan<vk::WriteDescriptorSet>(ptr, p.write_count);
				const auto buffer_infos  = ReadSpan<vk::DescriptorBufferInfo>(ptr, p.buffer_count);
				const auto image_infos   = ReadSpan<vk::DescriptorImageInfo>(ptr, p.image_count);
				scratch_writes.assign(writes_src.begin(), writes_src.end());
				size_t buf_cursor = 0;
				size_t img_cursor = 0;
				for (auto& w: scratch_writes) {
					if (hdr.op == RecordOp::UpdateAndBindDescriptorSet) {
						w.dstSet = p.dst_set;
					}
					if (w.pBufferInfo != nullptr) {
						w.pBufferInfo = buffer_infos.data() + buf_cursor;
						buf_cursor += w.descriptorCount;
					}
					if (w.pImageInfo != nullptr) {
						w.pImageInfo = image_infos.data() + img_cursor;
						img_cursor += w.descriptorCount;
					}
				}
				if (hdr.op == RecordOp::PushDescriptorSet) {
					m_command.m_buffer.pushDescriptorSetKHR(p.bind_point, p.layout, p.set_index,
					                                        p.write_count, scratch_writes.data());
				} else {
					m_graphics.device.updateDescriptorSets(p.write_count, scratch_writes.data(),
					                                       0, nullptr);
					m_command.m_buffer.bindDescriptorSets(p.bind_point, p.layout, p.set_index, 1,
					                                      &p.dst_set, 0, nullptr);
				}
				break;
			}
			case RecordOp::PushCompactDescriptors:
			case RecordOp::UpdateAndBindCompactDescriptors: {
				struct Payload {
					vk::PipelineBindPoint bind_point;
					vk::PipelineLayout    layout;
					uint32_t              set_index;
					vk::DescriptorSet     dst_set;
					uint32_t              write_count;
					uint32_t              buffer_count;
					uint32_t              image_count;
				};
				const auto p            = ReadPod<Payload>(ptr);
				const auto compact      = ReadSpan<CompactDescriptorWrite>(ptr, p.write_count);
				const auto buffer_infos = ReadSpan<vk::DescriptorBufferInfo>(ptr, p.buffer_count);
				const auto image_infos  = ReadSpan<vk::DescriptorImageInfo>(ptr, p.image_count);
				scratch_writes.resize(p.write_count);
				size_t buf_cursor = 0;
				size_t img_cursor = 0;
				for (uint32_t i = 0; i < p.write_count; ++i) {
					const auto& cw = compact[i];
					auto&       w  = scratch_writes[i];
					w              = vk::WriteDescriptorSet {};
					w.dstSet       = hdr.op == RecordOp::UpdateAndBindCompactDescriptors
					                     ? p.dst_set
					                     : vk::DescriptorSet {};
					w.dstBinding      = cw.dst_binding;
					w.descriptorCount = cw.descriptor_count;
					w.descriptorType  = static_cast<vk::DescriptorType>(cw.descriptor_type);
					if (cw.is_buffer != 0) {
						w.pBufferInfo = buffer_infos.data() + buf_cursor;
						buf_cursor += cw.descriptor_count;
					} else {
						w.pImageInfo = image_infos.data() + img_cursor;
						img_cursor += cw.descriptor_count;
					}
				}
				if (hdr.op == RecordOp::PushCompactDescriptors) {
					m_command.m_buffer.pushDescriptorSetKHR(p.bind_point, p.layout, p.set_index,
					                                        p.write_count, scratch_writes.data());
				} else {
					m_graphics.device.updateDescriptorSets(p.write_count, scratch_writes.data(),
					                                       0, nullptr);
					m_command.m_buffer.bindDescriptorSets(p.bind_point, p.layout, p.set_index, 1,
					                                      &p.dst_set, 0, nullptr);
				}
				break;
			}
			case RecordOp::BindDescriptorSets: {
				struct Payload {
					vk::PipelineBindPoint bind_point;
					vk::PipelineLayout    layout;
					uint32_t              first_set;
					vk::DescriptorSet     set;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.bindDescriptorSets(p.bind_point, p.layout, p.first_set, 1,
				                                      &p.set, 0, nullptr);
				break;
			}
			case RecordOp::Draw: {
				struct Payload {
					uint32_t vertex_count;
					uint32_t instance_count;
					uint32_t first_vertex;
					uint32_t first_instance;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.draw(p.vertex_count, p.instance_count, p.first_vertex,
				                        p.first_instance);
				break;
			}
			case RecordOp::DrawIndexed: {
				struct Payload {
					uint32_t index_count;
					uint32_t instance_count;
					uint32_t first_index;
					int32_t  vertex_offset;
					uint32_t first_instance;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.drawIndexed(p.index_count, p.instance_count, p.first_index,
				                               p.vertex_offset, p.first_instance);
				break;
			}
			case RecordOp::DrawIndirect: {
				struct Payload {
					vk::Buffer     buffer;
					vk::DeviceSize offset;
					uint32_t       draw_count;
					uint32_t       stride;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.drawIndirect(p.buffer, p.offset, p.draw_count, p.stride);
				break;
			}
			case RecordOp::DrawIndexedIndirect: {
				struct Payload {
					vk::Buffer     buffer;
					vk::DeviceSize offset;
					uint32_t       draw_count;
					uint32_t       stride;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.drawIndexedIndirect(p.buffer, p.offset, p.draw_count, p.stride);
				break;
			}
			case RecordOp::DrawMeshTasksEXT: {
				struct Payload {
					uint32_t x;
					uint32_t y;
					uint32_t z;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.drawMeshTasksEXT(p.x, p.y, p.z);
				break;
			}
			case RecordOp::Dispatch: {
				struct Payload {
					uint32_t x;
					uint32_t y;
					uint32_t z;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.dispatch(p.x, p.y, p.z);
				break;
			}
			case RecordOp::DispatchBase: {
				struct Payload {
					uint32_t bx;
					uint32_t by;
					uint32_t bz;
					uint32_t x;
					uint32_t y;
					uint32_t z;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.dispatchBase(p.bx, p.by, p.bz, p.x, p.y, p.z);
				break;
			}
			case RecordOp::DispatchIndirect: {
				struct Payload {
					vk::Buffer     buffer;
					vk::DeviceSize offset;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.dispatchIndirect(p.buffer, p.offset);
				break;
			}
			case RecordOp::CopyBuffer: {
				struct Payload {
					vk::Buffer src;
					vk::Buffer dst;
					uint32_t   count;
				};
				const auto p       = ReadPod<Payload>(ptr);
				const auto regions = ReadSpan<vk::BufferCopy>(ptr, p.count);
				m_command.m_buffer.copyBuffer(p.src, p.dst, p.count, regions.data());
				break;
			}
			case RecordOp::CopyBufferToImage: {
				struct Payload {
					vk::Buffer      src;
					vk::Image       dst;
					vk::ImageLayout layout;
					uint32_t        count;
				};
				const auto p       = ReadPod<Payload>(ptr);
				const auto regions = ReadSpan<vk::BufferImageCopy>(ptr, p.count);
				m_command.m_buffer.copyBufferToImage(p.src, p.dst, p.layout, p.count, regions.data());
				break;
			}
			case RecordOp::CopyImageToBuffer: {
				struct Payload {
					vk::Image       src;
					vk::ImageLayout layout;
					vk::Buffer      dst;
					uint32_t        count;
				};
				const auto p       = ReadPod<Payload>(ptr);
				const auto regions = ReadSpan<vk::BufferImageCopy>(ptr, p.count);
				m_command.m_buffer.copyImageToBuffer(p.src, p.layout, p.dst, p.count, regions.data());
				break;
			}
			case RecordOp::CopyImage: {
				struct Payload {
					vk::Image       src;
					vk::ImageLayout src_layout;
					vk::Image       dst;
					vk::ImageLayout dst_layout;
					uint32_t        count;
				};
				const auto p       = ReadPod<Payload>(ptr);
				const auto regions = ReadSpan<vk::ImageCopy>(ptr, p.count);
				m_command.m_buffer.copyImage(p.src, p.src_layout, p.dst, p.dst_layout, p.count,
				                             regions.data());
				break;
			}
			case RecordOp::FillBuffer: {
				struct Payload {
					vk::Buffer     dst;
					vk::DeviceSize offset;
					vk::DeviceSize size;
					uint32_t       data;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.fillBuffer(p.dst, p.offset, p.size, p.data);
				break;
			}
			case RecordOp::ClearColorImage: {
				struct Payload {
					vk::Image                 image;
					vk::ImageLayout           layout;
					VkClearColorValue         color;
					vk::ImageSubresourceRange range;
				};
				const auto                p = ReadPod<Payload>(ptr);
				const vk::ClearColorValue color(
				    std::array<float, 4> {p.color.float32[0], p.color.float32[1],
				                          p.color.float32[2], p.color.float32[3]});
				m_command.m_buffer.clearColorImage(p.image, p.layout, &color, 1, &p.range);
				break;
			}
			case RecordOp::ClearDepthStencilImage: {
				struct Payload {
					vk::Image                 image;
					vk::ImageLayout           layout;
					vk::ClearDepthStencilValue depth_stencil;
					vk::ImageSubresourceRange range;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.clearDepthStencilImage(p.image, p.layout, &p.depth_stencil, 1,
				                                          &p.range);
				break;
			}
			case RecordOp::BeginColorRendering: {
				struct Payload {
					vk::Rect2D            render_area;
					uint32_t              layer_count;
					vk::ImageView         image_view;
					vk::ImageLayout       image_layout;
					vk::AttachmentLoadOp  load_op;
					vk::AttachmentStoreOp store_op;
					VkClearValue          clear_value;
				};
				const auto           p = ReadPod<Payload>(ptr);
				const vk::ClearValue clear_value(vk::ClearColorValue(std::array<float, 4> {
				    p.clear_value.color.float32[0], p.clear_value.color.float32[1],
				    p.clear_value.color.float32[2], p.clear_value.color.float32[3]}));
				m_command.BeginColorRenderingDirect(p.render_area, p.layer_count, p.image_view,
				                                    p.image_layout, p.load_op, p.store_op,
				                                    clear_value);
				break;
			}
			case RecordOp::BeginConditionalRenderingEXT: {
				struct Payload {
					vk::Buffer     buffer;
					vk::DeviceSize offset;
				};
				const auto p = ReadPod<Payload>(ptr);
				const vk::ConditionalRenderingBeginInfoEXT info {.buffer = p.buffer,
				                                                .offset = p.offset};
				m_command.m_buffer.beginConditionalRenderingEXT(&info);
				break;
			}
			case RecordOp::EndConditionalRenderingEXT: {
				m_command.m_buffer.endConditionalRenderingEXT();
				break;
			}
			case RecordOp::ClearAttachments: {
				struct Payload {
					uint32_t attachment_count;
					uint32_t rect_count;
				};
				const auto p           = ReadPod<Payload>(ptr);
				const auto attachments = ReadSpan<VkClearAttachment>(ptr, p.attachment_count);
				const auto rects       = ReadSpan<vk::ClearRect>(ptr, p.rect_count);
				m_command.m_buffer.clearAttachments(
				    p.attachment_count,
				    reinterpret_cast<const vk::ClearAttachment*>(attachments.data()), p.rect_count,
				    rects.data());
				break;
			}
			case RecordOp::PipelineBarrier: {
				struct Payload {
					vk::PipelineStageFlags src_stage;
					vk::PipelineStageFlags dst_stage;
					vk::DependencyFlags    dep_flags;
					uint32_t               mem_count;
					uint32_t               buf_count;
					uint32_t               img_count;
				};
				const auto p   = ReadPod<Payload>(ptr);
				const auto mem = ReadSpan<vk::MemoryBarrier>(ptr, p.mem_count);
				const auto buf = ReadSpan<vk::BufferMemoryBarrier>(ptr, p.buf_count);
				const auto img = ReadSpan<vk::ImageMemoryBarrier>(ptr, p.img_count);
				m_command.m_buffer.pipelineBarrier(p.src_stage, p.dst_stage, p.dep_flags,
				                                   p.mem_count, mem.data(), p.buf_count, buf.data(),
				                                   p.img_count, img.data());
				break;
			}
			case RecordOp::PipelineBarrier2: {
				struct Payload {
					vk::DependencyFlags dep_flags;
					uint32_t            mem_count;
					uint32_t            buf_count;
					uint32_t            img_count;
				};
				const auto p   = ReadPod<Payload>(ptr);
				const auto mem = ReadSpan<vk::MemoryBarrier2>(ptr, p.mem_count);
				const auto buf = ReadSpan<vk::BufferMemoryBarrier2>(ptr, p.buf_count);
				const auto img = ReadSpan<vk::ImageMemoryBarrier2>(ptr, p.img_count);
				vk::DependencyInfo dep {};
				dep.dependencyFlags          = p.dep_flags;
				dep.memoryBarrierCount       = p.mem_count;
				dep.pMemoryBarriers          = mem.data();
				dep.bufferMemoryBarrierCount = p.buf_count;
				dep.pBufferMemoryBarriers    = buf.data();
				dep.imageMemoryBarrierCount  = p.img_count;
				dep.pImageMemoryBarriers     = img.data();
				m_command.m_buffer.pipelineBarrier2(dep);
				break;
			}
			case RecordOp::BeginQuery: {
				struct Payload {
					vk::QueryPool         pool;
					uint32_t              query;
					vk::QueryControlFlags flags;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.beginQuery(p.pool, p.query, p.flags);
				break;
			}
			case RecordOp::EndQuery: {
				struct Payload {
					vk::QueryPool pool;
					uint32_t      query;
				};
				const auto p = ReadPod<Payload>(ptr);
				m_command.m_buffer.endQuery(p.pool, p.query);
				break;
			}
			case RecordOp::CommitDynamicState: {
				auto state = ReadPod<DynamicState>(ptr);
				state.CommitDirect(m_graphics, m_command.m_buffer);
				break;
			}
		}

		offset += hdr.size;
	}
}

namespace {

template <typename T>
void WritePod(std::byte*& ptr, const T& value) {
	std::memcpy(ptr, &value, sizeof(T));
	ptr += Common::AlignUp(sizeof(T), 8);
}

template <typename T>
void WriteSpan(std::byte*& ptr, std::span<const T> span) {
	if (!span.empty()) {
		std::memcpy(ptr, span.data(), span.size_bytes());
		ptr += Common::AlignUp(span.size_bytes(), 8);
	}
}

} // namespace

bool CommandBuffer::IsAsyncRecording() const noexcept {
	return m_scheduler.IsAsyncRecording();
}

vk::CommandBuffer CommandBuffer::Handle() const {
	m_scheduler.DrainRecordThread();
	return m_buffer;
}

void CommandBuffer::FlushRecordChunkIfLarge() const {
	m_scheduler.FlushRecordChunkIfLarge();
}

void CommandBuffer::EmitBeginRendering(const RenderState& state) const {
	if (m_scheduler.IsAsyncRecording()) {
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::BeginRendering,
		                                    sizeof(RenderState));
		std::memcpy(ptr, &state, sizeof(RenderState));
	} else {
		BeginRenderingDirect(state);
	}
}

void CommandBuffer::EmitEndRendering() const {
	if (m_scheduler.IsAsyncRecording()) {
		(void)m_scheduler.AllocRecord(CommandScheduler::RecordOp::EndRendering, 0);
	} else {
		EndRenderingDirect();
	}
}

void CommandBuffer::EmitBindGraphicsPipeline(vk::Pipeline pipeline) const {
	BindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
}

void CommandBuffer::EmitBindIndexBuffer(vk::Buffer buffer, vk::DeviceSize offset,
                                        vk::IndexType type) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Buffer     buffer;
			vk::DeviceSize offset;
			vk::IndexType  type;
		};
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::BindIndexBuffer,
		                                      sizeof(Payload));
		Payload p {buffer, offset, type};
		WritePod(ptr, p);
	} else {
		m_buffer.bindIndexBuffer(buffer, offset, type);
	}
}

void CommandBuffer::BindPipeline(vk::PipelineBindPoint bind_point, vk::Pipeline pipeline) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::PipelineBindPoint bind_point;
			vk::Pipeline          pipeline;
		};
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::BindPipeline,
		                                      sizeof(Payload));
		Payload p {bind_point, pipeline};
		WritePod(ptr, p);
	} else {
		m_buffer.bindPipeline(bind_point, pipeline);
	}
}

void CommandBuffer::BindVertexBuffers2(uint32_t first_binding, uint32_t binding_count,
                                       const vk::Buffer* buffers, const vk::DeviceSize* offsets,
                                       const vk::DeviceSize* sizes) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			uint32_t first_binding;
			uint32_t binding_count;
		};
		const size_t bytes = Common::AlignUp(sizeof(Payload), 8) +
		                     Common::AlignUp(sizeof(vk::Buffer) * binding_count, 8) +
		                     Common::AlignUp(sizeof(vk::DeviceSize) * binding_count, 8) * 2;
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::BindVertexBuffers2, bytes);
		Payload p {first_binding, binding_count};
		WritePod(ptr, p);
		WriteSpan(ptr, std::span {buffers, binding_count});
		WriteSpan(ptr, std::span {offsets, binding_count});
		WriteSpan(ptr, std::span {sizes, binding_count});
	} else {
		m_buffer.bindVertexBuffers2(first_binding, binding_count, buffers, offsets, sizes, nullptr);
	}
}

void CommandBuffer::PushConstants(vk::PipelineLayout layout, vk::ShaderStageFlags stage_flags,
                                  uint32_t offset, uint32_t size, const void* values) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::PipelineLayout   layout;
			vk::ShaderStageFlags stage_flags;
			uint32_t             offset;
			uint32_t             size;
		};
		const size_t bytes = Common::AlignUp(sizeof(Payload), 8) + Common::AlignUp(size, 8);
		auto*        ptr   = m_scheduler.AllocRecord(CommandScheduler::RecordOp::PushConstants, bytes);
		Payload      p {layout, stage_flags, offset, size};
		WritePod(ptr, p);
		if (size > 0) {
			std::memcpy(ptr, values, size);
		}
	} else {
		m_buffer.pushConstants(layout, stage_flags, offset, size, values);
	}
}

void CommandBuffer::PushDescriptorSet(vk::PipelineBindPoint bind_point, vk::PipelineLayout layout,
                                      uint32_t                                set,
                                      std::span<const vk::WriteDescriptorSet> writes) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::PipelineBindPoint bind_point;
			vk::PipelineLayout    layout;
			uint32_t              set_index;
			vk::DescriptorSet     dst_set;
			uint32_t              write_count;
			uint32_t              buffer_count;
			uint32_t              image_count;
		};
		uint32_t buf_count = 0;
		uint32_t img_count = 0;
		for (const auto& w: writes) {
			EXIT_IF(w.pTexelBufferView != nullptr);
			if (w.pBufferInfo != nullptr) {
				buf_count += w.descriptorCount;
			}
			if (w.pImageInfo != nullptr) {
				img_count += w.descriptorCount;
			}
		}
		const size_t bytes = Common::AlignUp(sizeof(Payload), 8) +
		                     Common::AlignUp(writes.size_bytes(), 8) +
		                     Common::AlignUp(sizeof(vk::DescriptorBufferInfo) * buf_count, 8) +
		                     Common::AlignUp(sizeof(vk::DescriptorImageInfo) * img_count, 8);
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::PushDescriptorSet, bytes);
		Payload p {bind_point,
		           layout,
		           set,
		           nullptr,
		           static_cast<uint32_t>(writes.size()),
		           buf_count,
		           img_count};
		WritePod(ptr, p);
		WriteSpan(ptr, writes);
		auto* buf_dst = reinterpret_cast<vk::DescriptorBufferInfo*>(ptr);
		for (const auto& w: writes) {
			if (w.pBufferInfo != nullptr && w.descriptorCount > 0) {
				std::memcpy(buf_dst, w.pBufferInfo,
				            sizeof(vk::DescriptorBufferInfo) * w.descriptorCount);
				buf_dst += w.descriptorCount;
			}
		}
		ptr += Common::AlignUp(sizeof(vk::DescriptorBufferInfo) * buf_count, 8);
		auto* img_dst = reinterpret_cast<vk::DescriptorImageInfo*>(ptr);
		for (const auto& w: writes) {
			if (w.pImageInfo != nullptr && w.descriptorCount > 0) {
				std::memcpy(img_dst, w.pImageInfo,
				            sizeof(vk::DescriptorImageInfo) * w.descriptorCount);
				img_dst += w.descriptorCount;
			}
		}
	} else {
		m_buffer.pushDescriptorSetKHR(bind_point, layout, set,
		                              static_cast<uint32_t>(writes.size()), writes.data());
	}
}

CompactDescriptorSpan CommandBuffer::BeginCompactDescriptors(
    vk::PipelineBindPoint bind_point, vk::PipelineLayout layout, uint32_t set_index,
    vk::DescriptorSet dst_set, bool is_push, uint32_t write_count, uint32_t buffer_count,
    uint32_t image_count) const {
	struct Payload {
		vk::PipelineBindPoint bind_point;
		vk::PipelineLayout    layout;
		uint32_t              set_index;
		vk::DescriptorSet     dst_set;
		uint32_t              write_count;
		uint32_t              buffer_count;
		uint32_t              image_count;
	};
	const size_t bytes = Common::AlignUp(sizeof(Payload), 8) +
	                     Common::AlignUp(sizeof(CompactDescriptorWrite) * write_count, 8) +
	                     Common::AlignUp(sizeof(vk::DescriptorBufferInfo) * buffer_count, 8) +
	                     Common::AlignUp(sizeof(vk::DescriptorImageInfo) * image_count, 8);
	const auto op = is_push ? CommandScheduler::RecordOp::PushCompactDescriptors
	                        : CommandScheduler::RecordOp::UpdateAndBindCompactDescriptors;
	auto*      ptr = m_scheduler.AllocRecord(op, bytes);
	Payload    p {bind_point, layout, set_index, dst_set, write_count, buffer_count, image_count};
	WritePod(ptr, p);
	CompactDescriptorSpan span {};
	span.writes = reinterpret_cast<CompactDescriptorWrite*>(ptr);
	ptr += Common::AlignUp(sizeof(CompactDescriptorWrite) * write_count, 8);
	span.buffers = reinterpret_cast<vk::DescriptorBufferInfo*>(ptr);
	ptr += Common::AlignUp(sizeof(vk::DescriptorBufferInfo) * buffer_count, 8);
	span.images = reinterpret_cast<vk::DescriptorImageInfo*>(ptr);
	return span;
}

void CommandBuffer::UpdateAndBindDescriptorSet(
    vk::PipelineBindPoint bind_point, vk::PipelineLayout layout, uint32_t first_set,
    vk::DescriptorSet set, std::span<const vk::WriteDescriptorSet> writes) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::PipelineBindPoint bind_point;
			vk::PipelineLayout    layout;
			uint32_t              set_index;
			vk::DescriptorSet     dst_set;
			uint32_t              write_count;
			uint32_t              buffer_count;
			uint32_t              image_count;
		};
		uint32_t buf_count = 0;
		uint32_t img_count = 0;
		for (const auto& w: writes) {
			EXIT_IF(w.pTexelBufferView != nullptr);
			if (w.pBufferInfo != nullptr) {
				buf_count += w.descriptorCount;
			}
			if (w.pImageInfo != nullptr) {
				img_count += w.descriptorCount;
			}
		}
		const size_t bytes = Common::AlignUp(sizeof(Payload), 8) +
		                     Common::AlignUp(writes.size_bytes(), 8) +
		                     Common::AlignUp(sizeof(vk::DescriptorBufferInfo) * buf_count, 8) +
		                     Common::AlignUp(sizeof(vk::DescriptorImageInfo) * img_count, 8);
		auto* ptr =
		    m_scheduler.AllocRecord(CommandScheduler::RecordOp::UpdateAndBindDescriptorSet, bytes);
		Payload p {bind_point,
		           layout,
		           first_set,
		           set,
		           static_cast<uint32_t>(writes.size()),
		           buf_count,
		           img_count};
		WritePod(ptr, p);
		WriteSpan(ptr, writes);
		auto* buf_dst = reinterpret_cast<vk::DescriptorBufferInfo*>(ptr);
		for (const auto& w: writes) {
			if (w.pBufferInfo != nullptr && w.descriptorCount > 0) {
				std::memcpy(buf_dst, w.pBufferInfo,
				            sizeof(vk::DescriptorBufferInfo) * w.descriptorCount);
				buf_dst += w.descriptorCount;
			}
		}
		ptr += Common::AlignUp(sizeof(vk::DescriptorBufferInfo) * buf_count, 8);
		auto* img_dst = reinterpret_cast<vk::DescriptorImageInfo*>(ptr);
		for (const auto& w: writes) {
			if (w.pImageInfo != nullptr && w.descriptorCount > 0) {
				std::memcpy(img_dst, w.pImageInfo,
				            sizeof(vk::DescriptorImageInfo) * w.descriptorCount);
				img_dst += w.descriptorCount;
			}
		}
	} else {
		std::vector<vk::WriteDescriptorSet> patched(writes.begin(), writes.end());
		for (auto& w: patched) {
			w.dstSet = set;
		}
		m_graphics.device.updateDescriptorSets(static_cast<uint32_t>(patched.size()),
		                                       patched.data(), 0, nullptr);
		m_buffer.bindDescriptorSets(bind_point, layout, first_set, 1, &set, 0, nullptr);
	}
}

void CommandBuffer::BindDescriptorSets(vk::PipelineBindPoint bind_point, vk::PipelineLayout layout,
                                       uint32_t first_set, vk::DescriptorSet set) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::PipelineBindPoint bind_point;
			vk::PipelineLayout    layout;
			uint32_t              first_set;
			vk::DescriptorSet     set;
		};
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::BindDescriptorSets,
		                                    sizeof(Payload));
		Payload p {bind_point, layout, first_set, set};
		WritePod(ptr, p);
	} else {
		m_buffer.bindDescriptorSets(bind_point, layout, first_set, 1, &set, 0, nullptr);
	}
}

void CommandBuffer::Draw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                         uint32_t first_instance) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			uint32_t vertex_count;
			uint32_t instance_count;
			uint32_t first_vertex;
			uint32_t first_instance;
		};
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::Draw, sizeof(Payload));
		Payload p {vertex_count, instance_count, first_vertex, first_instance};
		WritePod(ptr, p);
	} else {
		m_buffer.draw(vertex_count, instance_count, first_vertex, first_instance);
	}
}

void CommandBuffer::DrawIndexed(uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                                int32_t vertex_offset, uint32_t first_instance) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			uint32_t index_count;
			uint32_t instance_count;
			uint32_t first_index;
			int32_t  vertex_offset;
			uint32_t first_instance;
		};
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::DrawIndexed, sizeof(Payload));
		Payload p {index_count, instance_count, first_index, vertex_offset, first_instance};
		WritePod(ptr, p);
	} else {
		m_buffer.drawIndexed(index_count, instance_count, first_index, vertex_offset,
		                     first_instance);
	}
}

void CommandBuffer::DrawIndirect(vk::Buffer buffer, vk::DeviceSize offset, uint32_t draw_count,
                                 uint32_t stride) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Buffer     buffer;
			vk::DeviceSize offset;
			uint32_t       draw_count;
			uint32_t       stride;
		};
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::DrawIndirect, sizeof(Payload));
		Payload p {buffer, offset, draw_count, stride};
		WritePod(ptr, p);
	} else {
		m_buffer.drawIndirect(buffer, offset, draw_count, stride);
	}
}

void CommandBuffer::DrawIndexedIndirect(vk::Buffer buffer, vk::DeviceSize offset,
                                        uint32_t draw_count, uint32_t stride) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Buffer     buffer;
			vk::DeviceSize offset;
			uint32_t       draw_count;
			uint32_t       stride;
		};
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::DrawIndexedIndirect,
		                                    sizeof(Payload));
		Payload p {buffer, offset, draw_count, stride};
		WritePod(ptr, p);
	} else {
		m_buffer.drawIndexedIndirect(buffer, offset, draw_count, stride);
	}
}

void CommandBuffer::DrawMeshTasksEXT(uint32_t group_count_x, uint32_t group_count_y,
                                     uint32_t group_count_z) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			uint32_t x;
			uint32_t y;
			uint32_t z;
		};
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::DrawMeshTasksEXT,
		                                    sizeof(Payload));
		Payload p {group_count_x, group_count_y, group_count_z};
		WritePod(ptr, p);
	} else {
		m_buffer.drawMeshTasksEXT(group_count_x, group_count_y, group_count_z);
	}
}

void CommandBuffer::Dispatch(uint32_t group_count_x, uint32_t group_count_y,
                             uint32_t group_count_z) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			uint32_t x;
			uint32_t y;
			uint32_t z;
		};
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::Dispatch, sizeof(Payload));
		Payload p {group_count_x, group_count_y, group_count_z};
		WritePod(ptr, p);
	} else {
		m_buffer.dispatch(group_count_x, group_count_y, group_count_z);
	}
}

void CommandBuffer::DispatchBase(uint32_t base_group_x, uint32_t base_group_y,
                                 uint32_t base_group_z, uint32_t group_count_x,
                                 uint32_t group_count_y, uint32_t group_count_z) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			uint32_t bx;
			uint32_t by;
			uint32_t bz;
			uint32_t x;
			uint32_t y;
			uint32_t z;
		};
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::DispatchBase, sizeof(Payload));
		Payload p {base_group_x, base_group_y, base_group_z, group_count_x, group_count_y,
		           group_count_z};
		WritePod(ptr, p);
	} else {
		m_buffer.dispatchBase(base_group_x, base_group_y, base_group_z, group_count_x,
		                      group_count_y, group_count_z);
	}
}

void CommandBuffer::DispatchIndirect(vk::Buffer buffer, vk::DeviceSize offset) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Buffer     buffer;
			vk::DeviceSize offset;
		};
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::DispatchIndirect,
		                                    sizeof(Payload));
		Payload p {buffer, offset};
		WritePod(ptr, p);
	} else {
		m_buffer.dispatchIndirect(buffer, offset);
	}
}

void CommandBuffer::CopyBuffer(vk::Buffer src_buffer, vk::Buffer dst_buffer,
                               std::span<const vk::BufferCopy> regions) const {
	if (regions.empty()) {
		return;
	}
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Buffer src;
			vk::Buffer dst;
			uint32_t   count;
		};
		const size_t bytes =
		    Common::AlignUp(sizeof(Payload), 8) + Common::AlignUp(regions.size_bytes(), 8);
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::CopyBuffer, bytes);
		Payload p {src_buffer, dst_buffer, static_cast<uint32_t>(regions.size())};
		WritePod(ptr, p);
		WriteSpan(ptr, regions);
	} else {
		m_buffer.copyBuffer(src_buffer, dst_buffer, static_cast<uint32_t>(regions.size()),
		                    regions.data());
	}
}

void CommandBuffer::CopyBufferToImage(vk::Buffer src_buffer, vk::Image dst_image,
                                      vk::ImageLayout                      dst_layout,
                                      std::span<const vk::BufferImageCopy> regions) const {
	if (regions.empty()) {
		return;
	}
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Buffer      src;
			vk::Image       dst;
			vk::ImageLayout layout;
			uint32_t        count;
		};
		const size_t bytes =
		    Common::AlignUp(sizeof(Payload), 8) + Common::AlignUp(regions.size_bytes(), 8);
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::CopyBufferToImage, bytes);
		Payload p {src_buffer, dst_image, dst_layout, static_cast<uint32_t>(regions.size())};
		WritePod(ptr, p);
		WriteSpan(ptr, regions);
	} else {
		m_buffer.copyBufferToImage(src_buffer, dst_image, dst_layout,
		                           static_cast<uint32_t>(regions.size()), regions.data());
	}
}

void CommandBuffer::CopyImageToBuffer(vk::Image src_image, vk::ImageLayout src_layout,
                                      vk::Buffer                           dst_buffer,
                                      std::span<const vk::BufferImageCopy> regions) const {
	if (regions.empty()) {
		return;
	}
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Image       src;
			vk::ImageLayout layout;
			vk::Buffer      dst;
			uint32_t        count;
		};
		const size_t bytes =
		    Common::AlignUp(sizeof(Payload), 8) + Common::AlignUp(regions.size_bytes(), 8);
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::CopyImageToBuffer, bytes);
		Payload p {src_image, src_layout, dst_buffer, static_cast<uint32_t>(regions.size())};
		WritePod(ptr, p);
		WriteSpan(ptr, regions);
	} else {
		m_buffer.copyImageToBuffer(src_image, src_layout, dst_buffer,
		                           static_cast<uint32_t>(regions.size()), regions.data());
	}
}

void CommandBuffer::CopyImage(vk::Image src_image, vk::ImageLayout src_layout,
                              vk::Image dst_image, vk::ImageLayout dst_layout,
                              std::span<const vk::ImageCopy> regions) const {
	if (regions.empty()) {
		return;
	}
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Image       src;
			vk::ImageLayout src_layout;
			vk::Image       dst;
			vk::ImageLayout dst_layout;
			uint32_t        count;
		};
		const size_t bytes =
		    Common::AlignUp(sizeof(Payload), 8) + Common::AlignUp(regions.size_bytes(), 8);
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::CopyImage, bytes);
		Payload p {src_image, src_layout, dst_image, dst_layout,
		           static_cast<uint32_t>(regions.size())};
		WritePod(ptr, p);
		WriteSpan(ptr, regions);
	} else {
		m_buffer.copyImage(src_image, src_layout, dst_image, dst_layout,
		                   static_cast<uint32_t>(regions.size()), regions.data());
	}
}

void CommandBuffer::FillBuffer(vk::Buffer dst_buffer, vk::DeviceSize dst_offset,
                               vk::DeviceSize size, uint32_t data) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Buffer     dst;
			vk::DeviceSize offset;
			vk::DeviceSize size;
			uint32_t       data;
		};
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::FillBuffer, sizeof(Payload));
		Payload p {dst_buffer, dst_offset, size, data};
		WritePod(ptr, p);
	} else {
		m_buffer.fillBuffer(dst_buffer, dst_offset, size, data);
	}
}

void CommandBuffer::ClearColorImage(vk::Image image, vk::ImageLayout layout,
                                    const vk::ClearColorValue&     color,
                                    const vk::ImageSubresourceRange& range) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Image                 image;
			vk::ImageLayout           layout;
			VkClearColorValue         color;
			vk::ImageSubresourceRange range;
		};
		auto* ptr =
		    m_scheduler.AllocRecord(CommandScheduler::RecordOp::ClearColorImage, sizeof(Payload));
		Payload p {image, layout, static_cast<VkClearColorValue>(color), range};
		WritePod(ptr, p);
	} else {
		m_buffer.clearColorImage(image, layout, &color, 1, &range);
	}
}

void CommandBuffer::ClearDepthStencilImage(vk::Image image, vk::ImageLayout layout,
                                           const vk::ClearDepthStencilValue& depth_stencil,
                                           const vk::ImageSubresourceRange&  range) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Image                 image;
			vk::ImageLayout           layout;
			vk::ClearDepthStencilValue depth_stencil;
			vk::ImageSubresourceRange range;
		};
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::ClearDepthStencilImage,
		                                    sizeof(Payload));
		Payload p {image, layout, depth_stencil, range};
		WritePod(ptr, p);
	} else {
		m_buffer.clearDepthStencilImage(image, layout, &depth_stencil, 1, &range);
	}
}

void CommandBuffer::BeginColorRenderingDirect(vk::Rect2D render_area, uint32_t layer_count,
                                              vk::ImageView         image_view,
                                              vk::ImageLayout       image_layout,
                                              vk::AttachmentLoadOp  load_op,
                                              vk::AttachmentStoreOp store_op,
                                              const vk::ClearValue& clear_value) const {
	EndRenderingDirect();
	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = image_view;
	attachment.imageLayout = image_layout;
	attachment.loadOp      = load_op;
	attachment.storeOp     = store_op;
	attachment.clearValue  = clear_value;
	vk::RenderingInfo rendering {};
	rendering.renderArea           = render_area;
	rendering.layerCount           = layer_count;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
	m_buffer.beginRendering(&rendering);
	m_record_rendering = true;
}

void CommandBuffer::BeginColorRendering(vk::Rect2D render_area, uint32_t layer_count,
                                        vk::ImageView image_view, vk::ImageLayout image_layout,
                                        vk::AttachmentLoadOp  load_op,
                                        vk::AttachmentStoreOp store_op,
                                        const vk::ClearValue& clear_value) const {
	EndRendering();
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Rect2D            render_area;
			uint32_t              layer_count;
			vk::ImageView         image_view;
			vk::ImageLayout       image_layout;
			vk::AttachmentLoadOp  load_op;
			vk::AttachmentStoreOp store_op;
			VkClearValue          clear_value;
		};
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::BeginColorRendering,
		                                    sizeof(Payload));
		Payload p {render_area, layer_count, image_view, image_layout,
		           load_op,     store_op,    static_cast<VkClearValue>(clear_value)};
		WritePod(ptr, p);
	} else {
		BeginColorRenderingDirect(render_area, layer_count, image_view, image_layout, load_op,
		                          store_op, clear_value);
	}
	m_rendering = true;
}

void CommandBuffer::BeginConditionalRenderingEXT(vk::Buffer buffer, vk::DeviceSize offset) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::Buffer     buffer;
			vk::DeviceSize offset;
		};
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::BeginConditionalRenderingEXT,
		                                    sizeof(Payload));
		Payload p {buffer, offset};
		WritePod(ptr, p);
	} else {
		const vk::ConditionalRenderingBeginInfoEXT info {.buffer = buffer, .offset = offset};
		m_buffer.beginConditionalRenderingEXT(&info);
	}
}

void CommandBuffer::EndConditionalRenderingEXT() const {
	if (m_scheduler.IsAsyncRecording()) {
		(void)m_scheduler.AllocRecord(CommandScheduler::RecordOp::EndConditionalRenderingEXT, 0);
	} else {
		m_buffer.endConditionalRenderingEXT();
	}
}

void CommandBuffer::ClearAttachments(std::span<const vk::ClearAttachment> attachments,
                                     std::span<const vk::ClearRect>       rects) const {
	if (attachments.empty() || rects.empty()) {
		return;
	}
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			uint32_t attachment_count;
			uint32_t rect_count;
		};
		const size_t bytes = Common::AlignUp(sizeof(Payload), 8) +
		                     Common::AlignUp(attachments.size_bytes(), 8) +
		                     Common::AlignUp(rects.size_bytes(), 8);
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::ClearAttachments, bytes);
		Payload p {static_cast<uint32_t>(attachments.size()), static_cast<uint32_t>(rects.size())};
		WritePod(ptr, p);
		const std::span<const VkClearAttachment> raw_attachments(
		    reinterpret_cast<const VkClearAttachment*>(attachments.data()), attachments.size());
		WriteSpan(ptr, raw_attachments);
		WriteSpan(ptr, rects);
	} else {
		m_buffer.clearAttachments(static_cast<uint32_t>(attachments.size()), attachments.data(),
		                          static_cast<uint32_t>(rects.size()), rects.data());
	}
}

void CommandBuffer::PipelineBarrier(
    vk::PipelineStageFlags src_stage_mask, vk::PipelineStageFlags dst_stage_mask,
    vk::DependencyFlags dependency_flags, std::span<const vk::MemoryBarrier> memory_barriers,
    std::span<const vk::BufferMemoryBarrier> buffer_memory_barriers,
    std::span<const vk::ImageMemoryBarrier>  image_memory_barriers) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::PipelineStageFlags src_stage;
			vk::PipelineStageFlags dst_stage;
			vk::DependencyFlags    dep_flags;
			uint32_t               mem_count;
			uint32_t               buf_count;
			uint32_t               img_count;
		};
		const size_t bytes = Common::AlignUp(sizeof(Payload), 8) +
		                     Common::AlignUp(memory_barriers.size_bytes(), 8) +
		                     Common::AlignUp(buffer_memory_barriers.size_bytes(), 8) +
		                     Common::AlignUp(image_memory_barriers.size_bytes(), 8);
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::PipelineBarrier, bytes);
		Payload p {src_stage_mask,
		           dst_stage_mask,
		           dependency_flags,
		           static_cast<uint32_t>(memory_barriers.size()),
		           static_cast<uint32_t>(buffer_memory_barriers.size()),
		           static_cast<uint32_t>(image_memory_barriers.size())};
		WritePod(ptr, p);
		WriteSpan(ptr, memory_barriers);
		WriteSpan(ptr, buffer_memory_barriers);
		WriteSpan(ptr, image_memory_barriers);
	} else {
		m_buffer.pipelineBarrier(src_stage_mask, dst_stage_mask, dependency_flags,
		                         static_cast<uint32_t>(memory_barriers.size()),
		                         memory_barriers.data(),
		                         static_cast<uint32_t>(buffer_memory_barriers.size()),
		                         buffer_memory_barriers.data(),
		                         static_cast<uint32_t>(image_memory_barriers.size()),
		                         image_memory_barriers.data());
	}
}

void CommandBuffer::PipelineBarrier2(
    vk::DependencyFlags dependency_flags, std::span<const vk::MemoryBarrier2> memory_barriers,
    std::span<const vk::BufferMemoryBarrier2> buffer_memory_barriers,
    std::span<const vk::ImageMemoryBarrier2>  image_memory_barriers) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::DependencyFlags dep_flags;
			uint32_t            mem_count;
			uint32_t            buf_count;
			uint32_t            img_count;
		};
		const size_t bytes = Common::AlignUp(sizeof(Payload), 8) +
		                     Common::AlignUp(memory_barriers.size_bytes(), 8) +
		                     Common::AlignUp(buffer_memory_barriers.size_bytes(), 8) +
		                     Common::AlignUp(image_memory_barriers.size_bytes(), 8);
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::PipelineBarrier2, bytes);
		Payload p {dependency_flags, static_cast<uint32_t>(memory_barriers.size()),
		           static_cast<uint32_t>(buffer_memory_barriers.size()),
		           static_cast<uint32_t>(image_memory_barriers.size())};
		WritePod(ptr, p);
		WriteSpan(ptr, memory_barriers);
		WriteSpan(ptr, buffer_memory_barriers);
		WriteSpan(ptr, image_memory_barriers);
	} else {
		vk::DependencyInfo dep {};
		dep.dependencyFlags          = dependency_flags;
		dep.memoryBarrierCount       = static_cast<uint32_t>(memory_barriers.size());
		dep.pMemoryBarriers          = memory_barriers.data();
		dep.bufferMemoryBarrierCount = static_cast<uint32_t>(buffer_memory_barriers.size());
		dep.pBufferMemoryBarriers    = buffer_memory_barriers.data();
		dep.imageMemoryBarrierCount  = static_cast<uint32_t>(image_memory_barriers.size());
		dep.pImageMemoryBarriers     = image_memory_barriers.data();
		m_buffer.pipelineBarrier2(dep);
	}
}

void CommandBuffer::BeginQuery(vk::QueryPool query_pool, uint32_t query,
                               vk::QueryControlFlags flags) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::QueryPool         pool;
			uint32_t              query;
			vk::QueryControlFlags flags;
		};
		auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::BeginQuery, sizeof(Payload));
		Payload p {query_pool, query, flags};
		WritePod(ptr, p);
	} else {
		m_buffer.beginQuery(query_pool, query, flags);
	}
}

void CommandBuffer::EndQuery(vk::QueryPool query_pool, uint32_t query) const {
	if (m_scheduler.IsAsyncRecording()) {
		struct Payload {
			vk::QueryPool pool;
			uint32_t      query;
		};
		auto*   ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::EndQuery, sizeof(Payload));
		Payload p {query_pool, query};
		WritePod(ptr, p);
	} else {
		m_buffer.endQuery(query_pool, query);
	}
}

void CommandBuffer::CommitDynamicState(const DynamicState& state) const {
	auto* ptr = m_scheduler.AllocRecord(CommandScheduler::RecordOp::CommitDynamicState,
	                                    sizeof(DynamicState));
	std::memcpy(ptr, &state, sizeof(DynamicState));
}

} // namespace Libs::Graphics
