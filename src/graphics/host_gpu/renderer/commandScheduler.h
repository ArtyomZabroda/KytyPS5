#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_

#include "common/common.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/hostCopyQueue.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/render.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <thread>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler {
public:
	CommandScheduler(RenderContext& context, GraphicContext& graphics, bool async_record = false);
	~CommandScheduler();
	KYTY_CLASS_NO_COPY(CommandScheduler);

	void           Begin(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders);
	void           EndRendering() { m_command.EndRendering(); }
	void           Flush();
	void           Flush(SubmitInfo& submit);
	void           Finish();
	CommandBuffer& BeginCommand();
	uint64_t       Submit(SubmitInfo submit = {});
	// Deferred callbacks can observe an externally owned drain, but cannot initiate shutdown:
	// the priority runner cannot join itself.
	void                      Shutdown();
	void                      Wait(uint64_t tick);
	void                      PopPendingOperations();
	void                      DrainPriorityOperations();
	void                      WaitPriorityOperations(uint64_t tick);
	// Guest-memory completions use the priority queue; normal callbacks maintain GPU resources.
	void                      DeferOperation(Common::UniqueFunction<void>&& operation);
	void                      DeferPriorityOperation(Common::UniqueFunction<void>&& operation,
	                                                 std::optional<GuestRange> range = std::nullopt);
	[[nodiscard]] bool        HasPendingPriorityOperations(std::optional<GuestRange> range = std::nullopt);
	[[nodiscard]] uint64_t    PendingPriorityOperationTick(std::optional<GuestRange> range = std::nullopt);
	[[nodiscard]] static bool InDeferredOperation() noexcept;

	[[nodiscard]] bool Active() const noexcept { return m_command.m_registers != nullptr; }
	[[nodiscard]] bool IsAsyncRecording() const noexcept { return m_async_record; }
	[[nodiscard]] HostCopyQueue* HostCopies() noexcept { return m_host_copies.get(); }
	void               DrainHostCopies() {
		if (m_host_copies) {
			m_host_copies->Drain();
		}
	}
	void               DrainRecordThread();
	void               FlushRecordChunkIfLarge();
	void                           CheckActive() const;
	CommandBuffer&                 Current();
	[[nodiscard]] uint64_t         CurrentTick() const noexcept { return m_master.CurrentTick(); }
	[[nodiscard]] bool             IsFree(uint64_t tick);
	[[nodiscard]] MasterSemaphore& GetMasterSemaphore() noexcept { return m_master; }
	[[nodiscard]] DynamicState&    GetDynamicState() noexcept { return m_dynamic_state; }
	[[nodiscard]] RenderContext&   Context() const noexcept { return m_context; }
	[[nodiscard]] GraphicContext&  Graphics() const noexcept { return m_graphics; }

private:
	class CommandPool {
	public:
		CommandPool(GraphicContext& graphics, MasterSemaphore& master);
		~CommandPool();
		KYTY_CLASS_NO_COPY(CommandPool);

		vk::CommandBuffer Commit(uint64_t tick);

	private:
		static constexpr size_t GrowStep = 4;

		size_t Grow();

		GraphicContext&                m_graphics;
		MasterSemaphore&               m_master;
		vk::CommandPool                m_pool = nullptr;
		std::vector<vk::CommandBuffer> m_buffers;
		std::vector<uint64_t>          m_ticks;
		size_t                         m_hint = 0;
	};

	enum class OperationState { Open, Draining, Closed };

	struct PendingOperation {
		Common::UniqueFunction<void> callback;
		uint64_t                     tick = 0;
		std::optional<GuestRange>    affected_range = std::nullopt;
	};

	enum class RecordOp : uint8_t {
		BeginCommandBuffer,
		SubmitCommandBuffer,
		BeginRendering,
		EndRendering,
		BindPipeline,
		BindVertexBuffers2,
		BindIndexBuffer,
		PushConstants,
		PushDescriptorSet,
		UpdateAndBindDescriptorSet,
		PushCompactDescriptors,
		UpdateAndBindCompactDescriptors,
		BindDescriptorSets,
		Draw,
		DrawIndexed,
		DrawIndirect,
		DrawIndexedIndirect,
		DrawMeshTasksEXT,
		Dispatch,
		DispatchBase,
		DispatchIndirect,
		CopyBuffer,
		CopyBufferToImage,
		CopyImageToBuffer,
		CopyImage,
		FillBuffer,
		ClearColorImage,
		ClearDepthStencilImage,
		BeginColorRendering,
		BeginConditionalRenderingEXT,
		EndConditionalRenderingEXT,
		ClearAttachments,
		PipelineBarrier,
		PipelineBarrier2,
		BeginQuery,
		EndQuery,
		CommitDynamicState,
	};

	struct RecordHeader {
		RecordOp op;
		uint8_t  flags    = 0;
		uint16_t reserved = 0;
		uint32_t size     = 0;
	};
	static_assert(sizeof(RecordHeader) == 8);

	struct RecordChunk {
		static constexpr size_t DefaultSize     = 64 * 1024;
		static constexpr size_t AutoFlushBytes  = DefaultSize;
		static constexpr size_t MaxNormalChunks = 64;

		std::unique_ptr<std::byte[]> data;
		size_t                       capacity = 0;
		size_t                       used     = 0;
	};

	void       BeginNext();
	void       PriorityOperationsThread(std::stop_token stop);
	void       QueueOperation(Common::UniqueFunction<void>&& operation, bool priority,
	                          std::optional<GuestRange> affected_range = std::nullopt);
	void       RunOperation(Common::UniqueFunction<void>&& operation);
	void       SubmitDirect(SubmitInfo submit, uint64_t tick);
	std::byte* AllocRecord(RecordOp op, size_t payload_bytes);
	void       FlushRecordChunk(bool force);
	std::unique_ptr<RecordChunk> AcquireChunk(size_t min_capacity);
	void       RecordThread(std::stop_token stop);
	void       ReplayChunk(const RecordChunk& chunk);

	MasterSemaphore              m_master;
	RenderContext&               m_context;
	GraphicContext&              m_graphics;
	CommandPool                  m_command_pool;
	CommandBuffer                m_command;
	DynamicState                 m_dynamic_state;
	std::queue<PendingOperation> m_pending_operations;
	std::deque<PendingOperation> m_priority_operations;
	std::mutex                   m_operation_mutex;
	std::condition_variable      m_operation_available;
	uint64_t                     m_priority_active_tick = 0; // 0 while none runs
	std::optional<GuestRange>    m_priority_active_range;
	OperationState               m_operation_state      = OperationState::Open;
	std::jthread                 m_priority_thread;

	bool                                      m_async_record = false;
	std::unique_ptr<RecordChunk>              m_write_chunk;
	std::deque<std::unique_ptr<RecordChunk>>  m_record_queue;
	std::vector<std::unique_ptr<RecordChunk>> m_free_chunks;
	size_t                                    m_allocated_chunks = 0;
	std::mutex                                m_record_mutex;
	std::condition_variable                   m_record_cv;
	bool                                      m_record_busy     = false;
	bool                                      m_record_sleeping = false;
	uint32_t                                  m_record_waiters  = 0;
	std::atomic<uint64_t>                     m_submitted_tick {0};
	std::unique_ptr<HostCopyQueue>            m_host_copies;
	std::jthread                              m_record_thread;

	friend class CommandBuffer;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
