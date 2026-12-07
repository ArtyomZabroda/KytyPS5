#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/renderer/upscaler/upscaler.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <span>
#include <vector>

namespace Libs::Graphics {

namespace HW {
class Context;
class UserConfig;
class Shader;
} // namespace HW

struct GraphicContext;
struct DynamicState;
struct DrawCallInfo;
struct DrawEmitInfo;
struct DrawIndexBufferSource;
class RenderContext;
class CommandScheduler;
struct RenderExecutorTestAccess;

enum class DrawOffsetSource : uint8_t {
	DrawState,
	IndirectArgs,
};

// Nonzero address: the GPU reads count Vulkan indirect draw records, stride bytes apart.
struct DrawIndirectArgs {
	uint64_t              address = 0;
	uint32_t              count   = 0;
	uint32_t              stride  = 0;
	ShaderIndirectOffsets offsets;
};

struct DrawIndexArgs {
	uint32_t         index_count         = 0;
	const void*      index_addr          = nullptr;
	uint32_t         instance_count      = 0;
	uint32_t         index_type_and_size = 0;
	int32_t          base_vertex         = 0;
	uint32_t         first_instance      = 0;
	DrawOffsetSource offset_source       = DrawOffsetSource::DrawState;
	// With indirect records, index_count is INDEX_BUFFER_SIZE.
	DrawIndirectArgs indirect;
};

struct DrawAutoArgs {
	uint32_t         vertex_count   = 0;
	uint32_t         instance_count = 0;
	uint32_t         first_vertex   = 0;
	uint32_t         first_instance = 0;
	DrawOffsetSource offset_source  = DrawOffsetSource::DrawState;
	DrawIndirectArgs indirect;
};

struct SubmitInfo {
	static constexpr uint32_t MaxSemaphores = 3;

	std::array<vk::Semaphore, MaxSemaphores>          wait_semaphores {};
	std::array<uint64_t, MaxSemaphores>               wait_ticks {};
	std::array<vk::PipelineStageFlags, MaxSemaphores> wait_stages {};
	std::array<vk::Semaphore, MaxSemaphores>          signal_semaphores {};
	std::array<uint64_t, MaxSemaphores>               signal_ticks {};
	uint32_t                                          num_wait_semaphores   = 0;
	uint32_t                                          num_signal_semaphores = 0;

	void AddWait(vk::Semaphore semaphore, uint64_t tick = 1,
	             vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands) {
		EXIT_IF(semaphore == nullptr || num_wait_semaphores >= MaxSemaphores);
		wait_semaphores[num_wait_semaphores] = semaphore;
		wait_ticks[num_wait_semaphores]      = tick;
		wait_stages[num_wait_semaphores++]   = stage;
	}

	void AddSignal(vk::Semaphore semaphore, uint64_t tick = 1) {
		EXIT_IF(semaphore == nullptr || num_signal_semaphores >= MaxSemaphores);
		signal_semaphores[num_signal_semaphores] = semaphore;
		signal_ticks[num_signal_semaphores++]    = tick;
	}
};

struct CompactDescriptorWrite {
	uint32_t dst_binding;
	uint32_t descriptor_count;
	uint16_t descriptor_type;
	uint8_t  is_buffer;
	uint8_t  pad;
};
static_assert(sizeof(CompactDescriptorWrite) == 12);

struct CompactDescriptorSpan {
	CompactDescriptorWrite*   writes  = nullptr;
	vk::DescriptorBufferInfo* buffers = nullptr;
	vk::DescriptorImageInfo*  images  = nullptr;
};

class CommandBuffer {
public:
	~CommandBuffer() = default;

	KYTY_CLASS_NO_COPY(CommandBuffer);

	[[nodiscard]] bool IsInvalid() const noexcept { return !m_active; }
	[[nodiscard]] bool IsAsyncRecording() const noexcept;

	void BeginRendering(const RenderState& state) const;
	void EndRendering() const;
	void BindGraphicsPipeline(vk::Pipeline pipeline) const {
		if (m_bound_graphics_pipeline != pipeline) {
			EmitBindGraphicsPipeline(pipeline);
			m_bound_graphics_pipeline = pipeline;
		}
	}
	void InvalidateGraphicsPipeline() const noexcept { m_bound_graphics_pipeline = nullptr; }
	void BindIndexBuffer(vk::Buffer buffer, vk::DeviceSize offset, vk::IndexType type) const {
		if (m_bound_index_buffer != buffer || m_bound_index_offset != offset ||
		    m_bound_index_type != type) {
			EmitBindIndexBuffer(buffer, offset, type);
			m_bound_index_buffer = buffer;
			m_bound_index_offset = offset;
			m_bound_index_type   = type;
		}
	}

	void BindPipeline(vk::PipelineBindPoint bind_point, vk::Pipeline pipeline) const;
	void BindVertexBuffers2(uint32_t first_binding, uint32_t binding_count,
	                        const vk::Buffer* buffers, const vk::DeviceSize* offsets,
	                        const vk::DeviceSize* sizes) const;
	void PushConstants(vk::PipelineLayout layout, vk::ShaderStageFlags stage_flags,
	                   uint32_t offset, uint32_t size, const void* values) const;
	void PushDescriptorSet(vk::PipelineBindPoint bind_point, vk::PipelineLayout layout,
	                       uint32_t set, std::span<const vk::WriteDescriptorSet> writes) const;
	void UpdateAndBindDescriptorSet(vk::PipelineBindPoint bind_point, vk::PipelineLayout layout,
	                                uint32_t first_set, vk::DescriptorSet set,
	                                std::span<const vk::WriteDescriptorSet> writes) const;
	CompactDescriptorSpan BeginCompactDescriptors(vk::PipelineBindPoint bind_point,
	                                              vk::PipelineLayout layout, uint32_t set_index,
	                                              vk::DescriptorSet dst_set, bool is_push,
	                                              uint32_t write_count, uint32_t buffer_count,
	                                              uint32_t image_count) const;
	void BindDescriptorSets(vk::PipelineBindPoint bind_point, vk::PipelineLayout layout,
	                        uint32_t first_set, vk::DescriptorSet set) const;
	void Draw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
	          uint32_t first_instance) const;
	void DrawIndexed(uint32_t index_count, uint32_t instance_count, uint32_t first_index,
	                 int32_t vertex_offset, uint32_t first_instance) const;
	void DrawIndirect(vk::Buffer buffer, vk::DeviceSize offset, uint32_t draw_count,
	                  uint32_t stride) const;
	void DrawIndexedIndirect(vk::Buffer buffer, vk::DeviceSize offset, uint32_t draw_count,
	                         uint32_t stride) const;
	void DrawMeshTasksEXT(uint32_t group_count_x, uint32_t group_count_y,
	                      uint32_t group_count_z) const;
	void Dispatch(uint32_t group_count_x, uint32_t group_count_y, uint32_t group_count_z) const;
	void DispatchBase(uint32_t base_group_x, uint32_t base_group_y, uint32_t base_group_z,
	                  uint32_t group_count_x, uint32_t group_count_y,
	                  uint32_t group_count_z) const;
	void DispatchIndirect(vk::Buffer buffer, vk::DeviceSize offset) const;
	void CopyBuffer(vk::Buffer src_buffer, vk::Buffer dst_buffer,
	                std::span<const vk::BufferCopy> regions) const;
	void CopyBufferToImage(vk::Buffer src_buffer, vk::Image dst_image, vk::ImageLayout dst_layout,
	                       std::span<const vk::BufferImageCopy> regions) const;
	void CopyImageToBuffer(vk::Image src_image, vk::ImageLayout src_layout, vk::Buffer dst_buffer,
	                       std::span<const vk::BufferImageCopy> regions) const;
	void CopyImage(vk::Image src_image, vk::ImageLayout src_layout, vk::Image dst_image,
	               vk::ImageLayout dst_layout, std::span<const vk::ImageCopy> regions) const;
	void FillBuffer(vk::Buffer dst_buffer, vk::DeviceSize dst_offset, vk::DeviceSize size,
	                uint32_t data) const;
	void ClearColorImage(vk::Image image, vk::ImageLayout layout, const vk::ClearColorValue& color,
	                     const vk::ImageSubresourceRange& range) const;
	void ClearDepthStencilImage(vk::Image image, vk::ImageLayout layout,
	                            const vk::ClearDepthStencilValue& depth_stencil,
	                            const vk::ImageSubresourceRange&  range) const;
	void BeginColorRendering(vk::Rect2D render_area, uint32_t layer_count, vk::ImageView image_view,
	                         vk::ImageLayout image_layout, vk::AttachmentLoadOp load_op,
	                         vk::AttachmentStoreOp store_op,
	                         const vk::ClearValue& clear_value) const;
	void BeginConditionalRenderingEXT(vk::Buffer buffer, vk::DeviceSize offset) const;
	void EndConditionalRenderingEXT() const;
	void ClearAttachments(std::span<const vk::ClearAttachment> attachments,
	                      std::span<const vk::ClearRect>       rects) const;
	void PipelineBarrier(vk::PipelineStageFlags src_stage_mask, vk::PipelineStageFlags dst_stage_mask,
	                     vk::DependencyFlags                    dependency_flags,
	                     std::span<const vk::MemoryBarrier>       memory_barriers,
	                     std::span<const vk::BufferMemoryBarrier> buffer_memory_barriers,
	                     std::span<const vk::ImageMemoryBarrier>  image_memory_barriers) const;
	void PipelineBarrier2(vk::DependencyFlags                     dependency_flags,
	                      std::span<const vk::MemoryBarrier2>       memory_barriers,
	                      std::span<const vk::BufferMemoryBarrier2> buffer_memory_barriers,
	                      std::span<const vk::ImageMemoryBarrier2>  image_memory_barriers) const;
	void BeginQuery(vk::QueryPool query_pool, uint32_t query, vk::QueryControlFlags flags) const;
	void EndQuery(vk::QueryPool query_pool, uint32_t query) const;
	void CommitDynamicState(const DynamicState& state) const;
	void FlushRecordChunkIfLarge() const;

	[[nodiscard]] vk::CommandBuffer Handle() const;
	[[nodiscard]] GraphicContext&   GetGraphics() const noexcept { return m_graphics; }
	[[nodiscard]] RenderContext&    GetContext() const noexcept { return m_context; }
	[[nodiscard]] HW::Context&      GetRegisters() const noexcept { return *m_registers; }
	[[nodiscard]] HW::UserConfig&   GetUserConfig() const noexcept { return *m_user_config; }
	[[nodiscard]] HW::Shader&       GetShaders() const noexcept { return *m_shaders; }

private:
	friend class CommandProcessor;
	explicit CommandBuffer(CommandScheduler& scheduler);
	void Bind(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders) noexcept {
		m_registers   = &registers;
		m_user_config = &user_config;
		m_shaders     = &shaders;
	}

	void Begin();
	void End() const;
	void BeginRenderingDirect(const RenderState& state) const;
	void BeginColorRenderingDirect(vk::Rect2D render_area, uint32_t layer_count,
	                               vk::ImageView image_view, vk::ImageLayout image_layout,
	                               vk::AttachmentLoadOp load_op, vk::AttachmentStoreOp store_op,
	                               const vk::ClearValue& clear_value) const;
	void EndRenderingDirect() const;
	void EmitBeginRendering(const RenderState& state) const;
	void EmitEndRendering() const;
	void EmitBindGraphicsPipeline(vk::Pipeline pipeline) const;
	void EmitBindIndexBuffer(vk::Buffer buffer, vk::DeviceSize offset, vk::IndexType type) const;

	CommandScheduler&   m_scheduler;
	RenderContext&      m_context;
	GraphicContext&     m_graphics;
	vk::CommandBuffer   m_buffer = nullptr;
	bool                m_active = false;
	mutable RenderState m_render_state;
	mutable bool        m_rendering               = false;
	mutable bool        m_record_rendering        = false;
	mutable vk::Pipeline   m_bound_graphics_pipeline = nullptr;
	mutable vk::Buffer     m_bound_index_buffer      = nullptr;
	mutable vk::DeviceSize m_bound_index_offset      = 0;
	mutable vk::IndexType  m_bound_index_type        = vk::IndexType::eUint16;
	HW::Context*        m_registers   = nullptr;
	HW::UserConfig*     m_user_config = nullptr;
	HW::Shader*         m_shaders     = nullptr;

	friend class CommandScheduler;
};

namespace Pssr {
struct Request;
}

class RenderExecutor {
public:
	explicit RenderExecutor(RenderContext& context):
	    m_context(context), m_texture_resolve_cache(TEXTURE_RESOLVE_CACHE_SETS) {}
	~RenderExecutor();
	KYTY_CLASS_NO_COPY(RenderExecutor);

	void DispatchDirect(CommandBuffer& buffer, uint32_t thread_group_x, uint32_t thread_group_y,
	                    uint32_t thread_group_z, uint32_t mode, bool async_compute);
	void DispatchIndirect(CommandBuffer& buffer, uint64_t args_addr, uint32_t mode,
	                      bool async_compute);
	void ProcessPssr(CommandBuffer& buffer, const Pssr::Request& request);

	void PrepareBindings(const ShaderStageRuntime& runtime, PreparedBindings& prepared);
	void PrepareGraphicsStageBindings(const ShaderStageRuntime& runtime,
	                                  PreparedBindings&         prepared);
	void                           FindBuffers(std::span<PreparedBindings* const> stages);
	void                           RebindBuffers(PreparedBindings& bindings);
	void                           RebindImages(PreparedBindings& bindings);
	void CommitBindings(CommandBuffer& buffer, vk::PipelineBindPoint pipeline_bind_point,
	                    const PipelineCache::Pipeline&     pipeline,
	                    std::span<PreparedBindings* const> bindings);
	[[nodiscard]] TextureBinding ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
	                                            const ShaderRecompiler::IR::DescriptorValue& value);
	[[nodiscard]] uint64_t       ClampRangeCached(uint64_t addr, uint64_t req_size, bool span_holes);

private:
	// False, with nothing drawn, when the draw's indirect records need CPU counts.
	bool DrawIndex(CommandBuffer& buffer, const DrawIndexArgs& args,
	               DrawRenderState* preprepared_state = nullptr);
	bool DrawAuto(CommandBuffer& buffer, const DrawAutoArgs& args,
	              DrawRenderState* preprepared_state = nullptr);

	struct GraphicsBindings {
		std::array<PreparedBindings, 3> vertex;
		PreparedBindings                pixel;
	};

	void PrepareGraphicsBindings(std::span<PreparedBindings* const> stages, DrawTargets& targets);
	void ResolveRenderColorTarget(CommandBuffer& buffer, RenderColorInfo& target,
	                              uint32_t render_target_slot, bool ignore_target_mask = false,
	                              bool exact_format = false);
	void ResolveRenderDepthTarget(CommandBuffer& buffer, RenderDepthInfo& target);
	[[nodiscard]] bool DepthStencilCopy(CommandBuffer& buffer);
	[[nodiscard]] bool CopyDepthToColor(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                    const DrawEmitInfo& emit, const DrawRenderState& state);
	[[nodiscard]] bool PrepareDrawRenderState(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                          DrawRenderState& state, bool programs_prepared = false);
	void               ExecutePreparedDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                       const DrawRenderState& state, const DrawEmitInfo& emit,
	                                       const DrawIndexBufferSource& index_source);
	[[nodiscard]] RenderState AcquireRenderTargets(CommandBuffer& buffer, RenderColorInfo* colors,
	                                               uint32_t color_count, RenderDepthInfo& depth,
	                                               vk::ImageAspectFlags& feedback_aspects,
	                                               std::span<PreparedBindings* const> stages = {});
	[[nodiscard]] bool        ResolveColorTargets(CommandBuffer& buffer);
	[[nodiscard]] bool        ConsumeMetadataColorOperation(CommandBuffer& buffer);
	void                      BindImage(ImageId id, bool storage);
	void                      BindRenderTarget(ImageId id);
	void                      ResetBindings();
	void                      InvalidateCachedTargets() noexcept { m_cached_rt.valid = false; }
	[[nodiscard]] bool        TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
	                                                     const CommandBuffer&          buffer);
	[[nodiscard]] bool TryConsumeComputeFill(const ShaderComputeInputInfo& input,
	                                        CommandBuffer& command, uint32_t group_x,
	                                        uint32_t group_y, uint32_t group_z, uint32_t mode);
	[[nodiscard]] bool        Upscale(vk::CommandBuffer command, const Pssr::Request& request,
	                                  Dlss::Inputs& inputs);

	// A null feature is one the upscaler refused or failed.
	struct UpscalerContext {
		uint64_t                           context;
		Dlss::Creation                     creation;
		std::unique_ptr<Upscaler::Feature> feature;
	};

	// GET_LOD_STATS counters since their last reset. With --lod-stats a bound T# with counting
	// enabled counts as sampled at its BASE_LEVEL, clamped when its MIN_LOD lies above that level.
	struct MipStatsCounter {
		uint8_t finest_level = 15; // no samples
		bool    clamped      = false;
		bool    unclamped    = false;
	};

	struct CachedRenderTargets {
		bool                                                   valid                = false;
		uint64_t                                               context_id           = 0;
		uint64_t                                               rt_gen               = 0;
		uint64_t                                               resolve_epoch        = 0;
		uint64_t                                               host_epoch           = 0;
		uint64_t                                               draw_window          = 0;
		uint64_t                                               tick                 = 0;
		uint32_t                                               mrt_mask             = 0;
		bool                                                   has_clear_keys       = false;
		bool                                                   had_depth_load_clear = false;
		std::array<vk::ImageView, RENDER_COLOR_ATTACHMENTS_MAX> color_views {};
		vk::ImageView                                          depth_view           = nullptr;
		RenderState                                            rendering {};
	};

	struct CachedIndexBuffer {
		uint64_t       address            = 0;
		uint64_t       size               = 0;
		uint32_t       guest_element_size = 0;
		uint64_t       draw_window        = 0;
		uint64_t       tick               = 0;
		uint64_t       unmap_epoch        = 0;
		uint64_t       stream_pos         = 0;
		bool           is_stream          = false;
		vk::Buffer     buffer             = nullptr;
		vk::DeviceSize offset             = 0;
		vk::IndexType  type               = vk::IndexType::eUint16;
	};

	struct CachedClampRange {
		uint64_t address     = 0;
		uint64_t req_size    = 0;
		uint64_t result_size = 0;
		uint64_t epoch       = 0;
		bool     span_holes  = false;
	};
	static constexpr uint32_t CLAMP_CACHE_BITS = 10;

	struct CommittedSpan {
		uint64_t start    = 0;
		uint64_t end      = 0;
		uint64_t epoch    = 0;
		bool     hit_hole = false;
	};
	static constexpr uint32_t COMMITTED_SPAN_BITS = 10;

	static constexpr uint32_t TEXTURE_RESOLVE_CACHE_SETS = 2048;
	static constexpr uint32_t TEXTURE_RESOLVE_CACHE_WAYS = 2;
	struct TextureResolveCacheEntry {
		uint64_t                resource_flags     = 0;
		uint32_t                mip_count          = 0;
		uint8_t                 dword_count        = 0;
		std::array<uint32_t, 8> dwords {};
		ImageId                 image_id {};
		vk::ImageView           image_view         = nullptr;
		TextureCache::ImageDesc desc {};
		vk::ImageLayout         layout             = vk::ImageLayout::eUndefined;
		uint64_t                view_resolve_epoch = 0;
		uint64_t                view_tex_inv_epoch = 0;
		uint64_t                view_draw_window   = 0;
	};
	struct TextureResolveCacheSet {
		std::array<TextureResolveCacheEntry, TEXTURE_RESOLVE_CACHE_WAYS> ways {};
		uint8_t                                                          next_way = 0;
	};

	static constexpr uint32_t LARGE_COMMITTED_SPANS = 16;

	RenderContext&                        m_context;
	bool                                  m_lod_stats = Config::LodStatsEnabled();
	GraphicsBindings                      m_graphics_bindings;
	// The current draw's targets; PrepareDrawRenderState resolves them again for each draw.
	DrawTargets                           m_targets;
	CachedRenderTargets                   m_cached_rt;
	CachedIndexBuffer                     m_cached_ib;
	std::array<CachedClampRange, 1u << CLAMP_CACHE_BITS>       m_clamp_cache {};
	std::array<CommittedSpan, 1u << COMMITTED_SPAN_BITS>       m_committed_spans {};
	std::array<CommittedSpan, LARGE_COMMITTED_SPANS>           m_large_committed_spans {};
	uint8_t                                                    m_large_span_cursor = 0;
	std::vector<TextureResolveCacheSet>                        m_texture_resolve_cache;
	bool                                  m_rt_cache_hit            = false;
	uint64_t                              m_last_ps_bindings_epoch  = 0;
	const ShaderModule*                   m_last_ps_bindings_module = nullptr;
	PreparedBindings                      m_compute_bindings;
	std::vector<ImageId>                  m_bound_images;
	std::vector<vk::DescriptorImageInfo>  m_descriptor_images;
	std::vector<vk::WriteDescriptorSet>   m_descriptor_writes;
	vk::DescriptorSetLayout               m_pssr_descriptor_layout = nullptr;
	vk::PipelineLayout                    m_pssr_pipeline_layout   = nullptr;
	vk::Pipeline                          m_pssr_pipeline          = nullptr;
	std::vector<UpscalerContext>          m_upscaler_contexts;
	std::array<MipStatsCounter, 256>      m_mip_stats {};

	friend class CommandProcessor;
	friend struct RenderExecutorTestAccess;
};

[[nodiscard]] bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                                            uint32_t group_y, uint32_t group_z, uint32_t mode,
                                            ShaderBufferResource& descriptor,
                                            uint32_t& packed_clear, uint64_t& size);

} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_ */
