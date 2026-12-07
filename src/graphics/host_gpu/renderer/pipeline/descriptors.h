#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORS_H_

#include "common/assert.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderBindings.h"

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace Libs::Graphics {

struct ShaderStageRuntime;

struct TextureBinding {
	ImageId                    image_id;
	vk::ImageView              image_view = nullptr;
	TextureCache::ImageDesc    desc;
	vk::ImageLayout            layout = vk::ImageLayout::eUndefined;
	std::vector<vk::ImageView> mip_views;
	uint64_t                   view_resolve_epoch = 0;
	uint64_t                   view_tex_inv_epoch = 0;
	uint64_t                   view_draw_window   = 0;
	uint16_t                   resolve_cache_slot = UINT16_MAX;
};

struct CachedStreamUpload {
	uint64_t                 hash       = 0;
	uint64_t                 size_bytes = 0;
	uint64_t                 tick       = 0;
	uint64_t                 stream_pos = 0;
	vk::DescriptorBufferInfo info {};
};

struct PreparedBindings {
	struct BufferSource {
		uint64_t address = 0;
		uint64_t size    = 0;
		BufferId id;
	};
	// What an image was resolved from; the module id fixes its resource.
	struct ImageSource {
		ShaderRecompiler::IR::DescriptorValue value;
		uint64_t                              module = 0;
	};

	// The draw owns the immutable compiled-program/runtime-snapshot association through commit.
	const ShaderStageRuntime* runtime = nullptr;
	// Keep the resolved guest range through cache preparation; only the host buffer ID may
	// become stale and need resolving again when bindings are rebound.
	std::vector<BufferSource>             buffer_sources;
	std::vector<vk::DescriptorBufferInfo> buffers;
	std::vector<TextureBinding>           images;
	std::vector<ImageSource>              image_sources;
	std::vector<vk::Sampler>              samplers;
	vk::DescriptorBufferInfo              gds {nullptr, 0, VK_WHOLE_SIZE};
	vk::DescriptorBufferInfo              flattened_srt;
	vk::DescriptorBufferInfo              shader_data_buffer;
	vk::DescriptorBufferInfo              shared_memory;
	std::vector<uint32_t>                 shader_data;
	uint64_t                                           cached_buffers_window      = 0;
	uint64_t                                           cached_buffers_tick        = 0;
	uint64_t                                           cached_buffers_unmap_epoch = 0;
	uint64_t                                           cached_buffers_stream_pos  = 0;
	bool                                               cached_buffers_readonly    = false;
	bool                                               skip_buffer_rebind         = false;
	uint64_t                                           cached_stage_module_id     = 0;
	uint64_t                                           cached_stage_resolve_epoch = 0;
	uint64_t                                           cached_stage_buffer_epoch  = 0;
	std::vector<ShaderRecompiler::IR::DescriptorValue> cached_buffers_desc;
	std::vector<ShaderRecompiler::IR::DescriptorValue> cached_samplers_desc;
	std::vector<uint32_t>                              cached_flattened_srt;
	std::vector<uint32_t>                              cached_user_data;
	CachedStreamUpload                                 cached_srt_upload;
	CachedStreamUpload                                 cached_shader_data_upload;
};

[[nodiscard]] vk::DescriptorType
NativeDescriptorType(ShaderRecompiler::IR::DescriptorBindingKind kind);
[[nodiscard]] vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture,
                                                    uint32_t              element = 0);

template <typename T>
[[nodiscard]] T DecodeNativeDescriptor(const ShaderRecompiler::IR::DescriptorValue& value) {
	static_assert(std::is_trivially_copyable_v<T>);
	static_assert(sizeof(T) % sizeof(uint32_t) == 0);
	T result {};
	EXIT_IF(value.dword_count < sizeof(result) / sizeof(uint32_t));
	std::memcpy(&result, value.dwords.data(), sizeof(result));
	return result;
}

[[nodiscard]] bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor,
                                                   bool r128 = false);
void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DESCRIPTORS_H_
