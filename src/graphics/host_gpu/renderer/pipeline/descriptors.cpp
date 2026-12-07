#include "graphics/host_gpu/renderer/pipeline/descriptors.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fmt/format.h>
#include <limits>
#include <span>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

const bool g_tex_cache_stats_enabled = [] {
	const char* v = std::getenv("KYTY_CACHE_STATS");
	return v != nullptr && v[0] != '\0' && v[0] != '0';
}();

struct TexResolveStats {
	uint64_t total                 = 0;
	uint64_t same_slot_hit         = 0;
	uint64_t cache_hit             = 0;
	uint64_t miss_total            = 0;
	uint64_t miss_epoch_diff       = 0;
	uint64_t miss_clear_keys       = 0;
	uint64_t miss_uncacheable      = 0;
	uint64_t miss_tag_or_evict     = 0;
	uint64_t first_resolve_epoch   = 0;
	bool     have_first_epoch      = false;
	std::chrono::steady_clock::time_point window_start = std::chrono::steady_clock::now();
};

TexResolveStats g_tex_resolve_stats;

void MaybeReportTexResolveStats(uint64_t resolve_epoch) {
	auto& s = g_tex_resolve_stats;
	if (!s.have_first_epoch) {
		s.first_resolve_epoch = resolve_epoch;
		s.have_first_epoch    = true;
	}
	if ((s.total & 4095u) != 0) {
		return;
	}
	const auto now = std::chrono::steady_clock::now();
	const auto elapsed_ms =
	    std::chrono::duration_cast<std::chrono::milliseconds>(now - s.window_start).count();
	if (elapsed_ms < 5000) {
		return;
	}
	const double pct = s.total > 0 ? 100.0 / static_cast<double>(s.total) : 0.0;
	std::printf(
	    "[CacheStats:TexResolve] %.1fs total=%llu same_slot=%.1f%%(%llu) "
	    "cache_hit=%.1f%%(%llu) miss=%.1f%%(%llu) "
	    "miss_why{epoch_diff=%llu clear_keys=%llu tag_evict=%llu uncacheable=%llu} "
	    "resolve_epoch=+%llu\n",
	    static_cast<double>(elapsed_ms) / 1000.0, static_cast<unsigned long long>(s.total),
	    static_cast<double>(s.same_slot_hit) * pct,
	    static_cast<unsigned long long>(s.same_slot_hit),
	    static_cast<double>(s.cache_hit) * pct, static_cast<unsigned long long>(s.cache_hit),
	    static_cast<double>(s.miss_total) * pct, static_cast<unsigned long long>(s.miss_total),
	    static_cast<unsigned long long>(s.miss_epoch_diff),
	    static_cast<unsigned long long>(s.miss_clear_keys),
	    static_cast<unsigned long long>(s.miss_tag_or_evict),
	    static_cast<unsigned long long>(s.miss_uncacheable),
	    static_cast<unsigned long long>(resolve_epoch - s.first_resolve_epoch));
	std::fflush(stdout);
	s              = {};
	s.window_start = now;
}

} // namespace

vk::DescriptorType NativeDescriptorType(BindingKind kind) {
	const auto image_class = ShaderRecompiler::IR::ImageBindingResourceClass(kind);
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Sampled) {
		return vk::DescriptorType::eSampledImage;
	}
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Storage) {
		return vk::DescriptorType::eStorageImage;
	}
	switch (kind) {
		case BindingKind::Samplers: return vk::DescriptorType::eSampler;
		case BindingKind::Buffers:
		case BindingKind::Gds:
		case BindingKind::BdaPagetable:
		case BindingKind::FaultBuffer:
		case BindingKind::FlattenedSrt:
		case BindingKind::ShaderData:
		case BindingKind::SharedMemory: return vk::DescriptorType::eStorageBuffer;
		case BindingKind::Count: EXIT("invalid native descriptor binding kind");
	}
	EXIT("invalid native descriptor binding kind");
}

vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture, uint32_t element) {
	if (!texture.image_id) {
		EXIT_IF(texture.image_view != nullptr || !texture.mip_views.empty());
		return {nullptr, nullptr, vk::ImageLayout::eGeneral};
	}
	vk::ImageView view = nullptr;
	if (texture.mip_views.empty()) {
		if (element == 0u) {
			view = texture.image_view;
		}
	} else if (element < texture.mip_views.size()) {
		view = texture.mip_views[element];
	}
	EXIT_IF(view == nullptr || texture.layout == vk::ImageLayout::eUndefined);
	return {nullptr, view, texture.layout};
}

static Prospero::ImageType TextureType(const ShaderTextureResource& descriptor) {
	const auto type = descriptor.Type();
	return type == Prospero::ImageType::kCube ? Prospero::ImageType::kColor2DArray : type;
}

// 1D textures are 2D images one texel high, so they share 2D surfaces at their address.
static Prospero::ImageType TextureBaseType(Prospero::ImageType type) {
	switch (type) {
		case Prospero::ImageType::kColor1D:
		case Prospero::ImageType::kColor1DArray:
		case Prospero::ImageType::kColor2DArray:
		case Prospero::ImageType::kColor2DMsaa:
		case Prospero::ImageType::kColor2DMsaaArray: return Prospero::ImageType::kColor2D;
		default: return type;
	}
}

static bool IsMultisampledTexture(Prospero::ImageType type) {
	return type == Prospero::ImageType::kColor2DMsaa ||
	       type == Prospero::ImageType::kColor2DMsaaArray;
}

static vk::DescriptorBufferInfo
NativeStorageBuffer(RenderContext& context, const PreparedBindings::BufferSource& source,
                    const ShaderRecompiler::IR::BufferResource& resource, uint32_t& buffer_offset) {
	buffer_offset = 0;

	const auto& [address, size, id] = source;
	if (address == 0 || size == 0) {
		// Null descriptors read zero and drop writes, with or without shader bounds checks.
		return {nullptr, 0, vk::WholeSize};
	}
	const auto& graphics  = context.GetGraphics();
	const auto  alignment = graphics.StorageMinAlignment();
	if (size > graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange) {
		EXIT("storage buffer range is unsupported\n");
	}
	auto [buffer, offset] = context.GetBufferCache().ObtainBuffer(
	    address, size, resource.written,
	    resource.formatted || (resource.read && Config::SyncRawImageBuffersEnabled()), id);
	const auto aligned_offset = Common::AlignDown(offset, alignment);
	const auto adjustment     = offset - aligned_offset;
	const auto max_range      = graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	if (adjustment >= 256 || size > max_range - adjustment) {
		EXIT("storage buffer offset adjustment is unsupported\n");
	}
	buffer_offset = static_cast<uint32_t>(adjustment);
	const vk::DescriptorBufferInfo result {buffer->Handle(), aligned_offset, size + adjustment};
	if (resource.written) {
		context.GetTextureCache().InvalidateMemoryFromGPU(address, size);
	}
	return result;
}

// Reserved and unsupported T# fields must be zero; perf_mod only scales sampler state and the
// mip-stats counter only counts sampling.
static bool IsCanonicalTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	constexpr uint32_t field1_reserved_mask = 1u << 29u;
	constexpr uint32_t field2_reserved_mask = 0xf0003000u;
	const uint32_t     field3_expected = descriptor.DstSelXYZW() |
	                                     (static_cast<uint32_t>(descriptor.BaseLevel()) << 12u) |
	                                     (static_cast<uint32_t>(descriptor.LastLevel()) << 16u) |
	                                     (static_cast<uint32_t>(descriptor.TileMode()) << 20u) |
	                                     (static_cast<uint32_t>(descriptor.Type()) << 28u);
	const uint32_t     field4_expected = descriptor.Depth() | (descriptor.BaseArray5() << 16u);
	const uint32_t     field5_expected = (static_cast<uint32_t>(descriptor.PerfMod5()) << 20u) |
	                                     (uint32_t {descriptor.MipStatsCntEn()} << 25u) |
	                                     (static_cast<uint32_t>(descriptor.MaxMip()) << 4u);
	if ((descriptor.fields[1] & field1_reserved_mask) != 0 ||
	    (descriptor.fields[2] & field2_reserved_mask) != 0 || descriptor.fields[3] != field3_expected) {
		return false;
	}
	if (r128) {
		return descriptor.fields[4] == 0 && descriptor.fields[5] == 0 && descriptor.fields[6] == 0 &&
		       descriptor.fields[7] == 0;
	}
	return descriptor.fields[4] == field4_expected && descriptor.fields[5] == field5_expected;
}

bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	if (!IsCanonicalTextureEncoding(descriptor, r128)) {
		return false;
	}
	if (r128) {
		return true;
	}
	if (descriptor.MsaaDepth() && !IsMultisampledTexture(descriptor.Type())) {
		return false;
	}
	// Bits 0-7 name the mip-stats counter. A clear COMPRESSION_EN disables the metadata and its
	// settings.
	const auto         metadata_control = descriptor.fields[6] & 0x00ffff00u;
	constexpr uint32_t pipe_aligned     = 1u << 19u;
	if (!descriptor.MetaCompress()) {
		return true;
	}
	constexpr uint32_t htile_control = pipe_aligned | 1u << 21u;
	const uint32_t expected_control  = htile_control | (descriptor.MsaaDepth() ? (1u << 10u) : 0u);
	const auto     metadata_addr     = descriptor.MetaAddr() << 8u;
	return metadata_control == expected_control && GuestRange {metadata_addr, 1}.Valid() &&
	       (metadata_addr & 0x7fffu) == 0 &&
	       descriptor.TileMode() == Prospero::TileMode::kDepth;
}

static void ValidateSampledDepthBinding(const ShaderRecompiler::IR::ImageResource& resource,
                                        const ShaderTextureResource& descriptor, const Image& image,
                                        vk::Format view_format, uint64_t size) {
	const bool resource_ok = IsSupportedSampledDepthResource(resource);
	// Comparison sampling changes the host format, not the guest metadata encoding.
	const bool encoding_ok = descriptor.TileMode() != Prospero::TileMode::kDepth ||
	                         IsSupportedDepthTextureEncoding(descriptor, resource.r128);
	const bool view_ok =
	    IsSupportedSampledDepthView(image.info.pixel_format, view_format, descriptor.DstSelXYZW());
	if (resource_ok && encoding_ok && view_ok) {
		return;
	}
	const auto descriptor_pitch =
	    TileGetTexturePitch(descriptor.Format(), static_cast<uint32_t>(descriptor.Width5()) + 1u,
	                        descriptor.TileMode());
	EXIT("unsupported sampled depth image: resource=%d encoding=%d view=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d atomic=%d compare=%d "
	     "guest_format=%u swizzle=0x%03x image_format=%d view_format=%d image_layers=%u "
	     "descriptor_type=%u base_array=%u depth=%u descriptor_pitch=%u target_pitch=%u "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, encoding_ok, view_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.read, resource.written, resource.atomic,
	     resource.depth_compare, static_cast<uint32_t>(descriptor.Format()),
	     descriptor.DstSelXYZW(), static_cast<int>(image.info.pixel_format),
	     static_cast<int>(view_format), image.info.resources.layers,
	     static_cast<uint32_t>(descriptor.Type()), descriptor.BaseArray5(), descriptor.Depth(),
	     descriptor_pitch, image.info.pitch, descriptor.Base40(), size, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

static bool IsSupportedStorageTextureDescriptor(const ShaderRecompiler::IR::ImageResource& resource,
                                                const ShaderTextureResource& descriptor) {
	const auto tile              = descriptor.TileMode();
	const bool is_color_1d       = descriptor.Type() == Prospero::ImageType::kColor1D;
	const bool is_color_1d_array = descriptor.Type() == Prospero::ImageType::kColor1DArray;
	const bool valid_1d_slice =
	    (is_color_1d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_1d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_1d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1D &&
	                   descriptor.Height5() == 0 && valid_1d_slice;
	const bool is_1d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1DArray &&
	    is_color_1d_array && descriptor.Height5() == 0 &&
	    descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_color_2d       = descriptor.Type() == Prospero::ImageType::kColor2D;
	const bool is_color_2d_array = descriptor.Type() == Prospero::ImageType::kColor2DArray;
	const bool valid_2d_slice =
	    (is_color_2d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_2d =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2D && valid_2d_slice;
	// Storage cube coordinates address individual faces, including partial cube views.
	const bool is_cube = resource.cube && descriptor.Type() == Prospero::ImageType::kCube &&
	                     descriptor.Width5() == descriptor.Height5() &&
	                     descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_2d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray &&
	    ((!resource.cube && is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth()) ||
	     is_cube);
	const bool is_3d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D &&
	                   descriptor.Type() == Prospero::ImageType::kColor3D &&
	                   descriptor.BaseArray5() == 0;
	const bool is_2d_msaa =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa &&
	    descriptor.Type() == Prospero::ImageType::kColor2DMsaa && descriptor.Depth() == 0 &&
	    descriptor.BaseArray5() == 0;
	TileTextureBlockLayout tile_layout {};
	bool                   supported_tile = false;
	switch (tile) {
		case Prospero::TileMode::kLinear: supported_tile = true; break;
		case Prospero::TileMode::kDepth:
			supported_tile =
			    !resource.read && !Prospero::IsFmaskTextureFormat(descriptor.Format()) &&
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard256B:
			supported_tile =
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard4KB:
		case Prospero::TileMode::kStandard64KB:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, is_3d, tile_layout);
			break;
		case Prospero::TileMode::kRenderTarget:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		default: break;
	}
	const auto swizzle = descriptor.DstSelXYZW();
	const bool supported_swizzle =
	    IsValidImageSwizzle(swizzle) &&
	    (swizzle == DstSel(4, 5, 6, 7) || !resource.read || resource.atomic);
	// A 4.8 fixed-point MIN_LOD at or below BASE_LEVEL clamps no level of the view.
	return (is_1d || is_1d_array || is_2d || is_2d_array || is_3d || is_2d_msaa) &&
	       supported_tile && descriptor.BaseLevel() <= descriptor.LastLevel() &&
	       descriptor.MinLod() <= descriptor.BaseLevel() * 256u && supported_swizzle &&
	       descriptor.BCSwizzle() == 0 && !descriptor.MsaaDepth();
}

void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size) {
	const auto format        = descriptor.Format();
	const bool resource_ok   = IsSupportedStorageImageResource(resource);
	const bool descriptor_ok = IsSupportedStorageTextureDescriptor(resource, descriptor);
	const bool encoding_ok   = IsCanonicalTextureEncoding(descriptor, resource.r128);
	const bool uint_resource    = resource.numeric_class == Prospero::TextureNumericClass::Uint;
	const bool raw_sint_storage = uint_resource &&
	    ShaderRecompiler::IR::RawSignedStorageFormat(resource, format) != Prospero::BufferFormat::kInvalid;
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	const bool format_ok = resource.atomic
	    ? ShaderRecompiler::IR::IsSupportedAtomicImageFormat(format, resource.atomic64)
	    : raw_sint_storage || (numeric_class != Prospero::TextureNumericClass::Unsupported &&
	                           numeric_class != Prospero::TextureNumericClass::Sint &&
	                           uint_resource == (numeric_class == Prospero::TextureNumericClass::Uint));
	if (resource_ok && descriptor_ok && encoding_ok && format_ok && size != 0) {
		return;
	}
	EXIT("unsupported storage texture: resource=%d descriptor=%d encoding=%d format=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u atomic=%d compare=%d "
	     "base_level=%u last_level=%u max_mip=%u min_lod=%u base_array=%u bc=%u msaa=%d "
	     "depth_tile_bpe=%u swizzle_ok=%d "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " extent=%ux%ux%u type=%u format=%u tile=%u swizzle=0x%03x read=%d written=%d "
	     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, descriptor_ok, encoding_ok, format_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.atomic, resource.depth_compare,
	     descriptor.BaseLevel(), descriptor.LastLevel(), descriptor.MaxMip(), descriptor.MinLod(),
	     descriptor.BaseArray5(), descriptor.BCSwizzle(), descriptor.MsaaDepth(),
	     Prospero::RenderTargetBytesPerElement(format),
	     IsValidImageSwizzle(descriptor.DstSelXYZW()), descriptor.Base40(), size,
	     static_cast<uint32_t>(descriptor.Width5()) + 1u,
	     static_cast<uint32_t>(descriptor.Height5()) + 1u,
	     static_cast<uint32_t>(descriptor.Depth()) + 1u, static_cast<uint32_t>(descriptor.Type()),
	     static_cast<uint32_t>(format), static_cast<uint32_t>(descriptor.TileMode()),
	     descriptor.DstSelXYZW(), resource.read, resource.written, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

// sRGB views decode before filtering; a sampler that skips degamma reads through a UNorm view.
static vk::Format SampledViewFormat(const GraphicContext& graphics, Prospero::BufferFormat format,
                                    vk::Format pixel_format, bool skip_degamma) {
	if (skip_degamma) return SrgbUnormViewFormat(pixel_format);
	switch (format) {
		case Prospero::BufferFormat::k8Srgb:
			return graphics.r8_srgb_views ? vk::Format::eR8Srgb : pixel_format;
		case Prospero::BufferFormat::k8_8Srgb:
			return graphics.r8g8_srgb_views ? vk::Format::eR8G8Srgb : pixel_format;
		default: return pixel_format;
	}
}

// Atomics and raw signed stores use unsigned integer views; sRGB images store through UNorm.
static vk::Format StorageViewFormat(const ShaderRecompiler::IR::ImageResource& resource,
                                    Prospero::BufferFormat format, vk::Format pixel_format) {
	if (resource.atomic64) return vk::Format::eR64Uint;
	if (resource.atomic) return vk::Format::eR32Uint;
	const auto raw_sint_format = ShaderRecompiler::IR::RawSignedStorageFormat(resource, format);
	if (raw_sint_format != Prospero::BufferFormat::kInvalid) return VulkanFormat(raw_sint_format);
	return SrgbUnormViewFormat(pixel_format);
}

static ImageViewInfo TextureViewInfo(const ShaderRecompiler::IR::ImageResource& resource,
                                     const ShaderTextureResource& descriptor, vk::Format format,
                                     const SurfaceFormatInfo& surface_format, bool storage,
                                     uint32_t view_levels, uint32_t image_layers) {
	ImageViewInfo view {};
	view.format      = format;
	view.aspect      = vk::ImageAspectFlagBits::eColor;
	view.base_level  = descriptor.BaseLevel();
	view.level_count = view_levels;
	if (descriptor.MinLod() > descriptor.LastLevel() * 256u) {
		EXIT("texture minimum LOD exceeds last mip level: min_lod=%u last_level=%u\n",
		     descriptor.MinLod(), descriptor.LastLevel());
	}
	const auto base_lod = view.base_level * 256u;
	if (descriptor.MinLod() > base_lod) {
		view.min_lod = descriptor.MinLod() - base_lod;
	}
	view.usage = storage ? vk::ImageUsageFlagBits::eStorage : vk::ImageUsageFlagBits::eSampled;
	view.mapping =
	    storage || resource.conversion_format != Prospero::BufferFormat::kInvalid
	        ? vk::ComponentMapping {}
	        : TextureGetComponentMapping(descriptor.DstSelXYZW(), surface_format.host_to_storage);
	switch (resource.dimension) {
		case ShaderRecompiler::Decoder::ImageDimension::Dim3D:
			view.type        = vk::ImageViewType::e3D;
			view.base_layer  = 0;
			view.layer_count = 1;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaaArray:
			view.type       = vk::ImageViewType::e2DArray;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				EXIT("texture array base layer is out of bounds\n");
			}
			view.layer_count = image_layers - view.base_layer;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa:
			view.type       = vk::ImageViewType::e2D;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				EXIT("texture base layer is out of bounds\n");
			}
			view.layer_count = 1;
			break;
		default: EXIT("unsupported texture view dimension\n");
	}
	return view;
}

static bool MatchTextureMipView(ImageInfo& info, ImageInfo& physical, bool metadata,
                                uint32_t view_levels, uint32_t& base_level) {
	physical.UpdateSize();
	const auto physical_levels = physical.resources.levels;
	const auto same_mip = [&](uint32_t target, uint32_t source) {
		return physical.mip_layout[target] == info.mip_layout[source] &&
		       physical.MipExtent(target) == info.MipExtent(source);
	};
	if (physical.first_tail_level == info.first_tail_level &&
	    physical.tiled_slice_stride == info.tiled_slice_stride &&
	    physical.data.size == info.data.size) {
		bool matches = true;
		for (uint32_t level = 0; level < physical_levels; ++level) {
			matches &= same_mip(level, level);
		}
		if (matches) {
			return true;
		}
	}
	if (metadata ||
	    (info.TransferLayers() > 1 && physical.tiled_slice_stride != info.tiled_slice_stride)) {
		return false;
	}
	// T# addresses the last mip. A view can select the same stored subresources
	// with different mip indices; inaccessible mips need no host representation.
	for (uint32_t base = 0; base + view_levels <= physical_levels; ++base) {
		bool matches = true;
		for (uint32_t i = 0; i < view_levels; ++i) {
			const auto source = base_level + i;
			const auto target = base + i;
			if (!same_mip(target, source) ||
			    (target >= physical.first_tail_level) != (source >= info.first_tail_level)) {
				matches = false;
				break;
			}
		}
		if (matches) {
			info       = std::move(physical);
			base_level = base;
			return true;
		}
	}
	return false;
}

static bool ResolveTextureMipView(ImageInfo& info, uint32_t physical_levels, bool metadata,
                                  uint32_t view_levels, uint32_t& base_level) {
	if (!info.IsTiled()) {
		return false;
	}
	ImageInfo physical = info;
	physical.resources.levels = physical_levels;
	info.UpdateSize();
	// Views entirely past MAX_MIP can address a standalone chain (No Man's Sky)
	// or a mip that fits in the original allocation (ASTRO BOT).
	if (base_level >= physical_levels) {
		const auto mip = info.MipExtent(base_level);
		ImageInfo rebased = physical;
		rebased.extent = {mip.width, mip.height, info.IsVolume() ? mip.depth : 1u};
		rebased.resources.levels = view_levels;
		if (MatchTextureMipView(info, rebased, metadata, view_levels, base_level)) {
			return true;
		}
	}
	return MatchTextureMipView(info, physical, metadata, view_levels, base_level);
}

TextureBinding RenderExecutor::ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                              const ShaderRecompiler::IR::DescriptorValue& value) {
	if (resource.atomic64 && !m_context.GetGraphics().shader_image_int64_atomics_enabled) {
		EXIT("64-bit image atomics require shaderImageInt64Atomics\n");
	}
	auto descriptor = DecodeNativeDescriptor<ShaderTextureResource>(value);
	const bool storage = resource.written;
	if (storage) {
		ValidateStorageImageResource(resource);
	}

	auto& texture_cache = m_context.GetTextureCache();
	if (descriptor.IsNull()) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	// Image heap resolves do not follow the draws that sample them and storage access is not
	// sampling: neither reports samples.
	if (m_lod_stats && descriptor.MipStatsCntEn() && !resource.heap && !storage) {
		auto&         counter = m_mip_stats[descriptor.MipStatsCntId()];
		const uint8_t base    = descriptor.BaseLevel();
		counter.finest_level  = std::min(counter.finest_level, base);
		if (descriptor.MinLod() > base << 8u) {
			counter.clamped = true;
		} else {
			counter.unclamped = true;
		}
	}

	const auto address         = descriptor.Base40();
	const auto width           = static_cast<uint32_t>(descriptor.Width5()) + 1u;
	const auto height          = static_cast<uint32_t>(descriptor.Height5()) + 1u;
	const auto base_level      = descriptor.BaseLevel();
	const auto last_level      = descriptor.LastLevel();
	const auto type            = TextureType(descriptor);
	const bool multisampled    = IsMultisampledTexture(type);
	const auto max_mip         = resource.r128 ? last_level : descriptor.MaxMip();
	const auto physical_levels = multisampled ? 1u : static_cast<uint32_t>(max_mip) + 1u;
	// IMAGE_STORE addresses BASE_LEVEL; only IMAGE_STORE_MIP selects other view mips.
	const bool single_storage_mip =
	    storage && resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic;
	auto view_levels = multisampled || single_storage_mip
	                       ? 1u
	                       : static_cast<uint32_t>(last_level - base_level) + 1u;
	auto levels =
	    multisampled ? 1u : std::max(physical_levels, base_level + view_levels);
	const auto tile       = descriptor.TileMode();
	const bool depth_tile = tile == Prospero::TileMode::kDepth;
	const bool msaa_tile  = depth_tile || tile == Prospero::TileMode::kRenderTarget;
	const bool msaa_array = type == Prospero::ImageType::kColor2DMsaaArray;
	if ((!multisampled && base_level > last_level) ||
	    (multisampled &&
	     (base_level != 0 || last_level == 0 || last_level > 3 || max_mip != last_level ||
	      !msaa_tile || (descriptor.MsaaDepth() && !depth_tile) ||
	      (!msaa_array && (descriptor.Depth() != 0 || descriptor.BaseArray5() != 0))))) {
		EXIT("unsupported texture mip view: base=%u last=%u levels=%u max=%u type=%u tile=%u "
		     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d "
		     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
		     base_level, last_level, levels, descriptor.MaxMip(),
		     static_cast<uint32_t>(descriptor.Type()), static_cast<uint32_t>(tile),
		     static_cast<uint32_t>(resource.resource_class),
		     static_cast<uint32_t>(resource.numeric_class),
		     static_cast<uint32_t>(resource.dimension), static_cast<uint32_t>(resource.mip_mode),
		     resource.read, resource.written, descriptor.fields[0], descriptor.fields[1],
		     descriptor.fields[2], descriptor.fields[3], descriptor.fields[4], descriptor.fields[5],
		     descriptor.fields[6], descriptor.fields[7]);
	}
	const auto samples = multisampled ? 1u << last_level : 1u;
	const auto depth          = static_cast<uint32_t>(descriptor.Depth()) + 1u;
	const auto format         = ShaderRecompiler::IR::ReadsDepthBits(resource)
	                                ? Prospero::BufferFormat::k16UNorm
	                                : descriptor.Format();
	const auto surface_format = TextureGetSurfaceFormatInfo(format);
	const bool sampled_numeric_class =
	    storage || resource.numeric_class ==
	                   Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (!storage && resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
	    !sampled_numeric_class) {
		EXIT("sampled image numeric class mismatch: numeric=%u format=%u addr=0x%016" PRIx64 "\n",
		     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(format), address);
	}

	const bool    volume       = type == Prospero::ImageType::kColor3D;
	const bool    layered      = type == Prospero::ImageType::kColor1DArray ||
	                             type == Prospero::ImageType::kColor2DArray ||
	                             type == Prospero::ImageType::kColor2DMsaaArray;
	auto          image_layers = layered ? depth : 1u;
	// A cube holds six faces even when DEPTH, its last face slice, ends before them (Teardown's
	// sky cube has DEPTH 0).
	if (descriptor.Type() == Prospero::ImageType::kCube) {
		image_layers = std::max(image_layers, 6u);
	}
	auto          view_base    = static_cast<uint32_t>(base_level);
	const auto pixel_format = SampledDepthCompareFormat(format, resource.depth_compare).value_or(surface_format.vk_format);
	const auto view_format =
	    storage ? StorageViewFormat(resource, format, pixel_format) : pixel_format;
	const auto              block_bytes = Prospero::BlockCompressedBytesPerBlock(format);
	TextureCache::ImageDesc desc {};
	desc.info.data         = {address, 0};
	desc.info.pixel_format = pixel_format;
	desc.info.guest_format = format;
	desc.info.type         = TextureBaseType(type);
	desc.info.extent       = {width, height, volume ? depth : 1u};
	desc.info.resources    = {levels, image_layers};
	desc.info.bytes_per_block =
	    block_bytes != 0 ? block_bytes : Prospero::NumBytesPerElement(format);
	desc.info.samples   = samples;
	desc.info.tile_mode = tile;
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		desc.info.metadata.kind = ImageMetadataKind::Dcc;
	}
	if (levels > physical_levels) {
		if (!ResolveTextureMipView(desc.info, physical_levels,
		                           !resource.r128 && descriptor.MetaCompress(), view_levels,
		                           view_base)) {
			// The layout stores no mip past MAX_MIP here, so a view starting in the chain ends at
			// MAX_MIP; dynamic-mip shaders still count mips up to LAST_LEVEL.
			if (base_level >= physical_levels ||
			    resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
				EXIT("unsupported texture mip view changes physical layout: base=%u last=%u "
				     "max=%u extent=%ux%ux%u tile=%u\n",
				     base_level, last_level, max_mip, width, height, depth,
				     static_cast<uint32_t>(tile));
			}
			view_levels                = physical_levels - base_level;
			desc.info.resources.levels = physical_levels;
			desc.info.data.size        = 0;
			desc.info.UpdateSize();
		}
	} else {
		desc.info.UpdateSize();
	}
	// Image heaps keep the descriptors of unmapped textures, which PS5 never samples, whatever
	// their layout.
	if (resource.heap && !m_context.IsMapped(address, desc.info.data.size)) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	const auto alignment = desc.info.DataAlignment();
	EXIT_NOT_IMPLEMENTED(desc.info.data.size == 0 || alignment == 0 ||
	                     (address & (static_cast<uint64_t>(alignment) - 1u)) != 0);
	if (storage) {
		ValidateStorageTexture(resource, descriptor, desc.info.data.size);
	}
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		TileSizeAlign metadata_size {};
		(void)TileGetDccSize(width, height, volume ? depth : image_layers,
		                     desc.info.bytes_per_block, physical_levels, tile, metadata_size,
		                     std::countr_zero(samples));
		desc.info.metadata.range         = {descriptor.MetaAddr() << 8u, metadata_size.size};
		desc.info.metadata.dcc_alpha_msb = descriptor.DccAlphaPos();
	}
	desc.view_info = TextureViewInfo(resource, descriptor, view_format, surface_format, storage,
	                                 view_levels, desc.info.resources.layers);
	desc.view_info.base_level = view_base;
	desc.type = storage ? TextureCache::BindingType::Storage : TextureCache::BindingType::Texture;
	desc.heap = resource.heap;

	auto id = texture_cache.FindImage(desc);
	if (!id) {
		// Another extent at the address holds it; the heap retries once an image is created.
		return {.desc = std::move(desc), .layout = vk::ImageLayout::eGeneral};
	}
	auto*      image               = &texture_cache.GetImage(id);
	const bool stencil_association = static_cast<bool>(image->depth_id);
	if (stencil_association) {
		id    = image->depth_id;
		image = &texture_cache.GetImage(id);
	} else if (image->info.IsDepth()) {
		if (storage) {
			EXIT("depth target cannot be bound as a storage image\n");
		}
		ValidateSampledDepthBinding(resource, descriptor, *image, pixel_format,
		                            desc.info.data.size);
	} else if (storage) {
		ValidateStorageColorView(image->info.pixel_format, view_format, descriptor.DstSelXYZW());
	} else {
		// Set after FindImage, whose metadata clears need the attachment-capable format.
		desc.view_info.format = SampledViewFormat(m_context.GetGraphics(), format, pixel_format,
		                                          resource.skip_degamma);
		(void)SelectSampledColorView(image->info.pixel_format, desc.view_info.format,
		                             descriptor.DstSelXYZW());
	}
	return {id, nullptr, std::move(desc)};
}

static vk::Sampler NativeSampler(RenderContext&                       context,
                                 const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                 uint32_t index,
                                 const ShaderRecompiler::IR::DescriptorValue& value) {
	auto        descriptor = DecodeNativeDescriptor<ShaderSamplerResource>(value);
	const auto& sampler = program.info.samplers[index];
	if (!sampler.depth_compare) {
		descriptor.fields[0] &= ~(0x7u << 12u);
	}
	if (sampler.force_point_filtering) {
		descriptor.SetPointFiltering();
	}
	return context.GetSamplerCache().GetSampler(descriptor, sampler.integer_border);
}

static vk::DescriptorBufferInfo NativeUpload(RenderContext&            context,
                                             std::span<const uint32_t> data) {
	EXIT_IF(data.empty());
	auto&      buffer      = context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	auto*      host_copies = context.GetCommandScheduler().HostCopies();
	const auto bytes       = data.size_bytes();
	if (host_copies != nullptr && buffer.IsCoherent() && GuestGpu::IsGpuThread()) {
		auto [mapped, offset] = buffer.Map(bytes, 256, true);
		host_copies->CopyInline(mapped, data.data(), bytes);
		buffer.Commit();
		return {buffer.Handle(), offset, bytes};
	}
	const auto offset = buffer.Copy(data.data(), bytes, 256);
	return {buffer.Handle(), offset, bytes};
}

static vk::DescriptorBufferInfo NativeUploadCached(RenderContext&            context,
                                                   std::span<const uint32_t> data,
                                                   CachedStreamUpload&       cache) {
	EXIT_IF(data.empty());
	auto&      stream = context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	const auto tick   = context.GetCommandScheduler().CurrentTick();
	const auto h      = XXH3_64bits(data.data(), data.size_bytes());
	if (cache.info.buffer != nullptr && cache.hash == h &&
	    cache.size_bytes == data.size_bytes() && cache.tick == tick &&
	    stream.Position() - cache.stream_pos <= stream.Size() / 8) {
		return cache.info;
	}
	cache.info       = NativeUpload(context, data);
	cache.hash       = h;
	cache.size_bytes = data.size_bytes();
	cache.tick       = tick;
	cache.stream_pos = stream.Position();
	return cache.info;
}

void RenderExecutor::BindImage(ImageId id, bool storage) {
	if (!id) {
		return;
	}
	auto& image = m_context.GetTextureCache().GetImage(id);
	if (image.binding.is_bound) {
		image.binding.force_general |= image.binding.shader_write != storage;
	}
	image.binding.is_bound = true;
	image.binding.shader_write |= storage;
	m_bound_images.push_back(id);
}

void RenderExecutor::BindRenderTarget(ImageId id) {
	auto& image             = m_context.GetTextureCache().GetImage(id);
	image.binding.is_target = true;
	m_bound_images.push_back(id);
}

void RenderExecutor::ResetBindings() {
	for (const auto id: m_bound_images) {
		m_context.GetTextureCache().m_slot_images[id].binding = {};
	}
	m_bound_images.clear();
}

static uint64_t PackImageResourceResolveFlags(const ShaderRecompiler::IR::ImageResource& r) noexcept {
	return (static_cast<uint64_t>(r.resource_class) & 0xfull) |
	       ((static_cast<uint64_t>(r.numeric_class) & 0xfull) << 4u) |
	       ((static_cast<uint64_t>(r.dimension) & 0xfull) << 8u) |
	       ((static_cast<uint64_t>(r.mip_mode) & 0xfull) << 12u) |
	       ((static_cast<uint64_t>(static_cast<uint8_t>(r.conversion_format))) << 16u) |
	       ((static_cast<uint64_t>(static_cast<uint8_t>(r.srgb_decode))) << 24u) |
	       (uint64_t {r.read} << 32u) | (uint64_t {r.written} << 33u) |
	       (uint64_t {r.atomic} << 34u) | (uint64_t {r.atomic64} << 35u) |
	       (uint64_t {r.unfiltered_access_only} << 36u) |
	       (uint64_t {r.sample_access_only} << 37u) | (uint64_t {r.depth_compare} << 38u) |
	       (uint64_t {r.skip_degamma} << 39u) | (uint64_t {r.cube} << 40u) |
	       (uint64_t {r.r128} << 41u) | (uint64_t {r.heap} << 42u);
}

static uint32_t TextureResolveSetIndex(
    uint64_t flags, uint32_t mip_count,
    const ShaderRecompiler::IR::DescriptorValue& value) noexcept {
	auto load_pair = [&](uint32_t idx) -> uint64_t {
		const uint64_t lo = idx < value.dword_count ? value.dwords[idx] : 0u;
		const uint64_t hi = (idx + 1u) < value.dword_count ? value.dwords[idx + 1u] : 0u;
		return lo | (hi << 32u);
	};
	uint64_t h = flags ^ (uint64_t {mip_count} * 0x9e3779b97f4a7c15ull) ^
	             (uint64_t {value.dword_count} * 0xbf58476d1ce4e5b9ull);
	h ^= load_pair(0) * 0x9e3779b97f4a7c15ull;
	h ^= load_pair(2) * 0xbf58476d1ce4e5b9ull;
	h ^= load_pair(4) * 0x94d049bb133111ebull;
	h ^= load_pair(6) * 0x517cc1b727220a95ull;
	h ^= h >> 30u;
	h *= 0xbf58476d1ce4e5b9ull;
	h ^= h >> 27u;
	return static_cast<uint32_t>(h) & (512u - 1u);
}

void RenderExecutor::PrepareBindings(const ShaderStageRuntime& runtime,
                                     PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(!runtime);
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	prepared.runtime = &runtime;
	prepared.gds = {nullptr, 0, VK_WHOLE_SIZE};
	prepared.flattened_srt = {};
	prepared.shader_data_buffer = {};
	prepared.shared_memory = {};
	prepared.images.resize(program.info.images.size());
	prepared.image_sources.resize(program.info.images.size());
	prepared.samplers.clear();
	prepared.shader_data.clear();
	auto& resolve_cache = m_context.GetResolveCache();
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		auto& image = prepared.images[i];
		if (program.info.images[i].heap) {
			image = {};
			continue;
		}
		auto&       source = prepared.image_sources[i];
		const auto& value  = snapshot.images[i];
		if (g_tex_cache_stats_enabled) {
			++g_tex_resolve_stats.total;
			MaybeReportTexResolveStats(resolve_cache.Epoch());
		}
		// ResolveTexture counts mip stats.
		if (m_lod_stats || source.module != runtime.module->id || source.value != value ||
		    !resolve_cache.Reuse(image.image_id, image.desc.stamp)) {
			bool hit = false;
			if (!m_lod_stats && value.dword_count <= 8u) {
				const auto&    resource  = program.info.images[i];
				const uint64_t flags     = PackImageResourceResolveFlags(resource);
				const uint32_t mip_count = resource.mip_count;
				const uint32_t set_idx   = TextureResolveSetIndex(flags, mip_count, value);
				auto&          set       = m_texture_resolve_cache[set_idx];
				const size_t   cmp_bytes = static_cast<size_t>(value.dword_count) * sizeof(uint32_t);
				bool           tag_matched_stale = false;
				bool           stale_epoch_diff  = false;
				for (uint32_t way = 0; way < TEXTURE_RESOLVE_CACHE_WAYS; ++way) {
					const auto& entry = set.ways[way];
					if (entry.image_id && entry.resource_flags == flags &&
					    entry.mip_count == mip_count && entry.dword_count == value.dword_count &&
					    std::memcmp(entry.dwords.data(), value.dwords.data(), cmp_bytes) == 0) {
						if (resolve_cache.Reuse(entry.image_id, entry.desc.stamp)) {
							if (g_tex_cache_stats_enabled) ++g_tex_resolve_stats.cache_hit;
							source                   = {value, runtime.module->id};
							image.image_id           = entry.image_id;
							image.image_view         = entry.image_view;
							image.desc               = entry.desc;
							image.layout             = entry.layout;
							image.mip_views.clear();
							image.view_resolve_epoch = entry.view_resolve_epoch;
							image.view_tex_inv_epoch = entry.view_tex_inv_epoch;
							image.view_draw_window   = entry.view_draw_window;
							image.resolve_cache_slot = static_cast<uint16_t>((set_idx << 1u) | way);
							hit                      = true;
							break;
						}
						tag_matched_stale = true;
						stale_epoch_diff  = (entry.desc.stamp.epoch != resolve_cache.Epoch());
					}
				}
				if (!hit) {
					source       = {value, runtime.module->id};
					auto binding = ResolveTexture(resource, value);
					binding.mip_views.swap(image.mip_views);
					binding.mip_views.clear();
					image                    = std::move(binding);
					image.resolve_cache_slot = UINT16_MAX;
					if (g_tex_cache_stats_enabled) {
						++g_tex_resolve_stats.miss_total;
						if (image.desc.stamp.epoch == 0) {
							++g_tex_resolve_stats.miss_uncacheable;
						} else if (tag_matched_stale) {
							if (stale_epoch_diff) ++g_tex_resolve_stats.miss_epoch_diff;
							else ++g_tex_resolve_stats.miss_clear_keys;
						} else {
							++g_tex_resolve_stats.miss_tag_or_evict;
						}
					}
					if (image.image_id && image.desc.stamp.epoch != 0) {
						const uint32_t way   = set.next_way;
						set.next_way         = static_cast<uint8_t>(way ^ 1u);
						auto& entry          = set.ways[way];
						entry.resource_flags = flags;
						entry.mip_count      = mip_count;
						entry.dword_count    = static_cast<uint8_t>(value.dword_count);
						entry.dwords         = value.dwords;
						entry.image_id       = image.image_id;
						entry.image_view     = nullptr;
						entry.desc           = image.desc;
						entry.layout         = image.layout;
						entry.view_resolve_epoch = 0;
						entry.view_tex_inv_epoch = 0;
						entry.view_draw_window   = 0;
						image.resolve_cache_slot = static_cast<uint16_t>((set_idx << 1u) | way);
					}
				}
			} else {
				source       = {value, runtime.module->id};
				auto binding = ResolveTexture(program.info.images[i], value);
				binding.mip_views.swap(image.mip_views);
				binding.mip_views.clear();
				image                    = std::move(binding);
				image.resolve_cache_slot = UINT16_MAX;
				if (g_tex_cache_stats_enabled) ++g_tex_resolve_stats.miss_total;
			}
		} else if (g_tex_cache_stats_enabled) {
			++g_tex_resolve_stats.same_slot_hit;
		}
		BindImage(image.image_id, image.desc.type == TextureCache::BindingType::Storage);
	}
	prepared.samplers.reserve(program.info.samplers.size());
	for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
		prepared.samplers.push_back(NativeSampler(
		    m_context, program, i, snapshot.samplers[program.info.samplers[i].snapshot_index]));
	}
	prepared.shader_data.reserve(program.bindings.ShaderDataDwords());
	for (const auto reg: program.info.user_data_registers) {
		prepared.shader_data.push_back(snapshot.user_data[reg - program.user_data_base]);
	}
	prepared.shader_data.resize(program.bindings.ShaderDataDwords());
	if (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Gds)] != 0) {
		prepared.gds.buffer = m_context.GetBufferCache().GetGdsBuffer()->Handle();
	}
}

void RenderExecutor::PrepareGraphicsStageBindings(const ShaderStageRuntime& runtime,
                                                  PreparedBindings&         prepared) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(!runtime);
	const auto& program       = runtime.module->info;
	const auto& snapshot      = *runtime.resources;
	auto&       resolve_cache = m_context.GetResolveCache();
	const auto  resolve_epoch = resolve_cache.Epoch();
	const bool  same_module   = (prepared.cached_stage_module_id == runtime.module->id);

	auto&      stream      = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	const auto draw_window = m_context.GetBufferCache().DrawWindow();
	const auto tick        = m_context.GetCommandScheduler().CurrentTick();
	const auto unmap_epoch = m_context.UnmapEpoch();
	const auto buf_epoch   = m_context.GetBufferCache().BufferSetEpoch();
	const bool reuse_buffers =
	    same_module && prepared.cached_buffers_readonly &&
	    prepared.cached_buffers_window == draw_window &&
	    prepared.cached_buffers_tick == tick &&
	    prepared.cached_buffers_unmap_epoch == unmap_epoch &&
	    prepared.cached_stage_buffer_epoch == buf_epoch &&
	    stream.Position() - prepared.cached_buffers_stream_pos <= stream.Size() / 8 &&
	    prepared.cached_buffers_desc == snapshot.buffers &&
	    prepared.cached_flattened_srt == snapshot.flattened_srt &&
	    prepared.cached_user_data == snapshot.user_data;

	bool reuse_images = !m_lod_stats && same_module &&
	                    prepared.cached_stage_resolve_epoch == resolve_epoch &&
	                    prepared.images.size() == program.info.images.size() &&
	                    prepared.image_sources.size() == program.info.images.size();
	if (reuse_images) {
		for (uint32_t i = 0; i < program.info.images.size(); ++i) {
			if (program.info.images[i].heap) continue;
			const auto& src = prepared.image_sources[i];
			const auto& img = prepared.images[i];
			if (src.module != runtime.module->id || src.value != snapshot.images[i] ||
			    (img.image_id && !resolve_cache.Reuse(img.image_id, img.desc.stamp))) {
				reuse_images = false;
				break;
			}
		}
	}

	const bool reuse_samplers = same_module &&
	                            prepared.samplers.size() == program.info.samplers.size() &&
	                            prepared.cached_samplers_desc == snapshot.samplers;

	prepared.runtime            = &runtime;
	prepared.skip_buffer_rebind = reuse_buffers;

	if (reuse_images) {
		for (const auto& img: prepared.images) {
			BindImage(img.image_id, img.desc.type == TextureCache::BindingType::Storage);
		}
	} else {
		prepared.images.resize(program.info.images.size());
		prepared.image_sources.resize(program.info.images.size());
		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			auto& image = prepared.images[i];
			if (program.info.images[i].heap) {
				image = {};
				continue;
			}
			auto&       source = prepared.image_sources[i];
			const auto& value  = snapshot.images[i];
			if (m_lod_stats || source.module != runtime.module->id || source.value != value ||
			    !resolve_cache.Reuse(image.image_id, image.desc.stamp)) {
				bool hit = false;
				if (!m_lod_stats && value.dword_count <= 8u) {
					const auto&    resource  = program.info.images[i];
					const uint64_t flags     = PackImageResourceResolveFlags(resource);
					const uint32_t mip_count = resource.mip_count;
					const uint32_t set_idx   = TextureResolveSetIndex(flags, mip_count, value);
					auto&          set       = m_texture_resolve_cache[set_idx];
					const size_t   cmp_bytes =
					    static_cast<size_t>(value.dword_count) * sizeof(uint32_t);
					for (uint32_t way = 0; way < TEXTURE_RESOLVE_CACHE_WAYS; ++way) {
						const auto& entry = set.ways[way];
						if (entry.image_id && entry.resource_flags == flags &&
						    entry.mip_count == mip_count &&
						    entry.dword_count == value.dword_count &&
						    std::memcmp(entry.dwords.data(), value.dwords.data(), cmp_bytes) ==
						        0 &&
						    resolve_cache.Reuse(entry.image_id, entry.desc.stamp)) {
							source                   = {value, runtime.module->id};
							image.image_id           = entry.image_id;
							image.image_view         = entry.image_view;
							image.desc               = entry.desc;
							image.layout             = entry.layout;
							image.mip_views.clear();
							image.view_resolve_epoch = entry.view_resolve_epoch;
							image.view_tex_inv_epoch = entry.view_tex_inv_epoch;
							image.view_draw_window   = entry.view_draw_window;
							image.resolve_cache_slot =
							    static_cast<uint16_t>((set_idx << 1u) | way);
							hit = true;
							break;
						}
					}
					if (!hit) {
						source       = {value, runtime.module->id};
						auto binding = ResolveTexture(resource, value);
						binding.mip_views.swap(image.mip_views);
						binding.mip_views.clear();
						image                    = std::move(binding);
						image.resolve_cache_slot = UINT16_MAX;
						if (image.image_id && image.desc.stamp.epoch != 0) {
							const uint32_t way       = set.next_way;
							set.next_way             = static_cast<uint8_t>(way ^ 1u);
							auto& entry              = set.ways[way];
							entry.resource_flags     = flags;
							entry.mip_count          = mip_count;
							entry.dword_count        = static_cast<uint8_t>(value.dword_count);
							entry.dwords             = value.dwords;
							entry.image_id           = image.image_id;
							entry.image_view         = nullptr;
							entry.desc               = image.desc;
							entry.layout             = image.layout;
							entry.view_resolve_epoch = 0;
							entry.view_tex_inv_epoch = 0;
							entry.view_draw_window   = 0;
							image.resolve_cache_slot =
							    static_cast<uint16_t>((set_idx << 1u) | way);
						}
					}
				} else {
					source       = {value, runtime.module->id};
					auto binding = ResolveTexture(program.info.images[i], value);
					binding.mip_views.swap(image.mip_views);
					binding.mip_views.clear();
					image                    = std::move(binding);
					image.resolve_cache_slot = UINT16_MAX;
				}
			}
			BindImage(image.image_id, image.desc.type == TextureCache::BindingType::Storage);
		}
	}

	if (!reuse_samplers) {
		prepared.samplers.clear();
		prepared.samplers.reserve(program.info.samplers.size());
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			prepared.samplers.push_back(NativeSampler(
			    m_context, program, i,
			    snapshot.samplers[program.info.samplers[i].snapshot_index]));
		}
		prepared.cached_samplers_desc = snapshot.samplers;
	}

	if (!reuse_buffers) {
		prepared.gds = {
		    program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Gds)] != 0
		        ? m_context.GetBufferCache().GetGdsBuffer()->Handle()
		        : nullptr,
		    0, VK_WHOLE_SIZE};
		prepared.flattened_srt      = {};
		prepared.shader_data_buffer = {};
		prepared.shared_memory      = {};
		prepared.shader_data.clear();
		prepared.shader_data.reserve(program.bindings.ShaderDataDwords());
		for (const auto reg: program.info.user_data_registers) {
			prepared.shader_data.push_back(snapshot.user_data[reg - program.user_data_base]);
		}
		prepared.shader_data.resize(program.bindings.ShaderDataDwords());
	}

	prepared.cached_stage_module_id     = runtime.module->id;
	prepared.cached_stage_resolve_epoch = resolve_epoch;
}

uint64_t RenderExecutor::ClampRangeCached(uint64_t addr, uint64_t req_size, bool span_holes) {
	const auto range_epoch = Libs::LibKernel::Memory::VirtualRangeEpoch();
	if (!span_holes) {
		const uint64_t span_idx =
		    ((addr >> 20u) * 0x9e3779b97f4a7c15ull) >> (64u - COMMITTED_SPAN_BITS);
		auto& span = m_committed_spans[span_idx];
		if (span.epoch == range_epoch && addr >= span.start && addr < span.end) {
			if (req_size <= span.end - addr) {
				return req_size;
			}
			if (span.hit_hole) {
				return span.end - addr;
			}
		}
		for (const auto& large: m_large_committed_spans) {
			if (large.epoch == range_epoch && addr >= large.start && addr < large.end) {
				if (req_size <= large.end - addr) {
					span = large;
					return req_size;
				}
				if (large.hit_hole) {
					span = large;
					return large.end - addr;
				}
			}
		}
		const uint64_t clamped  = Libs::LibKernel::Memory::ClampRangeSize(addr, req_size, false);
		const uint64_t end      = addr + clamped;
		const bool     hit_hole = clamped < req_size;
		if (span.epoch == range_epoch && addr <= span.end && end >= span.start) {
			span.start = std::min(span.start, addr);
			span.end   = std::max(span.end, end);
			span.hit_hole |= hit_hole;
		} else {
			span = {addr, end, range_epoch, hit_hole};
		}
		if (span.end - span.start >= (2ull << 20u)) {
			bool merged = false;
			for (auto& large: m_large_committed_spans) {
				if (large.epoch == range_epoch && span.start <= large.end &&
				    span.end >= large.start) {
					large.start = std::min(large.start, span.start);
					large.end   = std::max(large.end, span.end);
					large.hit_hole |= span.hit_hole;
					merged = true;
					break;
				}
			}
			if (!merged) {
				m_large_committed_spans[m_large_span_cursor] = span;
				m_large_span_cursor =
				    static_cast<uint8_t>((m_large_span_cursor + 1u) & (LARGE_COMMITTED_SPANS - 1u));
			}
		}
		return clamped;
	}
	const uint64_t hash =
	    (addr ^ (req_size * 0x9e3779b97f4a7c15ull) ^ uint64_t {span_holes}) * 0x9e3779b97f4a7c15ull;
	auto& entry = m_clamp_cache[hash >> (64u - CLAMP_CACHE_BITS)];
	if (entry.epoch == range_epoch && entry.address == addr && entry.req_size == req_size &&
	    entry.span_holes == span_holes) {
		return entry.result_size;
	}
	const uint64_t clamped = Libs::LibKernel::Memory::ClampRangeSize(addr, req_size, span_holes);
	entry                  = {addr, req_size, clamped, range_epoch, span_holes};
	return clamped;
}

void RenderExecutor::FindBuffers(std::span<PreparedBindings* const> stages) {
	KYTY_PROFILER_FUNCTION();
	auto& cache = m_context.GetBufferCache();
	for (auto* stage: stages) {
		auto& prepared = *stage;
		if (prepared.skip_buffer_rebind) {
			continue;
		}
		const auto& program  = prepared.runtime->module->info;
		const auto& snapshot = *prepared.runtime->resources;
		const auto& layout   = program.bindings;
		prepared.buffer_sources.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
		if (layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)] == 0) {
			continue;
		}
		for (uint32_t resource = 0; resource < program.info.buffers.size(); ++resource) {
			const auto& metadata = program.info.buffers[resource];
			if (metadata.descriptor_index == UINT32_MAX) continue;
			auto& source = prepared.buffer_sources[metadata.descriptor_index];
			const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
			const auto address = descriptor.Base48();
			auto size = BufferBindingSize(metadata, descriptor);
			if (address == 0 || size == 0) {
				source = {};
				continue;
			}
			if (descriptor.NumRecords() == UINT32_MAX) {
				if (program.info.buffers[resource].written) {
					// Sentinel write ranges end before tables captured by any bound stage.
					for (const auto* reader: stages) {
						for (const auto [read_address, read_size]: reader->runtime->resources->specialization_reads) {
							if (read_size == 0) continue;
							if (read_address > address) {
								size = std::min(size, read_address - address);
							} else if (address - read_address < read_size) {
								EXIT("scalar resource reads overlap a shader buffer write\n");
							}
						}
					}
				}
				//  PPSA15246
				const auto& graphics = m_context.GetGraphics();
				const auto  limit =
				    uint64_t {graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange} -
				    (graphics.StorageMinAlignment() - 1);
				size = ClampRangeCached(
				    address, std::min({size, uint64_t {256} * 1024 * 1024, limit}), false);
			} else if (size >= (uint64_t {1} << 30u)) {
				//  PPSA18026
				// Finite descriptors can span sparse PRT holes; oversized pool windows are mapped
				// in pieces, so they end at their last committed range.
				size = ClampRangeCached(address, size, true);
			}
			source = {address, size, cache.FindBuffer(address, size)};
		}
	}
}

void RenderExecutor::RebindBuffers(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	auto& stream = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	if (prepared.skip_buffer_rebind &&
	    prepared.cached_buffers_tick == m_context.GetCommandScheduler().CurrentTick() &&
	    stream.Position() - prepared.cached_buffers_stream_pos <= stream.Size() / 8) {
		return;
	}
	const auto& program  = prepared.runtime->module->info;
	const auto& snapshot = *prepared.runtime->resources;
	const auto& layout   = program.bindings;

	prepared.buffers.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
	std::fill(prepared.shader_data.begin() + layout.memory_offset_dword,
	          prepared.shader_data.end(), 0);
	auto pack_memory_offset = [&](uint32_t index, uint32_t offset) {
		const auto dword = layout.memory_offset_dword + index / 4u;
		const auto shift = (index % 4u) * 8u;
		prepared.shader_data[dword] |= offset << shift;
	};
	bool any_written = false;
	for (const auto& resource: program.info.buffers) {
		const auto index = resource.descriptor_index;
		if (index == UINT32_MAX) continue;
		any_written |= resource.written;
		uint32_t buffer_offset = 0;
		prepared.buffers[index] = NativeStorageBuffer(m_context, prepared.buffer_sources[index],
		                                              resource, buffer_offset);
		pack_memory_offset(index, buffer_offset);
		// Null bindings allow 0 bytes, not the shared null buffer's 16, so no store reaches it.
		prepared.shader_data[layout.MemorySizeDword() + index] =
		    static_cast<uint32_t>(prepared.buffer_sources[index].size + buffer_offset);
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0) {
		prepared.flattened_srt =
		    NativeUploadCached(m_context, snapshot.flattened_srt, prepared.cached_srt_upload);
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::ShaderData)] != 0) {
		prepared.shader_data_buffer =
		    NativeUploadCached(m_context, prepared.shader_data, prepared.cached_shader_data_upload);
	}
	prepared.cached_buffers_readonly    = !any_written;
	prepared.cached_buffers_window      = m_context.GetBufferCache().DrawWindow();
	prepared.cached_buffers_tick        = m_context.GetCommandScheduler().CurrentTick();
	prepared.cached_buffers_unmap_epoch = m_context.UnmapEpoch();
	prepared.cached_buffers_stream_pos  = stream.Position();
	if (!any_written) {
		prepared.cached_stage_buffer_epoch = m_context.GetBufferCache().BufferSetEpoch();
		prepared.cached_buffers_desc       = snapshot.buffers;
		prepared.cached_flattened_srt      = snapshot.flattened_srt;
		prepared.cached_user_data          = snapshot.user_data;
	}
}

void RenderExecutor::RebindImages(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	const auto& program       = prepared.runtime->module->info;
	const auto& snapshot      = *prepared.runtime->resources;
	auto&       images        = prepared.images;
	auto&       texture_cache = m_context.GetTextureCache();
	const auto  resolve_epoch = m_context.GetResolveCache().Epoch();
	const auto  tex_inv_epoch = texture_cache.InvalidateEpoch();
	const auto  draw_window   = m_context.GetBufferCache().DrawWindow();
	// Acquire each view before a later overlapping descriptor can replace its image.
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		if (!images[i].image_id) continue;
		auto& old_image = texture_cache.m_slot_images[images[i].image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			images[i] = ResolveTexture(program.info.images[i], snapshot.images[i]);
			BindImage(images[i].image_id,
			          images[i].desc.type == TextureCache::BindingType::Storage);
		}
		auto& binding = images[i];
		if (!binding.image_id) continue;
		const auto& resource = program.info.images[i];
		if (resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic &&
		    binding.desc.type == TextureCache::BindingType::Texture &&
		    binding.image_view != nullptr && binding.view_resolve_epoch == resolve_epoch &&
		    binding.view_tex_inv_epoch == tex_inv_epoch &&
		    binding.view_draw_window == draw_window) {
			auto& cur_image = texture_cache.m_slot_images[binding.image_id];
			if (!cur_image.IsCpuDirty() && !cur_image.IsBufferModified()) {
				cur_image.tick_accessed_last = texture_cache.m_gc_tick;
				continue;
			}
		}
		binding.mip_views.clear();
		if (resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
			EXIT_IF(resource.mip_count == 0u ||
			        resource.mip_count != binding.desc.view_info.level_count);
			binding.mip_views.reserve(resource.mip_count);
			for (uint32_t mip = 0; mip < resource.mip_count; mip++) {
				auto desc = binding.desc;
				desc.view_info.base_level += mip;
				desc.view_info.level_count = 1;
				// The shader selects the mip after applying the guest minimum LOD.
				desc.view_info.min_lod = 0;
				binding.mip_views.push_back(texture_cache.FindTexture(binding.image_id, desc));
			}
			binding.image_view = binding.mip_views.front();
		} else {
			binding.image_view = texture_cache.FindTexture(binding.image_id, binding.desc);
			if (binding.desc.type == TextureCache::BindingType::Texture) {
				binding.view_resolve_epoch = resolve_epoch;
				binding.view_tex_inv_epoch = tex_inv_epoch;
				binding.view_draw_window   = draw_window;
				if (binding.resolve_cache_slot != UINT16_MAX) {
					auto& entry =
					    m_texture_resolve_cache[binding.resolve_cache_slot >> 1u]
					        .ways[binding.resolve_cache_slot & 1u];
					if (entry.image_id == binding.image_id &&
					    entry.desc.stamp.epoch == binding.desc.stamp.epoch) {
						entry.image_view         = binding.image_view;
						entry.view_resolve_epoch = resolve_epoch;
						entry.view_tex_inv_epoch = tex_inv_epoch;
						entry.view_draw_window   = draw_window;
					}
				}
			}
		}
	}
}

void RenderExecutor::PrepareGraphicsBindings(std::span<PreparedBindings* const> stages,
                                             DrawTargets&                       targets) {
	bool uses_dma        = false;
	bool uses_image_heap = false;
	FindBuffers(stages);
	for (auto* stage: stages) {
		uses_dma |= stage->runtime->module->info.info.uses_dma;
		uses_image_heap |= stage->runtime->module->info.info.uses_image_heap;
	}
	if (uses_dma) {
		m_context.PrepareBda();
	}
	if (uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	for (auto* stage: stages) {
		RebindImages(*stage);
	}
	auto& cache = m_context.GetTextureCache();
	for (auto& target: std::span {targets.colors, targets.color_count}) {
		EXIT_IF(!target.image_id);
		auto& old_image = cache.m_slot_images[target.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			InvalidateCachedTargets();
			old_image.binding = {};
			target.desc.view_info.base_level = target.guest_mip_level;
			target.desc.view_info.base_layer = target.guest_array_layer;
			target.image_id = cache.FindImage(target.desc);
			BindRenderTarget(target.image_id);
		}
	}
	// A sampled view can grow the depth image into a larger one at the same address.
	if (auto& depth = targets.depth; depth.image_id) {
		auto& old_image = cache.m_slot_images[depth.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			InvalidateCachedTargets();
			old_image.binding = {};
			depth.image_id    = cache.FindImage(depth.desc);
			BindRenderTarget(depth.image_id);
			// Depth found again from a color copy frees the image a binding of this draw holds.
			for (auto* stage: stages) {
				for (const auto& binding: stage->images) {
					const auto* bound = cache.m_slot_images.try_get(binding.image_id);
					if (binding.image_id &&
					    (bound == nullptr || !bound->registered || bound->binding.needs_rebind)) {
						EXIT("TextureCache: depth target rediscovery replaced a bound image\n");
					}
				}
			}
		}
	}
	// Discovery can read back PS5 metadata and submit the scheduler. Reserve draw buffers only
	// after image identities are final; attachment layout transitions follow buffer alias copies.
	for (auto* stage: stages) {
		RebindBuffers(*stage);
	}
}

void RenderExecutor::CommitBindings(CommandBuffer&                     buffer,
                                    vk::PipelineBindPoint              pipeline_bind_point,
                                    const PipelineCache::Pipeline&     pipeline,
                                    std::span<PreparedBindings* const> prepared_bindings) {
	KYTY_PROFILER_FUNCTION();
	size_t                         write_count             = 0;
	size_t                         buffer_descriptor_count = 0;
	size_t                         image_descriptor_count  = 0;
	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	for (const auto* prepared: prepared_bindings) {
		const auto& program = prepared->runtime->module->info;
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto count = program.bindings.descriptor_counts[index];
			++write_count;
			if (index >= ShaderRecompiler::IR::FirstImageBinding &&
			    index <= static_cast<size_t>(BindingKind::Samplers)) {
				image_descriptor_count += count;
			} else {
				buffer_descriptor_count += count;
			}
		}
		EXIT_IF(!(pipeline.push_stages & NativeShaderStage(program.stage)));
	}
	if (pipeline.uses_image_heap) {
		m_context.GetImageHeap().Commit(buffer, pipeline_bind_point, pipeline.pipeline_layout);
	}

	const bool use_compact = buffer.IsAsyncRecording() && write_count > 0;
	CompactDescriptorSpan compact {};
	if (!use_compact) {
		m_descriptor_images.resize(image_descriptor_count);
		m_descriptor_writes.clear();
	}
	size_t                                  write_cursor  = 0;
	size_t                                  buffer_cursor = 0;
	size_t                                  image_cursor  = 0;
	std::array<vk::DescriptorBufferInfo, 2> address_buffers;

	for (auto* prepared: prepared_bindings) {
		const auto& program     = prepared->runtime->module->info;
		auto&       descriptors = *prepared;
		if (descriptors.gds.buffer != nullptr) {
			buffer.EndRendering();
			const auto barrier       = MakeGdsDependency(descriptors.gds.buffer);
			const auto shader_stages = ShaderPipelineStages(NativeShaderStage(program.stage));
			buffer.PipelineBarrier(
			    vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer |
			        vk::PipelineStageFlagBits::eAllGraphics |
			        vk::PipelineStageFlagBits::eComputeShader,
			    shader_stages, vk::DependencyFlags {}, {}, std::span {&barrier, 1}, {});
		}

		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			auto& binding = descriptors.images[i];
			if (!binding.image_id) continue;
			auto& image = m_context.GetTextureCache().GetImage(binding.image_id);
			const auto&                 view = binding.desc.view_info;
			const ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
			                                   view.layer_count};
			const bool storage = binding.desc.type == TextureCache::BindingType::Storage;
			if (image.binding.is_target) {
				const auto layout = image.binding.attachment_layout;
				EXIT_IF(layout == vk::ImageLayout::eUndefined);
				if (image.info.IsDepth()) {
					const auto host_view =
					    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
					EXIT_IF(storage || host_view == image.views.end());
					const auto aspect = host_view->info.aspect;
					if (aspect & ~DepthReadableAspects(layout)) {
						EXIT("sampling a writable depth/stencil attachment aspect\n");
					}
				}
				image.Transit(layout,
				              image.binding.attachment_access | vk::AccessFlagBits2::eShaderRead |
				                  (image.binding.shader_write ? vk::AccessFlagBits2::eShaderWrite
				                                              : vk::AccessFlags2 {}),
				              {}, buffer);
			} else if (image.binding.force_general && !image.info.IsDepth()) {
				const vk::AccessFlags2 storage_access = image.binding.shader_write
				                                            ? vk::AccessFlagBits2::eShaderWrite
				                                            : vk::AccessFlags2 {};
				image.Transit(vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | storage_access, {}, buffer);
			} else if (storage) {
				image.Transit(vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
				              range, buffer);
			} else {
				image.Transit(image.ReadLayout(), vk::AccessFlagBits2::eShaderRead, range, buffer);
			}
			binding.layout = image.backing.state.layout;
		}
		if (program.bindings.UsesPushData()) {
			std::ranges::copy(prepared->shader_data,
			                  push_data.dwords.begin() + program.bindings.push_data_start_dword);
			has_push_data = true;
		}
	}

	if (has_push_data) {
		buffer.PushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0, sizeof(push_data),
		                     push_data.dwords.data());
	}

	if (write_count == 0) {
		return;
	}

	vk::DescriptorSet dst_set = nullptr;
	if (use_compact) {
		if (!pipeline.uses_push_descriptors) {
			dst_set = m_context.GetDescriptorHeap().Commit(pipeline.descriptor_set_layout);
		}
		compact = buffer.BeginCompactDescriptors(
		    pipeline_bind_point, pipeline.pipeline_layout, 0, dst_set,
		    pipeline.uses_push_descriptors, static_cast<uint32_t>(write_count),
		    static_cast<uint32_t>(buffer_descriptor_count),
		    static_cast<uint32_t>(image_descriptor_count));
	}

	for (auto* prepared: prepared_bindings) {
		const auto& program     = prepared->runtime->module->info;
		auto&       descriptors = *prepared;
		std::array<size_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index      = std::countr_zero(mask);
			const auto kind       = static_cast<BindingKind>(index);
			const auto dst_bind   = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
			const auto desc_type  = NativeDescriptorType(kind);
			const auto desc_count = program.bindings.descriptor_counts[index];
			const auto image_start = image_cursor;
			const vk::DescriptorBufferInfo* buf_src = nullptr;
			if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) !=
			    ShaderRecompiler::IR::ImageResourceClass::None) {
				image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = image_start;
				image_cursor += desc_count;
			} else {
				switch (kind) {
					case BindingKind::Buffers:
						buf_src = descriptors.buffers.data();
						break;
					case BindingKind::BdaPagetable:
					case BindingKind::FaultBuffer: {
						auto&       cache      = m_context.GetBufferCache();
						const auto* bda_buffer = kind == BindingKind::BdaPagetable
						                             ? cache.GetBdaPageTableBuffer()
						                             : cache.GetFaultBuffer();
						auto& view = address_buffers[kind == BindingKind::FaultBuffer];
						view = {bda_buffer->Handle(), 0, bda_buffer->Size()};
						buf_src = &view;
						break;
					}
					case BindingKind::FlattenedSrt:
					case BindingKind::ShaderData:
					case BindingKind::SharedMemory:
					case BindingKind::Gds: {
						const vk::DescriptorBufferInfo* view = &descriptors.gds;
						if (kind == BindingKind::FlattenedSrt) {
							view = &descriptors.flattened_srt;
						} else if (kind == BindingKind::ShaderData) {
							view = &descriptors.shader_data_buffer;
						} else if (kind == BindingKind::SharedMemory) {
							view = &descriptors.shared_memory;
						}
						EXIT_IF(view->buffer == nullptr);
						buf_src = view;
						break;
					}
					case BindingKind::Samplers: {
						auto* img_dst = use_compact ? compact.images : m_descriptor_images.data();
						for (const auto sampler: descriptors.samplers) {
							img_dst[image_cursor++] = {sampler, nullptr, vk::ImageLayout::eUndefined};
						}
						break;
					}
					case BindingKind::Count: EXIT("invalid descriptor binding kind");
				}
			}
			if (use_compact) {
				auto& cw            = compact.writes[write_cursor++];
				cw.dst_binding      = dst_bind;
				cw.descriptor_count = desc_count;
				cw.descriptor_type  = static_cast<uint16_t>(desc_type);
				cw.is_buffer        = buf_src != nullptr ? 1 : 0;
				cw.pad              = 0;
				if (buf_src != nullptr) {
					std::memcpy(compact.buffers + buffer_cursor, buf_src,
					            sizeof(vk::DescriptorBufferInfo) * desc_count);
					buffer_cursor += desc_count;
				}
			} else {
				vk::WriteDescriptorSet write {};
				write.dstBinding      = dst_bind;
				write.descriptorType  = desc_type;
				write.descriptorCount = desc_count;
				write.pBufferInfo     = buf_src;
				if (image_cursor != image_start) {
					write.pImageInfo = m_descriptor_images.data() + image_start;
				}
				m_descriptor_writes.push_back(write);
			}
		}
		auto* img_dst = use_compact ? compact.images : m_descriptor_images.data();
		for (uint32_t i = 0; i < program.info.images.size(); ++i) {
			const auto& resource = program.info.images[i];
			const auto& texture  = descriptors.images[i];
			if (resource.heap) continue;
			const auto kind  = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
			const auto start = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] +
			                   resource.descriptor_index;
			for (uint32_t mip = 0; mip < resource.mip_count; ++mip) {
				img_dst[start + mip] = MakeImageInfo(texture, mip);
			}
		}
	}

	if (!use_compact && !m_descriptor_writes.empty()) {
		if (pipeline.uses_push_descriptors) {
			buffer.PushDescriptorSet(pipeline_bind_point, pipeline.pipeline_layout, 0,
			                         m_descriptor_writes);
		} else {
			const auto set = m_context.GetDescriptorHeap().Commit(pipeline.descriptor_set_layout);
			buffer.UpdateAndBindDescriptorSet(pipeline_bind_point, pipeline.pipeline_layout, 0, set,
			                                  m_descriptor_writes);
		}
	}
}

} // namespace Libs::Graphics
