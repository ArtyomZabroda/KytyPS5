#include "graphics/host_gpu/renderer/renderDraw.h"

#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

std::pair<int32_t, uint32_t> ResolveDrawOffsets(uint32_t index_offset,
	                                           const ShaderVertexInputInfo& vs_input_info) {
	auto     vertex_offset   = static_cast<int32_t>(index_offset);
	uint32_t instance_offset = 0;
	if (!vs_input_info.has_dynamic_vertex_fetch) {
		return {vertex_offset, instance_offset};
	}

	EXIT_IF(!vs_input_info.stage);
	const auto& program   = vs_input_info.stage.module->info;
	const auto& resources = *vs_input_info.stage.resources;
	if (index_offset == 0 &&
	    program.info.vertex_offset_sgpr >= static_cast<int32_t>(program.user_data_base)) {
		const auto index =
		    static_cast<uint32_t>(program.info.vertex_offset_sgpr) - program.user_data_base;
		if (index < resources.user_data.size()) {
			vertex_offset = static_cast<int32_t>(resources.user_data[index]);
		}
	}
	if (program.info.instance_offset_sgpr >= static_cast<int32_t>(program.user_data_base)) {
		const auto index =
		    static_cast<uint32_t>(program.info.instance_offset_sgpr) - program.user_data_base;
		if (index < resources.user_data.size()) {
			instance_offset = resources.user_data[index];
		}
	}

	return {vertex_offset, instance_offset};
}

namespace {

template <typename VkHppHandle>
uint64_t VkHandleBits(VkHppHandle h) {
	return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(static_cast<typename VkHppHandle::CType>(h)));
}

uint64_t HashU64Span(std::span<const uint64_t> words, uint64_t seed = 0) {
	return words.empty() ? seed : XXH3_64bits_withSeed(words.data(), words.size_bytes(), seed);
}

uint64_t HashU32Span(std::span<const uint32_t> words, uint64_t seed = 0) {
	return words.empty() ? seed : XXH3_64bits_withSeed(words.data(), words.size_bytes(), seed);
}

uint64_t HashBuffers(const std::vector<vk::DescriptorBufferInfo>& bufs) {
	uint64_t h = 0x9e3779b97f4a7c15ull ^ bufs.size();
	for (const auto& b: bufs) {
		const std::array<uint64_t, 3> words {VkHandleBits(b.buffer), b.offset, b.range};
		h = HashU64Span(words, h);
	}
	return h;
}

uint64_t HashImages(const std::vector<TextureBinding>& imgs) {
	uint64_t h = 0xbf58476d1ce4e5b9ull ^ imgs.size();
	for (const auto& img: imgs) {
		const std::array<uint64_t, 3> words {
		    static_cast<uint64_t>(img.image_id.index),
		    VkHandleBits(img.image_view),
		    static_cast<uint64_t>(img.layout),
		};
		h = HashU64Span(words, h);
	}
	return h;
}

uint64_t HashSamplers(const std::vector<vk::Sampler>& samplers) {
	uint64_t h = 0x94d049bb133111ebull ^ samplers.size();
	for (const auto& s: samplers) {
		const uint64_t w = VkHandleBits(s);
		h                = XXH3_64bits_withSeed(&w, sizeof(w), h);
	}
	return h;
}

uint64_t HashStageBindings(const PreparedBindings& pb) {
	if (pb.runtime == nullptr || pb.runtime->module == nullptr || pb.runtime->resources == nullptr) {
		return 0;
	}
	const std::array<uint64_t, 6> parts {
	    pb.runtime->module->id,
	    HashBuffers(pb.buffers),
	    HashImages(pb.images),
	    HashSamplers(pb.samplers),
	    HashU32Span(pb.runtime->resources->flattened_srt),
	    HashU32Span(pb.shader_data),
	};
	return HashU64Span(parts);
}

uint64_t HashRenderState(const RenderState& rs) {
	uint64_t h = 0x517cc1b727220a95ull;
	const std::array<uint32_t, 4> dims {rs.width, rs.height, rs.num_layers, rs.num_color_attachments};
	h = HashU32Span(dims, h);
	auto hash_att = [&](const RenderAttachment& a) {
		const std::array<uint64_t, 5> words {
		    VkHandleBits(a.image_view),
		    static_cast<uint64_t>(a.image_layout),
		    a.clear_value[0],
		    a.clear_value[1],
		    (uint64_t {a.has_depth} << 0u) | (uint64_t {a.depth_clear} << 1u) |
		        (uint64_t {a.has_stencil} << 2u) | (uint64_t {a.stencil_clear} << 3u),
		};
		h = HashU64Span(words, h);
	};
	for (uint32_t i = 0; i < rs.num_color_attachments; ++i) {
		hash_att(rs.color_attachments[i]);
	}
	hash_att(rs.depth_stencil_attachment);
	return h;
}

struct DrawReuseTelemetry {
	struct PrevDraw {
		bool     valid          = false;
		uint64_t draw_window    = 0;
		uint64_t tick           = 0;
		uint64_t rendering_hash = 0;
		uint64_t rt_ids_hash    = 0;
		uint64_t vs_mod         = 0;
		uint64_t ps_mod         = 0;
		uint64_t pipeline       = 0;
		uint64_t vs_udata       = 0;
		uint64_t ps_udata       = 0;
		uint64_t vs_srt         = 0;
		uint64_t ps_srt         = 0;
		uint64_t shader_data    = 0;
		uint64_t vb_exact       = 0;
		uint64_t vb_handles     = 0;
		uint64_t ib_handle      = 0;
		uint64_t ib_exact       = 0;
		uint64_t vs_bufs        = 0;
		uint64_t ps_bufs        = 0;
		uint64_t vs_imgs        = 0;
		uint64_t ps_imgs        = 0;
		uint64_t vs_bind        = 0;
		uint64_t ps_bind        = 0;
	};

	int      current_frame     = -1;
	uint64_t frames_accum      = 0;
	uint64_t total_draws       = 0;
	uint64_t pair_draws        = 0;
	uint64_t indexed_draws     = 0;
	uint64_t indirect_draws    = 0;
	uint64_t mesh_draws        = 0;
	uint64_t push_desc_draws   = 0;
	uint64_t image_heap_draws  = 0;
	uint64_t window_changes    = 0;
	uint64_t tick_changes      = 0;
	uint64_t same_window       = 0;
	uint64_t same_rendering    = 0;
	uint64_t same_rt_ids       = 0;
	uint64_t same_vs_prog      = 0;
	uint64_t same_ps_prog      = 0;
	uint64_t same_pipeline     = 0;
	uint64_t same_vs_udata     = 0;
	uint64_t same_ps_udata     = 0;
	uint64_t same_vs_srt       = 0;
	uint64_t same_ps_srt       = 0;
	uint64_t same_shader_data  = 0;
	uint64_t same_vb_exact     = 0;
	uint64_t same_vb_handles   = 0;
	uint64_t same_ib_handle    = 0;
	uint64_t same_ib_exact     = 0;
	uint64_t same_vs_bufs      = 0;
	uint64_t same_ps_bufs      = 0;
	uint64_t same_vs_imgs      = 0;
	uint64_t same_ps_imgs      = 0;
	uint64_t same_all_bindings = 0;

	// Within-frame cardinality sets (cleared each frame, summed into *_accum).
	std::unordered_set<uint64_t> frame_pipelines;
	std::unordered_set<uint64_t> frame_vs_progs;
	std::unordered_set<uint64_t> frame_ps_progs;
	std::unordered_set<uint64_t> frame_vs_binds;
	std::unordered_set<uint64_t> frame_ps_binds;
	std::unordered_set<uint64_t> frame_full_binds;
	std::unordered_set<uint64_t> frame_buf_ranges;
	std::unordered_set<uint64_t> frame_buf_handles;
	std::unordered_set<uint64_t> frame_tex_views;
	uint64_t                     frame_buf_binds_total = 0;
	uint64_t                     frame_tex_binds_total = 0;

	uint64_t uniq_pipelines_accum   = 0;
	uint64_t uniq_vs_progs_accum    = 0;
	uint64_t uniq_ps_progs_accum    = 0;
	uint64_t uniq_vs_binds_accum    = 0;
	uint64_t uniq_ps_binds_accum    = 0;
	uint64_t uniq_full_binds_accum  = 0;
	uint64_t uniq_buf_ranges_accum  = 0;
	uint64_t uniq_buf_handles_accum = 0;
	uint64_t uniq_tex_views_accum   = 0;
	uint64_t total_buf_binds_accum  = 0;
	uint64_t total_tex_binds_accum  = 0;

	PrevDraw prev;

	void FlushFrameCardinality() {
		if (current_frame < 0) {
			return;
		}
		frames_accum++;
		uniq_pipelines_accum += frame_pipelines.size();
		uniq_vs_progs_accum += frame_vs_progs.size();
		uniq_ps_progs_accum += frame_ps_progs.size();
		uniq_vs_binds_accum += frame_vs_binds.size();
		uniq_ps_binds_accum += frame_ps_binds.size();
		uniq_full_binds_accum += frame_full_binds.size();
		uniq_buf_ranges_accum += frame_buf_ranges.size();
		uniq_buf_handles_accum += frame_buf_handles.size();
		uniq_tex_views_accum += frame_tex_views.size();
		total_buf_binds_accum += frame_buf_binds_total;
		total_tex_binds_accum += frame_tex_binds_total;

		frame_pipelines.clear();
		frame_vs_progs.clear();
		frame_ps_progs.clear();
		frame_vs_binds.clear();
		frame_ps_binds.clear();
		frame_full_binds.clear();
		frame_buf_ranges.clear();
		frame_buf_handles.clear();
		frame_tex_views.clear();
		frame_buf_binds_total = 0;
		frame_tex_binds_total = 0;
	}

	void PrintAndReset() {
		const double f = static_cast<double>(frames_accum);
		const double d = static_cast<double>(total_draws);
		const double p = pair_draws > 0 ? static_cast<double>(pair_draws) : 1.0;
		auto         pct = [](uint64_t n, double denom) { return 100.0 * static_cast<double>(n) / denom; };

		std::printf(
		    "\n[DrawReuseTelemetry] frames=%llu draws/frame=%.1f (indexed=%.1f%% indirect=%.1f%% "
		    "mesh=%.1f%% push_desc=%.1f%% image_heap=%.1f%%) windows/frame=%.1f submits/frame=%.1f\n"
		    "  Consecutive reuse: same_win=%.1f%% same_rendering=%.1f%% same_rt_ids=%.1f%% "
		    "same_vs=%.1f%% same_ps=%.1f%% same_pipe=%.1f%%\n"
		    "  Consecutive data : same_vs_udata=%.1f%% same_ps_udata=%.1f%% "
		    "same_vs_srt=%.1f%% same_ps_srt=%.1f%% same_shdata=%.1f%%\n"
		    "  Consecutive geom : same_vb_exact=%.1f%% same_vb_handles=%.1f%% "
		    "same_ib_handle=%.1f%% same_ib_exact=%.1f%%\n"
		    "  Consecutive desc : same_vs_bufs=%.1f%% same_ps_bufs=%.1f%% "
		    "same_vs_imgs=%.1f%% same_ps_imgs=%.1f%% same_all_bind=%.1f%%\n"
		    "  Frame cardinality: uniq_pipe=%.1f uniq_vs=%.1f uniq_ps=%.1f "
		    "uniq_vs_bind=%.1f uniq_ps_bind=%.1f uniq_full_bind=%.1f\n"
		    "  Resource reuse   : buf_binds/frame=%.1f uniq_buf_ranges=%.1f uniq_buf_handles=%.1f | "
		    "tex_binds/frame=%.1f uniq_tex_views=%.1f\n",
		    static_cast<unsigned long long>(frames_accum), d / f, pct(indexed_draws, d),
		    pct(indirect_draws, d), pct(mesh_draws, d), pct(push_desc_draws, d),
		    pct(image_heap_draws, d), static_cast<double>(window_changes) / f,
		    static_cast<double>(tick_changes) / f, pct(same_window, p), pct(same_rendering, p),
		    pct(same_rt_ids, p), pct(same_vs_prog, p), pct(same_ps_prog, p), pct(same_pipeline, p),
		    pct(same_vs_udata, p), pct(same_ps_udata, p), pct(same_vs_srt, p), pct(same_ps_srt, p),
		    pct(same_shader_data, p), pct(same_vb_exact, p), pct(same_vb_handles, p),
		    pct(same_ib_handle, p), pct(same_ib_exact, p), pct(same_vs_bufs, p),
		    pct(same_ps_bufs, p), pct(same_vs_imgs, p), pct(same_ps_imgs, p),
		    pct(same_all_bindings, p), static_cast<double>(uniq_pipelines_accum) / f,
		    static_cast<double>(uniq_vs_progs_accum) / f,
		    static_cast<double>(uniq_ps_progs_accum) / f,
		    static_cast<double>(uniq_vs_binds_accum) / f,
		    static_cast<double>(uniq_ps_binds_accum) / f,
		    static_cast<double>(uniq_full_binds_accum) / f,
		    static_cast<double>(total_buf_binds_accum) / f,
		    static_cast<double>(uniq_buf_ranges_accum) / f,
		    static_cast<double>(uniq_buf_handles_accum) / f,
		    static_cast<double>(total_tex_binds_accum) / f,
		    static_cast<double>(uniq_tex_views_accum) / f);
		std::fflush(stdout);

		frames_accum = total_draws = pair_draws = indexed_draws = indirect_draws = mesh_draws = 0;
		push_desc_draws = image_heap_draws = window_changes = tick_changes = same_window = 0;
		same_rendering = same_rt_ids = same_vs_prog = same_ps_prog = same_pipeline = 0;
		same_vs_udata = same_ps_udata = same_vs_srt = same_ps_srt = same_shader_data = 0;
		same_vb_exact = same_vb_handles = same_ib_handle = same_ib_exact = 0;
		same_vs_bufs = same_ps_bufs = same_vs_imgs = same_ps_imgs = same_all_bindings = 0;
		uniq_pipelines_accum = uniq_vs_progs_accum = uniq_ps_progs_accum = 0;
		uniq_vs_binds_accum = uniq_ps_binds_accum = uniq_full_binds_accum = 0;
		uniq_buf_ranges_accum = uniq_buf_handles_accum = uniq_tex_views_accum = 0;
		total_buf_binds_accum = total_tex_binds_accum = 0;
	}

	template <typename DrawCallInfoT, typename PreparedVertexBuffersT, typename PreparedIndexBufferT>
	void RecordDraw(const CommandBuffer& buffer, const DrawCallInfoT& draw,
	                const DrawRenderState& state, const DrawTargets& targets,
	                const RenderState& rendering, const PipelineCache::Pipeline& pipeline,
	                const PreparedBindings& vs_pb, const PreparedBindings& ps_pb,
	                const PreparedVertexBuffersT& vertex_bindings,
	                const PreparedIndexBufferT& index_binding, bool mesh_active, bool indirect) {
		auto&      ctx         = buffer.GetContext();
		const int  frame_num   = ctx.GetGpu().GetFrameNum();
		const auto draw_window = ctx.GetBufferCache().DrawWindow();
		const auto tick        = ctx.GetCommandScheduler().CurrentTick();

		if (frame_num != current_frame) {
			FlushFrameCardinality();
			current_frame = frame_num;
			if (frames_accum >= 60 && total_draws > 0) {
				PrintAndReset();
			}
		}

		total_draws++;
		if (draw.indexed) indexed_draws++;
		if (indirect) indirect_draws++;
		if (mesh_active) mesh_draws++;
		if (pipeline.uses_push_descriptors) push_desc_draws++;
		if (pipeline.uses_image_heap) image_heap_draws++;

		const uint64_t rendering_hash = HashRenderState(rendering);
		uint64_t       rt_ids_hash    = static_cast<uint64_t>(targets.color_count);
		for (uint32_t i = 0; i < targets.color_count; ++i) {
			const uint64_t idv = targets.colors[i].image_id.index;
			rt_ids_hash        = XXH3_64bits_withSeed(&idv, sizeof(idv), rt_ids_hash);
		}
		const uint64_t depth_idv = targets.depth.image_id.index;
		rt_ids_hash              = XXH3_64bits_withSeed(&depth_idv, sizeof(depth_idv), rt_ids_hash);

		const uint64_t vs_mod = vs_pb.runtime && vs_pb.runtime->module ? vs_pb.runtime->module->id : 0;
		const uint64_t ps_mod =
		    state.ps_active && ps_pb.runtime && ps_pb.runtime->module ? ps_pb.runtime->module->id : 0;
		const uint64_t pipe_h = VkHandleBits(pipeline.pipeline);

		const uint64_t vs_udata =
		    vs_pb.runtime && vs_pb.runtime->resources ? HashU32Span(vs_pb.runtime->resources->user_data) : 0;
		const uint64_t ps_udata =
		    state.ps_active && ps_pb.runtime && ps_pb.runtime->resources
		        ? HashU32Span(ps_pb.runtime->resources->user_data)
		        : 0;
		const uint64_t vs_srt =
		    vs_pb.runtime && vs_pb.runtime->resources
		        ? HashU32Span(vs_pb.runtime->resources->flattened_srt)
		        : 0;
		const uint64_t ps_srt =
		    state.ps_active && ps_pb.runtime && ps_pb.runtime->resources
		        ? HashU32Span(ps_pb.runtime->resources->flattened_srt)
		        : 0;
		const std::array<uint64_t, 2> sh_parts {
		    HashU32Span(vs_pb.shader_data),
		    state.ps_active ? HashU32Span(ps_pb.shader_data) : 0,
		};
		const uint64_t sh_data_h = HashU64Span(sh_parts);

		uint64_t vb_handles = vertex_bindings.count;
		uint64_t vb_exact   = vertex_bindings.count;
		if (!mesh_active) {
			for (uint32_t i = 0; i < vertex_bindings.count; ++i) {
				const uint64_t bh = VkHandleBits(vertex_bindings.buffers[i]);
				vb_handles        = XXH3_64bits_withSeed(&bh, sizeof(bh), vb_handles);
				const std::array<uint64_t, 3> w {bh, vertex_bindings.offsets[i], vertex_bindings.sizes[i]};
				vb_exact = HashU64Span(w, vb_exact);
			}
		}

		const std::array<uint64_t, 2> ib_h_words {
		    VkHandleBits(index_binding.buffer),
		    static_cast<uint64_t>(index_binding.type),
		};
		const uint64_t ib_handle = HashU64Span(ib_h_words);
		const std::array<uint64_t, 3> ib_e_words {
		    ib_h_words[0],
		    index_binding.offset,
		    ib_h_words[1],
		};
		const uint64_t ib_exact = HashU64Span(ib_e_words);

		const uint64_t vs_bufs = HashBuffers(vs_pb.buffers);
		const uint64_t ps_bufs = state.ps_active ? HashBuffers(ps_pb.buffers) : 0;
		const uint64_t vs_imgs = HashImages(vs_pb.images);
		const uint64_t ps_imgs = state.ps_active ? HashImages(ps_pb.images) : 0;
		const uint64_t vs_bind = HashStageBindings(vs_pb);
		const uint64_t ps_bind = state.ps_active ? HashStageBindings(ps_pb) : 0;

		if (prev.valid) {
			pair_draws++;
			if (draw_window != prev.draw_window) {
				window_changes++;
			} else {
				same_window++;
			}
			if (tick != prev.tick) {
				tick_changes++;
			}
			if (rendering_hash == prev.rendering_hash) same_rendering++;
			if (rt_ids_hash == prev.rt_ids_hash) same_rt_ids++;
			const bool s_vs = vs_mod != 0 && vs_mod == prev.vs_mod;
			const bool s_ps = ps_mod == prev.ps_mod;
			const bool s_p  = pipe_h == prev.pipeline;
			if (s_vs) same_vs_prog++;
			if (s_ps) same_ps_prog++;
			if (s_p) same_pipeline++;
			if (s_vs && vs_udata == prev.vs_udata) same_vs_udata++;
			if (s_ps && ps_udata == prev.ps_udata) same_ps_udata++;
			if (s_vs && vs_srt == prev.vs_srt) same_vs_srt++;
			if (s_ps && ps_srt == prev.ps_srt) same_ps_srt++;
			if (sh_data_h == prev.shader_data) same_shader_data++;
			if (!mesh_active && vb_exact == prev.vb_exact) same_vb_exact++;
			if (!mesh_active && vb_handles == prev.vb_handles) same_vb_handles++;
			if (draw.indexed && ib_handle == prev.ib_handle) same_ib_handle++;
			if (draw.indexed && ib_exact == prev.ib_exact) same_ib_exact++;
			const bool s_vb = vs_bufs == prev.vs_bufs;
			const bool s_pb = ps_bufs == prev.ps_bufs;
			const bool s_vi = vs_imgs == prev.vs_imgs;
			const bool s_pi = ps_imgs == prev.ps_imgs;
			if (s_vb) same_vs_bufs++;
			if (s_pb) same_ps_bufs++;
			if (s_vi) same_vs_imgs++;
			if (s_pi) same_ps_imgs++;
			if (s_p && s_vb && s_pb && s_vi && s_pi && vs_srt == prev.vs_srt &&
			    ps_srt == prev.ps_srt && sh_data_h == prev.shader_data) {
				same_all_bindings++;
			}
		}

		prev = {
		    .valid          = true,
		    .draw_window    = draw_window,
		    .tick           = tick,
		    .rendering_hash = rendering_hash,
		    .rt_ids_hash    = rt_ids_hash,
		    .vs_mod         = vs_mod,
		    .ps_mod         = ps_mod,
		    .pipeline       = pipe_h,
		    .vs_udata       = vs_udata,
		    .ps_udata       = ps_udata,
		    .vs_srt         = vs_srt,
		    .ps_srt         = ps_srt,
		    .shader_data    = sh_data_h,
		    .vb_exact       = vb_exact,
		    .vb_handles     = vb_handles,
		    .ib_handle      = ib_handle,
		    .ib_exact       = ib_exact,
		    .vs_bufs        = vs_bufs,
		    .ps_bufs        = ps_bufs,
		    .vs_imgs        = vs_imgs,
		    .ps_imgs        = ps_imgs,
		    .vs_bind        = vs_bind,
		    .ps_bind        = ps_bind,
		};

		// Within-frame cardinality.
		frame_pipelines.insert(pipe_h);
		if (vs_mod != 0) frame_vs_progs.insert(vs_mod);
		if (ps_mod != 0) frame_ps_progs.insert(ps_mod);
		frame_vs_binds.insert(vs_bind);
		if (state.ps_active) frame_ps_binds.insert(ps_bind);
		const std::array<uint64_t, 3> full_parts {pipe_h, vs_bind, ps_bind};
		frame_full_binds.insert(HashU64Span(full_parts));

		auto record_stage_res = [&](const PreparedBindings& pb) {
			for (const auto& bs: pb.buffer_sources) {
				if (bs.address == 0 || bs.size == 0) continue;
				frame_buf_binds_total++;
				const std::array<uint64_t, 2> r {bs.address, bs.size};
				frame_buf_ranges.insert(HashU64Span(r));
			}
			for (const auto& b: pb.buffers) {
				if (b.buffer != nullptr) frame_buf_handles.insert(VkHandleBits(b.buffer));
			}
			for (const auto& img: pb.images) {
				if (!img.image_id) continue;
				frame_tex_binds_total++;
				if (img.image_view != nullptr) frame_tex_views.insert(VkHandleBits(img.image_view));
			}
		};
		record_stage_res(vs_pb);
		if (state.ps_active) record_stage_res(ps_pb);
		if (!mesh_active) {
			for (uint32_t i = 0; i < vertex_bindings.count; ++i) {
				if (vertex_bindings.buffers[i] == nullptr) continue;
				frame_buf_binds_total++;
				const uint64_t bh = VkHandleBits(vertex_bindings.buffers[i]);
				frame_buf_handles.insert(bh);
				const std::array<uint64_t, 3> r {bh, vertex_bindings.offsets[i], vertex_bindings.sizes[i]};
				frame_buf_ranges.insert(HashU64Span(r));
			}
		}
		if (draw.indexed && index_binding.buffer != nullptr) {
			frame_buf_binds_total++;
			const uint64_t bh = VkHandleBits(index_binding.buffer);
			frame_buf_handles.insert(bh);
			const std::array<uint64_t, 3> r {bh, index_binding.offset, static_cast<uint64_t>(index_binding.type)};
			frame_buf_ranges.insert(HashU64Span(r));
		}
	}
};

DrawReuseTelemetry g_draw_reuse_telemetry;
const bool         g_draw_reuse_telemetry_enabled = [] {
	const char* env = std::getenv("KYTY_DRAW_TELEMETRY");
	return env != nullptr && std::strcmp(env, "0") != 0;
}();

} // namespace

static std::atomic<uint32_t> g_draw_state_log_count   = 0;
static std::atomic<uint32_t> g_draw_input_log_count   = 0;
static std::atomic<uint32_t> g_mrt_state_log_count    = 0;

static std::atomic<uint32_t> g_framebuffer_skip_log_count = 0;

static float ConvertPolygonOffsetConstantFactor(float guest_factor, const HW::PolyOffset& offset,
                                                vk::Format host_depth_format) {
	if (offset.db_is_float_fmt) {
		return guest_factor;
	}

	int host_depth_bits = 0;
	switch (host_depth_format) {
		case vk::Format::eD16Unorm:
		case vk::Format::eD16UnormS8Uint: host_depth_bits = 16; break;
		case vk::Format::eD24UnormS8Uint: host_depth_bits = 24; break;
		default:
			// A fixed-point guest bias cannot be represented exactly by a floating-point host
			// attachment without VK_EXT_depth_bias_control.
			return guest_factor;
	}
	return std::ldexp(guest_factor, host_depth_bits + offset.neg_num_db_bits);
}

static const char* RenderColorTypeName(const RenderColorInfo& color) {
	return color.image_id ? "RenderTexture" : "NoColorOutput";
}

static void LogFramebufferSkip(const char* draw_name, const RenderDepthInfo& depth,
                               const CommandBuffer& buffer, uint32_t index_count, uint32_t flags) {
	const auto& ctx  = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	if (!graphics_debug_dump_enabled()) {
		return;
	}

	auto log_id = g_framebuffer_skip_log_count.fetch_add(1, std::memory_order_relaxed);
	if (log_id >= 128) {
		return;
	}

	LOGF("DrawFramebufferSkip[%u]: %s depth_format=%s depth_image=%s depth_vaddr_num=%d "
	     "target_mask=0x%08" PRIx32 " prim=%u index_count=%u flags=0x%08" PRIx32 "\n",
	     log_id, draw_name, vk::to_string(depth.desc.view_info.format).c_str(),
	     depth.image_id ? "yes" : "no",
	     static_cast<int>(!depth.desc.info.data.Empty()) +
	         static_cast<int>(depth.desc.info.HasStencil()),
	     ctx.GetRenderTargetMask(), static_cast<uint32_t>(ucfg.GetPrimType()), index_count, flags);
}

static void LogMrtState(const char* draw_name, const CommandBuffer& buffer,
                        const ShaderPixelInputInfo& ps_input_info) {
	const auto& ctx            = buffer.GetRegisters();
	const auto& sh_regs        = ctx.GetShaderRegisters();
	const auto  rt_mask        = ctx.GetRenderTargetMask();
	const auto  cb_shader_mask = sh_regs.m_cbShaderMask;
	const auto& bc0            = ctx.GetBlendControl(0);

	auto log_id = g_mrt_state_log_count.fetch_add(1);
	if (log_id >= 32) {
		return;
	}

	LOGF("MrtState[%u]: %s rt_mask=0x%08" PRIx32 " cb_shader_mask=0x%08" PRIx32
	     " blend0=%s src=%u dst=%u alpha_src=%u alpha_dst=%u sep_alpha=%s\n",
	     log_id, draw_name, rt_mask, cb_shader_mask, bc0.enable ? "true" : "false",
	     bc0.color_srcblend, bc0.color_destblend, bc0.alpha_srcblend, bc0.alpha_destblend,
	     bc0.separate_alpha_blend ? "true" : "false");

	for (uint32_t i = 0; i < 8; i++) {
		const auto& rt  = ctx.GetRenderTarget(i);
		const auto& bc  = ctx.GetBlendControl(i);
		const auto  ctm = (rt_mask >> (i * 4u)) & 0x0fu;
		const auto  csm = (cb_shader_mask >> (i * 4u)) & 0x0fu;

		if (rt.base.addr == 0 && ps_input_info.target_output_mode[i] == 0 && ctm == 0 && csm == 0 &&
		    !bc.enable) {
			continue;
		}

		LOGF("MrtState[%u]: slot=%u addr=0x%010" PRIx64
		     " target_mask=0x%x shader_mask=0x%x out_mode=%u"
		     " fmt=0x%08" PRIx32 " nfmt=0x%08" PRIx32 " order=0x%08" PRIx32
		     " width=%u height=%u tile=%u"
		     " blend=%s src=%u dst=%u alpha_src=%u alpha_dst=%u\n",
		     log_id, i, rt.base.addr, ctm, csm, ps_input_info.target_output_mode[i],
		     static_cast<uint32_t>(rt.info.format), static_cast<uint32_t>(rt.info.channel_type),
		     static_cast<uint32_t>(rt.info.channel_order), rt.attrib2.width + 1,
		     rt.attrib2.height + 1, static_cast<uint32_t>(rt.attrib3.tile_mode),
		     bc.enable ? "true" : "false", bc.color_srcblend, bc.color_destblend, bc.alpha_srcblend,
		     bc.alpha_destblend);
	}
}

static void LogDrawTargetState(const char* draw_name, const RenderColorInfo& color,
                               const RenderDepthInfo& depth, const CommandBuffer& buffer,
                               const ShaderPixelInputInfo& ps_input_info, uint32_t index_count,
                               uint32_t flags) {
	const auto& ctx  = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	if (!color.image_id) {
		return;
	}

	auto log_id = g_draw_state_log_count.fetch_add(1);
	if (log_id >= 192) {
		return;
	}

	const auto& cc             = ctx.GetColorControl();
	const auto& bc             = ctx.GetBlendControl(color.target_slot);
	const auto& dc             = ctx.GetDepthControl();
	const auto& vp             = ctx.GetScreenViewport();
	const auto& vp0            = vp.viewports[0];
	const auto& ps_resources   = ps_input_info.stage.module->info.info;
	const auto  sampled_images = std::count_if(
	    ps_resources.images.begin(), ps_resources.images.end(), [](const auto& image) {
		    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
	    });

	const auto extent = color.Extent();
	const auto sc     = calc_final_scissor(vp, ctx.GetScanModeControl(), extent, 0);

	LOGF(
	    "DrawTargetState[%u]: frame=%d %s target=%s addr=0x%010" PRIx64
	    " extent=%ux%u prim=%u index_count=%u flags=0x%08" PRIx32 " color_mask=0x%08" PRIx32
	    " cc_mode=%u cc_op=0x%02x"
	    " blend=%s src=%u dst=%u comb=%u ps_tex=%d sampled=%d storage=%d ps_kill=%s target_mode0=%u"
	    " depth_test=%s depth_write=%s depth_func=%u depth_clear=%s viewport=(%.1f,%.1f %.1fx%.1f) "
	    "scissor=(%d,%d)-(%d,%d)\n",
	    log_id, buffer.GetContext().GetGpu().GetFrameNum(), draw_name, RenderColorTypeName(color),
	    color.desc.info.data.address, extent.width, extent.height,
	    static_cast<uint32_t>(ucfg.GetPrimType()), index_count, flags, ctx.GetRenderTargetMask(),
	    cc.mode, cc.op,
	    bc.enable ? "true" : "false", bc.color_srcblend, bc.color_destblend, bc.color_comb_fcn,
	    static_cast<int>(ps_resources.images.size()), static_cast<int>(sampled_images),
	    static_cast<int>(ps_resources.images.size() - sampled_images),
	    ps_input_info.ps_pixel_kill_enable ? "true" : "false", ps_input_info.target_output_mode[0],
	    dc.z_enable ? "true" : "false", dc.z_write_enable ? "true" : "false", dc.zfunc,
	    depth.depth_clear_enable ? "true" : "false", vp0.xoffset - vp0.xscale,
	    vp0.yoffset - vp0.yscale, vp0.xscale * 2.0f, vp0.yscale * 2.0f, sc.left, sc.top, sc.right,
	    sc.bottom);

	LogMrtState(draw_name, buffer, ps_input_info);
}

static void LogDrawInputState(const CommandBuffer& buffer, const RenderColorInfo& color,
                              const ShaderVertexInputInfo& vs_input_info,
                              uint32_t index_type_and_size, uint32_t index_count,
                              const void* index_addr) {
	auto log_id = g_draw_input_log_count.fetch_add(1);
	if (log_id >= 64) {
		return;
	}

	LOGF("DrawInputState[%u]: frame=%d target=%s addr=0x%010" PRIx64
	     " index_type=%u index_count=%u index_addr=0x%016" PRIx64
	     " vs_resources=%d vs_buffers=%d\n",
	     log_id, buffer.GetContext().GetGpu().GetFrameNum(), RenderColorTypeName(color),
	     color.desc.info.data.address, index_type_and_size, index_count,
	     reinterpret_cast<uint64_t>(index_addr), vs_input_info.resources_num,
	     vs_input_info.buffers_num);

	for (int bi = 0; bi < vs_input_info.buffers_num; bi++) {
		const auto& b = vs_input_info.buffers[bi];
		LOGF("DrawInputState[%u]: vb[%d] addr=0x%010" PRIx64
		     " stride=%u records=%u fetch_index=%u\n",
		     log_id, bi, b.addr, b.stride, b.num_records, b.fetch_index);

		const auto* bytes = reinterpret_cast<const uint8_t*>(b.addr);
		if (bytes != nullptr && b.stride != 0) {
			const uint32_t records = std::min<uint32_t>(b.num_records, 4u);
			for (uint32_t rec = 0; rec < records; rec++) {
				const auto* rec_bytes = bytes + static_cast<uint64_t>(rec) * b.stride;
				const auto  dword_num = std::min<uint32_t>(b.stride / 4u, 12u);
				uint32_t    raw[12]   = {};
				float       flt[12]   = {};
				for (uint32_t i = 0; i < dword_num; i++) {
					std::memcpy(&raw[i], rec_bytes + i * 4u, sizeof(raw[i]));
					std::memcpy(&flt[i], rec_bytes + i * 4u, sizeof(flt[i]));
				}
				LOGF("DrawInputState[%u]: vb[%d].rec[%u] stride=%u dwords=%u raw=%08" PRIx32
				     " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
				     " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
				     " f=(%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f)\n",
				     log_id, bi, rec, b.stride, dword_num, raw[0], raw[1], raw[2], raw[3], raw[4],
				     raw[5], raw[6], raw[7], raw[8], flt[0], flt[1], flt[2], flt[3], flt[4], flt[5],
				     flt[6], flt[7], flt[8]);

				for (int ai = 0; ai < vs_input_info.resources_num; ai++) {
					const auto& r  = vs_input_info.resources[ai];
					const auto& rd = vs_input_info.resources_dst[ai];
					if (rd.buffer_index != bi) {
						continue;
					}
					const auto offset = static_cast<uint32_t>(r.Base48() - b.addr);
					if (offset + 4u <= b.stride &&
					    r.Format() == Prospero::BufferFormat::k8_8_8_8UNorm) {
						uint32_t packed = 0;
						std::memcpy(&packed, rec_bytes + offset, sizeof(packed));
						const auto r8 = (packed >> 0u) & 0xffu;
						const auto g8 = (packed >> 8u) & 0xffu;
						const auto b8 = (packed >> 16u) & 0xffu;
						const auto a8 = (packed >> 24u) & 0xffu;
						LOGF("DrawInputState[%u]: vb[%d].rec[%u].attr[%d] dst=v%d fmt=56 "
						     "rgba8=%02" PRIx32 "%02" PRIx32 "%02" PRIx32 "%02" PRIx32
						     " rgba=(%.3f,%.3f,%.3f,%.3f)\n",
						     log_id, bi, rec, ai, rd.register_start, r8, g8, b8, a8,
						     static_cast<double>(r8) / 255.0, static_cast<double>(g8) / 255.0,
						     static_cast<double>(b8) / 255.0, static_cast<double>(a8) / 255.0);
					}
				}
			}
		}

		for (int ai = 0; ai < vs_input_info.resources_num; ai++) {
			const auto& r  = vs_input_info.resources[ai];
			const auto& rd = vs_input_info.resources_dst[ai];
			if (rd.buffer_index != bi) {
				continue;
			}
			LOGF("DrawInputState[%u]: attr[%d] offset=%u dst=v%d regs=%d fetch_index=%u "
			     "sharp=%08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 "\n",
			     log_id, ai, static_cast<uint32_t>(r.Base48() - b.addr), rd.register_start,
			     rd.registers_num, rd.fetch_index, r.fields[0], r.fields[1], r.fields[2], r.fields[3]);
		}
	}
}

static void UpdateGraphicsDynamicState(const CommandBuffer& buffer, DynamicState& dynamic_state,
                                       const ShaderVertexInputInfo& vs_input_info,
                                       const RenderDepthInfo& depth, const RenderState& rendering) {
	KYTY_PROFILER_FUNCTION();

	const auto& ctx = buffer.GetRegisters();
	const auto&        vp  = ctx.GetScreenViewport();
	const vk::Extent2D framebuffer_extent {rendering.width, rendering.height};
	const auto& outputs = vs_input_info.stage.module->info.info.outputs;
	const bool  indexed_viewports =
	    std::any_of(outputs.begin(), outputs.end(), [](const auto& output) {
		    return output.kind == ShaderRecompiler::IR::StageOutputKind::ViewportIndex;
	    });
	constexpr uint32_t viewport_slots = std::size(HW::ScreenViewport {}.viewports);
	std::array<vk::Viewport, viewport_slots> viewports {};
	std::array<vk::Rect2D, viewport_slots>   scissors {};
	const uint32_t viewport_count = indexed_viewports ? viewport_slots : 1;
	for (uint32_t i = 0; i < viewport_count; i++) {
		const auto& guest    = vp.viewports[i];
		auto&       viewport = viewports[i];
		if (ctx.GetClipControl().clip_disable) {
			const auto& limits = buffer.GetGraphics().GetPhysicalDeviceProperties().limits;
			viewport.width  = static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u));
			viewport.height = static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u));
		} else {
			viewport.x      = guest.xoffset - guest.xscale;
			viewport.y      = guest.yoffset - guest.yscale;
			viewport.width  = guest.xscale * 2.0f;
			viewport.height = guest.yscale * 2.0f;
		}
		viewport.minDepth =
		    guest.zoffset - (ctx.GetClipControl().dx_clip_space ? 0.0f : guest.zscale);
		viewport.maxDepth = guest.zscale + guest.zoffset;

		const auto final_scissor =
		    calc_final_scissor(vp, ctx.GetScanModeControl(), framebuffer_extent, i);
		auto& scissor  = scissors[i];
		scissor.offset = {final_scissor.left, final_scissor.top};
		scissor.extent = {static_cast<uint32_t>(final_scissor.right - final_scissor.left),
		                  static_cast<uint32_t>(final_scissor.bottom - final_scissor.top)};
		if (viewport.width == 0.0f) {
			// Keep empty slots at their guest index; Vulkan requires a positive viewport width.
			viewport.width = 1.0f;
			scissor.extent = {0, 0};
		}
	}
	dynamic_state.SetViewports(std::span {viewports}.first(viewport_count));
	dynamic_state.SetScissors(std::span {scissors}.first(viewport_count));

	float line_width = ctx.GetLineWidth();
	if (line_width != 1.0f) {
		static bool logged = false;
		if (!logged) {
			LOGF("Render: temporary: clamping Vulkan line width %f to 1.0 because wideLines is "
			     "not enabled\n",
			     line_width);
			logged = true;
		}
		line_width = 1.0f;
	}
	dynamic_state.SetLineWidth(line_width);
	const auto&      blend = ctx.GetBlendColor();
	const std::array blend_constants {blend.red, blend.green, blend.blue, blend.alpha};
	dynamic_state.SetBlendConstants(blend_constants);
	dynamic_state.SetDepthTestEnabled(depth.depth_test_enable);
	dynamic_state.SetDepthWriteEnabled(depth.depth_write_enable);
	dynamic_state.SetDepthCompareOp(depth.depth_compare_op);
#if !defined(__APPLE__)
	dynamic_state.SetDepthBoundsTestEnabled(depth.depth_bounds_test_enable);
	if (depth.depth_bounds_test_enable) {
		dynamic_state.SetDepthBounds(ctx.GetDepthBoundsMin(), ctx.GetDepthBoundsMax());
	}
#endif

	const auto& mode              = ctx.GetModeControl();
	const auto& poly_offset       = ctx.GetPolyOffset();
	const bool  use_front         = mode.poly_offset_front_enable && !mode.cull_front;
	const bool  use_back          = mode.poly_offset_back_enable && !mode.cull_back;
	const bool  depth_bias_enable = use_front || use_back;
	dynamic_state.SetDepthBiasEnabled(depth_bias_enable);
	if (depth_bias_enable) {
		// Vulkan has one bias for both faces. Prefer a visible front face when both are enabled.
		const float guest_constant_factor =
		    use_front ? poly_offset.front_offset : poly_offset.back_offset;
		const float constant_factor = ConvertPolygonOffsetConstantFactor(
		    guest_constant_factor, poly_offset, depth.desc.view_info.format);
		const float slope_factor =
		    (use_front ? poly_offset.front_scale : poly_offset.back_scale) / 16.0f;
		dynamic_state.SetDepthBias(constant_factor, poly_offset.clamp, slope_factor);
	}

	// Rect lists are drawn without culling.
	vk::CullModeFlags cull_mode {};
	if (!Prospero::IsRectList(buffer.GetUserConfig().GetPrimType())) {
		if (mode.cull_front) {
			cull_mode |= vk::CullModeFlagBits::eFront;
		}
		if (mode.cull_back) {
			cull_mode |= vk::CullModeFlagBits::eBack;
		}
	}
	dynamic_state.SetCullMode(cull_mode);
	dynamic_state.SetFrontFace(mode.face ? vk::FrontFace::eClockwise
	                                     : vk::FrontFace::eCounterClockwise);

	dynamic_state.SetStencilTestEnabled(depth.stencil_test_enable);
	if (depth.stencil_test_enable) {
		const auto& front = depth.stencil_front;
		const auto& back  = depth.stencil_back;
		dynamic_state.SetStencilOps({front.failOp, front.passOp, front.depthFailOp, front.compareOp},
		                            {back.failOp, back.passOp, back.depthFailOp, back.compareOp});
		dynamic_state.SetStencilCompareMasks(front.compareMask, back.compareMask);
		dynamic_state.SetStencilWriteMasks(front.writeMask, back.writeMask);
		dynamic_state.SetStencilReferences(front.reference, back.reference);
	}
}

static bool DrawHasValidVertexShader(const HW::Shader& sh_ctx) {

	const auto& vs = sh_ctx.GetVs();
	return vs.es_regs.data_addr != 0;
}

struct DrawCallInfo {
	bool     indexed        = true;
	uint32_t index_count    = 0;
	uint32_t instance_count = 0;

	[[nodiscard]] const char* Name() const { return indexed ? "DrawIndex" : "DrawIndexAuto"; }
};

RenderState RenderExecutor::AcquireRenderTargets(CommandBuffer& buffer, RenderColorInfo* colors,
                                                 uint32_t color_count, RenderDepthInfo& depth,
                                                 vk::ImageAspectFlags& feedback_aspects,
                                                 std::span<PreparedBindings* const> stages) {
	EXIT_IF(colors == nullptr || color_count > RENDER_COLOR_ATTACHMENTS_MAX);
	feedback_aspects = {};
	auto& cache      = m_context.GetTextureCache();

	if (m_rt_cache_hit && !m_cached_rt.had_depth_load_clear &&
	    m_cached_rt.resolve_epoch == m_context.GetResolveCache().Epoch() &&
	    m_cached_rt.host_epoch == m_context.GetTextureCache().InvalidateEpoch()) {
		bool can_reuse = true;
		for (uint32_t i = 0; i < color_count; i++) {
			if (cache.GetImage(colors[i].image_id).binding.is_bound) {
				can_reuse = false;
				break;
			}
		}
		if (can_reuse && depth.image_id && cache.GetImage(depth.image_id).binding.is_bound) {
			can_reuse = false;
		}
		if (can_reuse) {
			for (uint32_t i = 0; i < color_count; i++) {
				auto&       target = colors[i];
				auto&       image  = cache.GetImage(target.image_id);
				const auto& view   = target.desc.view_info;
				constexpr auto layout = vk::ImageLayout::eColorAttachmentOptimal;
				constexpr auto access = vk::AccessFlagBits2::eColorAttachmentRead |
				                        vk::AccessFlagBits2::eColorAttachmentWrite;
				image.binding.attachment_layout = layout;
				image.binding.attachment_access = access;
				if (image.backing.state.layout != layout ||
				    image.backing.state.access_mask != access) {
					image.Transit(layout, access,
					              ImageSubresourceRange {view.base_level, view.level_count,
					                                     view.base_layer, view.layer_count},
					              buffer);
				}
			}
			if (depth.image_id) {
				auto&      image  = cache.GetImage(depth.image_id);
				const auto& view  = depth.desc.view_info;
				const auto layout = depth_attachment_layout(depth);
				constexpr auto access = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
				                        vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
				image.binding.attachment_layout = layout;
				image.binding.attachment_access = access;
				if (image.backing.state.layout != layout ||
				    image.backing.state.access_mask != access) {
					image.Transit(layout, access,
					              ImageSubresourceRange {view.base_level, view.level_count,
					                                     view.base_layer, view.layer_count},
					              buffer);
				}
			}
			return m_cached_rt.rendering;
		}
	}

	RenderState state {};
	state.width                 = std::numeric_limits<uint32_t>::max();
	state.height                = std::numeric_limits<uint32_t>::max();
	state.num_layers            = std::numeric_limits<uint32_t>::max();
	state.num_color_attachments = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		auto& target = colors[i];
		EXIT_IF(!target.image_id);
		const auto image_view = cache.FindRenderTarget(target.image_id, target.desc);
		auto&      image      = cache.GetImage(target.image_id);
		EXIT_IF(image.backing.samples != target.desc.info.samples || image_view == nullptr);
		const auto& view   = target.desc.view_info;
		const auto  layout = image.binding.is_bound ? vk::ImageLayout::eGeneral
		                                            : vk::ImageLayout::eColorAttachmentOptimal;
		image.binding.attachment_layout = layout;
		image.binding.attachment_access =
		    vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite;
		image.Transit(layout, image.binding.attachment_access,
		              ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
		                                     view.layer_count},
		              buffer);
		const auto extent       = target.Extent();
		state.width             = std::min(state.width, extent.width);
		state.height            = std::min(state.height, extent.height);
		state.num_layers        = std::min(state.num_layers, view.layer_count);
		state.num_color_attachments = std::max(state.num_color_attachments, target.target_slot + 1);
		auto& attachment            = state.color_attachments[target.target_slot];
		attachment.image_view   = image_view;
		attachment.image_layout = layout;
	}
	if (depth.image_id) {
		const auto  image_view = cache.FindDepthTarget(depth.image_id, depth.desc);
		const auto& metadata   = depth.desc.info.metadata;
		const auto  aspects    = depth.desc.view_info.aspect;
		const bool meta_clear =
		    metadata.kind == ImageMetadataKind::Htile &&
		    cache.IsMetaCleared(metadata.range.address, depth.desc.view_info.base_layer);
		depth.load_clear_aspects = {};
		if (depth.depth_clear_enable || (meta_clear && (aspects & vk::ImageAspectFlagBits::eDepth)))
			depth.load_clear_aspects |= vk::ImageAspectFlagBits::eDepth;
		// Apply pending clears to compressed stencil as well as depth.
		if (depth.stencil_clear_enable || (meta_clear && metadata.stencil_compressed))
			depth.load_clear_aspects |= vk::ImageAspectFlagBits::eStencil;
		if (meta_clear &&
		    !cache.TouchMeta(metadata.range.address, depth.desc.view_info.base_layer, false)) {
			EXIT("failed to consume HTile clear state\n");
		}
		auto& image = cache.GetImage(depth.image_id);
		EXIT_IF(image_view == nullptr || image.backing.samples != depth.desc.info.samples);
		const auto draw_writes = depth.AttachmentWriteAspects();
		vk::ImageAspectFlags sampled_aspects;
		for (const auto* stage: stages) {
			for (const auto& binding: stage->images) {
				if (binding.image_id != depth.image_id ||
				    binding.desc.type != TextureCache::BindingType::Texture) continue;
				const auto native =
				    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
				EXIT_IF(native == image.views.end());
				sampled_aspects |= native->info.aspect;
				feedback_aspects |= DepthFeedbackAspects(draw_writes, depth.desc.view_info,
				                                         native->info);
			}
		}
		if (feedback_aspects && !m_context.GetGraphics().attachment_feedback_loop_enabled) {
			static std::atomic_bool logged = false;
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::printf("depth attachment feedback loop is not supported by the host\n");
			}
		}
		auto layout = depth_attachment_layout(depth);
		if (sampled_aspects & ~DepthReadableAspects(layout)) {
			layout = m_context.GetGraphics().attachment_feedback_loop_enabled
			             ? vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT
			             : vk::ImageLayout::eGeneral;
		}
		// The attachment store writes even when guest depth/stencil tests do not.
		const auto access = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
		                    vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
		image.binding.attachment_layout = layout;
		image.binding.attachment_access = access;
		const auto& view                = depth.desc.view_info;
		image.Transit(layout, access,
		              ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
		                                     view.layer_count},
		              buffer);
		state.width               = std::min(state.width, depth.desc.info.extent.width);
		state.height              = std::min(state.height, depth.desc.info.extent.height);
		state.num_layers          = std::min(state.num_layers, view.layer_count);
		auto&      attachment     = state.depth_stencil_attachment;
		attachment.image_view     = image_view;
		attachment.image_layout   = layout;
		attachment.clear_value[0] = std::bit_cast<uint32_t>(depth.depth_clear_value);
		attachment.clear_value[1] = depth.stencil_clear_value;
		attachment.has_depth      = static_cast<bool>(aspects & vk::ImageAspectFlagBits::eDepth);
		attachment.depth_clear =
		    static_cast<bool>(depth.load_clear_aspects & vk::ImageAspectFlagBits::eDepth);
		attachment.has_stencil    = static_cast<bool>(aspects & vk::ImageAspectFlagBits::eStencil);
		attachment.stencil_clear =
		    static_cast<bool>(depth.load_clear_aspects & vk::ImageAspectFlagBits::eStencil);
	}
	if (color_count == 0 && !depth.image_id) {
		const auto& limits = buffer.GetGraphics().GetPhysicalDeviceProperties().limits;
		state.width        = limits.maxFramebufferWidth;
		state.height       = limits.maxFramebufferHeight;
	}
	if (state.num_layers == std::numeric_limits<uint32_t>::max()) {
		state.num_layers = 1;
	}
	EXIT_IF(state.width == 0 || state.height == 0 || state.num_layers == 0 ||
	        state.width == std::numeric_limits<uint32_t>::max() ||
	        state.height == std::numeric_limits<uint32_t>::max());
	if (!feedback_aspects && m_cached_rt.context_id == buffer.GetRegisters().ContextId() &&
	    m_cached_rt.rt_gen == buffer.GetRegisters().RtGen() &&
	    m_cached_rt.resolve_epoch == m_context.GetResolveCache().Epoch() &&
	    m_cached_rt.host_epoch == m_context.GetTextureCache().InvalidateEpoch() &&
	    !depth.load_clear_aspects) {
		for (uint32_t i = 0; i < color_count; i++) {
			m_cached_rt.color_views[i] = state.color_attachments[colors[i].target_slot].image_view;
		}
		m_cached_rt.depth_view           = state.depth_stencil_attachment.image_view;
		m_cached_rt.rendering            = state;
		m_cached_rt.had_depth_load_clear = false;
		m_cached_rt.valid                = true;
	} else {
		m_cached_rt.valid = false;
	}
	return state;
}

enum class CbColorMode : uint8_t {
	Disable            = 0,
	Normal             = 1,
	EliminateFastClear = 2,
	Resolve            = 3,
	FmaskDecompress    = 5,
	DccDecompress      = 6,
};

bool RenderExecutor::ConsumeMetadataColorOperation(CommandBuffer& buffer) {
	const auto& ctx  = buffer.GetRegisters();
	const auto  mode = ctx.GetColorControl().mode;
	if (mode == static_cast<uint8_t>(CbColorMode::EliminateFastClear)) {
		InvalidateCachedTargets();
		// FCE can precede any ordinary draw. Discover the target to materialize its native
		// clear metadata before the expanded image is sampled.
		RenderColorInfo target {};
		ResolveRenderColorTarget(buffer, target, 0, true);
		return true;
	}
	// Metadata/decompression shaders must not export colors into the expanded image.
	const bool is_meta = mode == static_cast<uint8_t>(CbColorMode::FmaskDecompress) ||
	                     mode == static_cast<uint8_t>(CbColorMode::DccDecompress);
	if (is_meta) {
		InvalidateCachedTargets();
	}
	return is_meta;
}

// vertex_offset is the first vertex of non-indexed draws.
struct DrawEmitInfo {
	int32_t          vertex_offset  = 0;
	uint32_t         first_instance = 0;
	DrawIndirectArgs indirect;
};

struct DrawIndexBufferSource {
	uint64_t    address            = 0;
	const void* host_data          = nullptr;
	uint64_t    size               = 0;
	uint32_t    guest_element_size = 0;
};

// The task shader's inputs for an indirect mesh draw: Params in gpu_mesh_indirect.task.
struct MeshTaskParams {
	vk::DeviceAddress records        = 0;
	vk::DeviceAddress index_address  = 0;
	uint32_t          stride         = 0;
	uint32_t          index_size     = 0;
	uint32_t          index_limit    = 0;
	uint32_t          primitive_size = 0;
	uint32_t          group_step     = 0;
	uint32_t          max_groups     = 0;
	uint32_t          max_instances  = 0;
	uint32_t          max_total      = 0;
};

struct PreparedIndexBuffer {
	vk::Buffer     buffer = nullptr;
	vk::DeviceSize offset = 0;
	vk::IndexType  type   = vk::IndexType::eUint16;
};

static uint64_t VertexBufferDescriptorSize(int binding, const ShaderVertexInputInfo& info) {
	const auto& buffer = info.buffers[binding];
	if (buffer.stride != 0 || buffer.num_records == 0) {
		return static_cast<uint64_t>(buffer.stride) * buffer.num_records;
	}

	uint64_t size = 0;
	for (int i = 0; i < info.resources_num; i++) {
		if (info.resources_dst[i].buffer_index != binding) {
			continue;
		}
		const auto& resource = info.resources[i];
		// RDNA2 OOB_SELECT=2 only checks NumRecords != 0. A constant attribute still
		// fetches its entire format; NumRecords is not a byte count in this mode.
		const uint64_t extent = resource.OutOfBounds() == 2
		                            ? resource.Base48() - buffer.addr +
		                                  ShaderRecompiler::Format::GetFormatInfo(resource.Format()).byte_size
		                            : buffer.num_records;
		size = std::max(size, extent);
	}
	return size;
}

struct VertexBufferRange {
	uint64_t base_address;
	uint64_t requested_end;
	uint64_t acquired_end;
	Buffer*  buffer;
	uint64_t offset;

	[[nodiscard]] uint64_t RequestedSize() const { return requested_end - base_address; }
};

struct PreparedVertexBuffers {
	static constexpr uint32_t MaxBuffers = ShaderVertexInputInfo::RES_MAX;

	// Filled only up to count.
	std::array<vk::Buffer, MaxBuffers>     buffers;
	std::array<vk::DeviceSize, MaxBuffers> offsets;
	std::array<vk::DeviceSize, MaxBuffers> sizes;
	uint32_t                               count = 0;
};

static void AcquireVertexBuffers(RenderExecutor& executor, CommandBuffer& buffer,
                                 const ShaderVertexInputInfo& vs_input_info,
                                 PreparedVertexBuffers&       prepared) {
	EXIT_IF(vs_input_info.buffers_num < 0 ||
	        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX);

	// Collect the non-empty guest vertex ranges.
	std::array<uint64_t, ShaderVertexInputInfo::RES_MAX>          sizes;
	std::array<VertexBufferRange, ShaderVertexInputInfo::RES_MAX> ranges;
	uint32_t                                                      range_count = 0;
	for (int i = 0; i < vs_input_info.buffers_num; i++) {
		const auto& vertex = vs_input_info.buffers[i];
		const auto  size   = VertexBufferDescriptorSize(i, vs_input_info);
		sizes[i]           = size;
		if (size == 0) {
			continue;
		}
		if (vertex.addr == 0 || size > UINT64_MAX - vertex.addr) {
			EXIT("invalid vertex buffer range: addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
			     vertex.addr, size);
		}
		ranges[range_count++] = {.base_address = vertex.addr, .requested_end = vertex.addr + size};
	}

	std::sort(ranges.begin(), ranges.begin() + range_count,
	          [](const VertexBufferRange& left, const VertexBufferRange& right) {
		          return left.base_address < right.base_address;
	          });

	// Merge overlapping or touching ranges in place before acquiring host buffers.
	uint32_t merged_count = 0;
	for (uint32_t i = 0; i < range_count; i++) {
		const auto& range = ranges[i];
		if (merged_count != 0 && ranges[merged_count - 1].requested_end >= range.base_address) {
			auto& merged         = ranges[merged_count - 1];
			merged.requested_end = std::max(merged.requested_end, range.requested_end);
			continue;
		}
		ranges[merged_count++] = range;
	}
	const auto merged_ranges = std::span(ranges).first(merged_count);

	auto& cache = buffer.GetContext().GetBufferCache();
	for (auto& range: merged_ranges) {
		// PPSA20298
		const auto size =
		    executor.ClampRangeCached(range.base_address, range.RequestedSize(), false);
		range.acquired_end = range.base_address + size;
		std::tie(range.buffer, range.offset) = cache.ObtainBuffer(range.base_address, size, false);
	}

	// Rebuild slot bindings, offsetting non-empty slots into their acquired merged range.
	prepared.count         = static_cast<uint32_t>(vs_input_info.buffers_num);
	vk::Buffer null_buffer = nullptr;
	for (int i = 0; i < vs_input_info.buffers_num; i++) {
		const auto& vertex = vs_input_info.buffers[i];
		const auto  size   = sizes[i];
		if (size == 0) {
			if (null_buffer == nullptr) {
				null_buffer = cache.GetBuffer(NULL_BUFFER_ID).Handle();
			}
			prepared.buffers[i] = null_buffer;
			prepared.offsets[i] = 0;
			prepared.sizes[i]   = 0;
			continue;
		}

		const auto range = std::ranges::find_if(merged_ranges, [&](const VertexBufferRange& value) {
			return vertex.addr >= value.base_address && vertex.addr < value.acquired_end;
		});
		if (range == merged_ranges.end()) {
			EXIT("vertex buffer address is outside the acquired range: addr=0x%016" PRIx64 "\n",
			     vertex.addr);
		}

		prepared.buffers[i] = range->buffer->Handle();
		prepared.offsets[i] = range->offset + vertex.addr - range->base_address;
		prepared.sizes[i]   = std::min(size, range->acquired_end - vertex.addr);
	}
}

static bool GetDrawTopology(const HW::UserConfig& ucfg, vk::PrimitiveTopology& topology) {

	topology = vk::PrimitiveTopology::ePointList;

	switch (ucfg.GetPrimType()) {
		case Prospero::PrimitiveType::kNone: return false;
		case Prospero::PrimitiveType::kPointList:
			topology = vk::PrimitiveTopology::ePointList;
			break;
		case Prospero::PrimitiveType::kLineList: topology = vk::PrimitiveTopology::eLineList; break;
		case Prospero::PrimitiveType::kLineStrip:
			topology = vk::PrimitiveTopology::eLineStrip;
			break;
		case Prospero::PrimitiveType::kTriList:
			topology = vk::PrimitiveTopology::eTriangleList;
			break;
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kPolygon:
			topology = vk::PrimitiveTopology::eTriangleFan;
			break;
		case Prospero::PrimitiveType::kTriStrip:
			topology = vk::PrimitiveTopology::eTriangleStrip;
			break;
		case Prospero::PrimitiveType::kPatch:
			if (!Config::TessellationEnabled()) return false;
			[[fallthrough]];
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kRectListLegacy:
			topology = vk::PrimitiveTopology::ePatchList;
			break;
		case Prospero::PrimitiveType::kQuadListLegacy:
			topology = vk::PrimitiveTopology::eTriangleFan;
			break;
		default: {
			static std::atomic_bool logged = false;
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::printf("Skipping draw with unknown primitive type: %u\n",
				            static_cast<uint32_t>(ucfg.GetPrimType()));
			}
			return false;
		}
	}

	return true;
}

static bool ResolvePrimitiveRestart(const CommandBuffer& buffer,
                                    const DrawIndexBufferSource& source) {
	const auto control = buffer.GetUserConfig().GetPrimitiveResetControl();
	EXIT_NOT_IMPLEMENTED((control & ~0x3u) != 0);
	if ((control & 0x1u) == 0) {
		return false;
	}
	switch (buffer.GetUserConfig().GetPrimType()) {
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip: break;
		default: return false;
	}

	const auto element_size = source.guest_element_size;
	const auto index_mask   = UINT32_MAX >> ((4 - element_size) * 8);
	const auto reset_index  = buffer.GetRegisters().GetPrimitiveResetIndex();
	if ((control & 0x2u) != 0 && (reset_index & ~index_mask) != 0) {
		return false;
	}
	const auto restart_index = reset_index & index_mask;
	if (restart_index == index_mask) {
		// Use native restart; the 8-bit path widens its marker to 0xffff.
		return true;
	}

	// A game can set a custom reset value without using it in the index buffer.
	// Keep restart off in that case; fail if we actually find the value.
	// Scan before preparing draw resources: readback can restart the command buffer.
	EXIT_NOT_IMPLEMENTED(source.address == 0);
	const auto* indices = reinterpret_cast<const uint8_t*>(source.address);
	for (uint64_t offset = 0; offset < source.size; offset += element_size) {
		uint32_t index = 0;
		std::memcpy(&index, indices + offset, element_size);
		EXIT_NOT_IMPLEMENTED(index == restart_index);
	}
	return false;
}

bool RenderExecutor::PrepareDrawRenderState(CommandBuffer& buffer, const DrawCallInfo& draw,
                                            DrawRenderState& state, bool programs_prepared) {
	if (!programs_prepared) {
		m_context.GetImageHeap().BeginDraw();
		m_context.GetPipelineCache().GetGraphicsPrograms(buffer, state);
	}
	// Vertex programs the host cannot run are not compiled.
	if (state.vertex_info[0].stage.module == nullptr) {
		m_rt_cache_hit = false;
		InvalidateCachedTargets();
		return false;
	}
	// An empty screen scissor rasterizes nothing in any viewport, so only vertex-stage buffer
	// writes would remain (PPSA02110 ends mip reductions with a 0x0 pass past the last level).
	const auto& vp = buffer.GetRegisters().GetScreenViewport();
	if ((vp.screen_scissor_right <= vp.screen_scissor_left ||
	     vp.screen_scissor_bottom <= vp.screen_scissor_top) &&
	    std::ranges::none_of(state.VertexStages(), HasShaderBufferWrites,
	                         &ShaderVertexInputInfo::stage)) {
		m_rt_cache_hit = false;
		InvalidateCachedTargets();
		return false;
	}
	auto&       targets       = m_targets;
	const auto& hw            = buffer.GetRegisters();
	const auto  resolve_epoch = m_context.GetResolveCache().Epoch();
	const auto  host_epoch    = m_context.GetTextureCache().InvalidateEpoch();
	const auto  draw_window   = m_context.GetBufferCache().DrawWindow();
	const auto  tick          = m_context.GetCommandScheduler().CurrentTick();
	if (m_cached_rt.valid && m_cached_rt.context_id == hw.ContextId() && m_cached_rt.rt_gen == hw.RtGen() &&
	    m_cached_rt.mrt_mask == state.mrt_mask && m_cached_rt.resolve_epoch == resolve_epoch &&
	    m_cached_rt.host_epoch == host_epoch && !m_cached_rt.had_depth_load_clear &&
	    (!m_cached_rt.has_clear_keys ||
	     (m_cached_rt.draw_window == draw_window && m_cached_rt.tick == tick))) {
		auto& cache = m_context.GetTextureCache();
		for (uint32_t i = 0; i < targets.color_count; i++) {
			const auto id = targets.colors[i].image_id;
			cache.m_slot_images[id].tick_accessed_last = cache.m_gc_tick;
			BindRenderTarget(id);
		}
		if (targets.depth.image_id) {
			const auto id = targets.depth.image_id;
			cache.m_slot_images[id].tick_accessed_last = cache.m_gc_tick;
			BindRenderTarget(id);
		}
		m_rt_cache_hit = true;
		return true;
	}
	m_rt_cache_hit      = false;
	targets.color_count = 0;
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		if ((state.mrt_mask & (1u << slot)) != 0) {
			ResolveRenderColorTarget(buffer, targets.colors[targets.color_count], slot);
			if (targets.colors[targets.color_count].image_id) {
				targets.color_count++;
			}
		}
	}
	ResolveRenderDepthTarget(buffer, targets.depth);
	// TODO(PPSA09243): Vulkan passes take one sample count. Where PS5 attachments mix counts,
	// keep those matching the raster count instead of resolving multisampled shadows.
	const auto colors       = std::span {targets.colors, targets.color_count};
	const auto pass_samples = targets.depth.image_id ? targets.depth.desc.info.samples
	                                                 : targets.colors[0].desc.info.samples;
	if (std::ranges::any_of(colors, [&](const RenderColorInfo& color) {
		    return color.desc.info.samples != pass_samples;
	    })) {
		const auto raster =
		    render_sample_count(buffer.GetRegisters().GetAaConfig().msaa_num_samples);
		const auto dropped = std::ranges::remove_if(colors, [&](const RenderColorInfo& color) {
			return color.desc.info.samples != raster;
		});
		targets.color_count -= static_cast<uint32_t>(dropped.size());
		if (targets.depth.image_id && targets.depth.desc.info.samples != raster) {
			targets.depth = {};
		}
		static std::atomic_bool logged = false;
		if (!logged.exchange(true, std::memory_order_relaxed)) {
			Log::WriteToConsoleAndLog(
			    "Warning: dropping attachments whose sample count differs from the raster.\n");
		}
	}

	if (targets.color_count == 0 && !targets.depth.image_id && !state.ps_active) {
		LogFramebufferSkip(draw.Name(), targets.depth, buffer, draw.index_count, 0);
		InvalidateCachedTargets();
		return false;
	}

	bool has_clear_keys = false;
	for (uint32_t i = 0; i < targets.color_count; i++) {
		const auto kind = targets.colors[i].desc.info.metadata.kind;
		if (kind == ImageMetadataKind::Dcc || kind == ImageMetadataKind::Cmask) {
			has_clear_keys = true;
			break;
		}
	}
	m_cached_rt.context_id           = hw.ContextId();
	m_cached_rt.rt_gen               = hw.RtGen();
	m_cached_rt.resolve_epoch        = resolve_epoch;
	m_cached_rt.host_epoch           = host_epoch;
	m_cached_rt.draw_window          = draw_window;
	m_cached_rt.tick                 = tick;
	m_cached_rt.mrt_mask             = state.mrt_mask;
	m_cached_rt.has_clear_keys       = has_clear_keys;
	m_cached_rt.had_depth_load_clear = false;
	m_cached_rt.valid                = false;

	return true;
}

static PreparedIndexBuffer PrepareIndexBuffer(CommandBuffer&               buffer,
                                              const DrawIndexBufferSource& source) {
	PreparedIndexBuffer prepared;
	if (source.size == 0) {
		return prepared;
	}
	prepared.type =
	    source.guest_element_size == 4 ? vk::IndexType::eUint32 : vk::IndexType::eUint16;
	if (source.host_data != nullptr) {
		auto& stream = buffer.GetContext().GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		prepared.offset = stream.Copy(source.host_data, source.size, 16);
		prepared.buffer = stream.Handle();
	} else {
		auto [buffer_ptr, offset] =
		    buffer.GetContext().GetBufferCache().ObtainBuffer(source.address, source.size, false);
		prepared.buffer = buffer_ptr->Handle();
		prepared.offset = offset;
	}
	return prepared;
}

static void CommitVertexBuffers(const CommandBuffer&         buffer,
                                const PreparedVertexBuffers& prepared) {
	if (prepared.count != 0) {
		// Guest descriptor bounds must survive allocation merging in the cache.
		buffer.BindVertexBuffers2(0, prepared.count, prepared.buffers.data(),
		                          prepared.offsets.data(), prepared.sizes.data());
	}
}

static void CommitIndexBuffer(const CommandBuffer& buffer, const PreparedIndexBuffer& prepared) {
	if (prepared.buffer == nullptr) {
		return;
	}
	buffer.BindIndexBuffer(prepared.buffer, prepared.offset, prepared.type);
}

static void LogDrawStateIfNeeded(const CommandBuffer& buffer, const DrawCallInfo& draw,
                                 const DrawRenderState& state, const DrawTargets& targets,
                                 uint32_t index_type_and_size, const void* index_addr) {
	if (!graphics_debug_dump_enabled()) {
		return;
	}

	if (!draw.indexed && !Prospero::IsRectList(buffer.GetUserConfig().GetPrimType())) {
		return;
	}

	static const RenderColorInfo none {};

	const auto& color = targets.color_count != 0 ? targets.colors[0] : none;
	if (state.ps_active) {
		LogDrawTargetState(draw.Name(), color, targets.depth, buffer, state.ps_input_info,
		                   draw.index_count, 0);
	}
	LogDrawInputState(buffer, color, state.vertex_info[0], index_type_and_size, draw.index_count,
	                  index_addr);
}

static void EmitDrawPrimitives(const HW::UserConfig& ucfg, const CommandBuffer& buffer,
                               const DrawCallInfo& draw, const DrawEmitInfo& emit) {
	switch (ucfg.GetPrimType()) {
		case Prospero::PrimitiveType::kPointList:
		case Prospero::PrimitiveType::kLineList:
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriList:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip:
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kPolygon:
		case Prospero::PrimitiveType::kRectListLegacy:
		case Prospero::PrimitiveType::kPatch:
			if (draw.indexed) {
				buffer.DrawIndexed(draw.index_count, draw.instance_count, 0, emit.vertex_offset,
				                   emit.first_instance);
			} else {
				buffer.Draw(draw.index_count, draw.instance_count,
				            static_cast<uint32_t>(emit.vertex_offset), emit.first_instance);
			}
			break;
		case Prospero::PrimitiveType::kQuadListLegacy:
			EXIT_NOT_IMPLEMENTED((draw.index_count & 0x3u) != 0);
			for (uint32_t i = 0; i < draw.index_count; i += 4) {
				if (draw.indexed) {
					buffer.DrawIndexed(4, draw.instance_count, i, emit.vertex_offset,
					                   emit.first_instance);
				} else {
					buffer.Draw(4, draw.instance_count,
					            i + static_cast<uint32_t>(emit.vertex_offset), emit.first_instance);
				}
			}
			break;
		default: EXIT("unknown primitive type: %u\n", static_cast<uint32_t>(ucfg.GetPrimType()));
	}
}

bool RenderExecutor::CopyDepthToColor(CommandBuffer& buffer, const DrawCallInfo& draw,
                                      const DrawEmitInfo& emit, const DrawRenderState& state) {
	if (!buffer.GetRegisters().GetRenderControl().copy_depth_to_color) {
		return false;
	}
	InvalidateCachedTargets();
	auto& ucfg = buffer.GetUserConfig();
	const auto& hw = buffer.GetRegisters();
	auto&       depth = m_targets.depth;
	auto&       color = m_targets.colors[0];
	EXIT_NOT_IMPLEMENTED(
	    !m_context.GetGraphics().maintenance8_enabled ||
	    !Prospero::IsRectList(ucfg.GetPrimType()) || draw.indexed || draw.index_count != 3 ||
	    draw.instance_count != 1 || emit.vertex_offset != 0 || emit.first_instance != 0 ||
	    m_targets.color_count != 1 || color.target_slot != 0 || !depth.image_id ||
	    color.desc.info.samples != 1 || depth.desc.info.extent.width != color.Extent().width ||
	    depth.desc.info.extent.height != color.Extent().height ||
	    depth.desc.view_info.layer_count != 1 || color.desc.view_info.layer_count != 1 ||
	    hw.GetBlendControl(0).enable || state.ps_input_info.ps_pixel_kill_enable ||
	    state.ps_input_info.ps_depth_export_enable ||
	    state.ps_input_info.ps_sample_mask_export_enable);
	vk::ImageAspectFlags feedback;
	const auto rendering = AcquireRenderTargets(buffer, &color, 1, depth, feedback);
	if (depth.load_clear_aspects) {
		buffer.BeginRendering(rendering);
	}
	auto& cache = m_context.GetTextureCache();
	auto& source = cache.GetImage(depth.image_id);
	auto& destination = cache.GetImage(color.image_id);
	EXIT_NOT_IMPLEMENTED((source.backing.format != vk::Format::eD32Sfloat &&
	                      source.backing.format != vk::Format::eD32SfloatS8Uint) ||
	                     destination.backing.format != vk::Format::eR32Sfloat);
	const auto rect = calc_final_scissor(hw.GetScreenViewport(), hw.GetScanModeControl(),
	                                    {rendering.width, rendering.height}, 0);
	if (rect.right > rect.left && rect.bottom > rect.top) {
		const vk::ImageCopy region {
		    {vk::ImageAspectFlagBits::eDepth, depth.desc.view_info.base_level,
		     depth.desc.view_info.base_layer, 1}, {rect.left, rect.top, 0},
		    {vk::ImageAspectFlagBits::eColor, color.desc.view_info.base_level,
		     color.desc.view_info.base_layer, 1}, {rect.left, rect.top, 0},
		    {static_cast<uint32_t>(rect.right - rect.left),
		     static_cast<uint32_t>(rect.bottom - rect.top), 1}};
		buffer.EndRendering();
		source.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead,
		               {}, buffer);
		destination.Transit(vk::ImageLayout::eTransferDstOptimal,
		                    vk::AccessFlagBits2::eTransferWrite, {}, buffer);
		buffer.CopyImage(source.backing.image, vk::ImageLayout::eTransferSrcOptimal,
		                 destination.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                 std::span {&region, 1});
	}
	return true;
}

void RenderExecutor::ExecutePreparedDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
                                         const DrawRenderState& state, const DrawEmitInfo& emit,
                                         const DrawIndexBufferSource& index_source) {
	auto&      ucfg                     = buffer.GetUserConfig();
	const bool primitive_restart_enable = state.primitive_restart_enable;
	if (CopyDepthToColor(buffer, draw, emit, state)) {
		return;
	}
	const auto  vertex_stages = state.VertexStages();
	const bool  mesh_active   = state.vertex_info[0].stage.module->info.stage == ShaderType::Mesh;
	const bool  mesh_task     = state.vertex_info[0].stage.module->mesh_task;
	const auto& mesh          = state.vertex_info[0].mesh;
	const auto& limits        = m_context.GetGraphics().mesh_shader_properties;
	uint32_t    mesh_groups   = 0;
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(mesh.fast_launch && (draw.indexed || primitive_restart_enable));
		static std::atomic_bool restart_warned = false;
		if (primitive_restart_enable && !restart_warned.exchange(true, std::memory_order_relaxed)) {
			std::printf("Warning: primitive restart is not implemented for mesh shaders; "
			            "continuing draw (primitive=%u indexed=%u)\n",
			            static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed);
		}
		if (mesh.primitives_per_group == 0) {
			EXIT("unsupported mesh draw: primitive=%u indexed=%u restart=%u\n",
			     static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed, primitive_restart_enable);
		}
	}
	if (mesh_task) {
		EXIT_NOT_IMPLEMENTED(emit.indirect.count > std::min(limits.maxTaskWorkGroupCount[0],
		                                                    limits.maxTaskWorkGroupTotalCount));
	} else if (mesh_active) {
		const auto primitives = mesh.InputPrimitiveCount(draw.index_count);
		if (primitives == 0 || draw.instance_count == 0) {
			return;
		}
		mesh_groups = (primitives - 1u) / mesh.primitives_per_group + 1u;
		if (mesh_groups > limits.maxMeshWorkGroupCount[0] ||
		    draw.instance_count > limits.maxMeshWorkGroupCount[1] ||
		    static_cast<uint64_t>(mesh_groups) * draw.instance_count >
		        limits.maxMeshWorkGroupTotalCount) {
			EXIT("mesh draw exceeds host workgroup limits: %ux%u\n", mesh_groups,
			     draw.instance_count);
		}
	}

	// Mesh shaders read the original guest indices in whole DWORDs by device address. Their buffer
	// exists before the descriptors bind, so creating it merges no buffer this draw binds.
	uint64_t index_begin = 0;
	uint64_t index_end   = 0;
	if (mesh_active && draw.indexed) {
		const auto size = static_cast<uint64_t>(draw.index_count) * index_source.guest_element_size;
		index_begin     = index_source.address & ~uint64_t {3};
		index_end       = (index_source.address + size + 3u) & ~uint64_t {3};
		(void)m_context.GetBufferCache().FindBuffer(index_begin, index_end - index_begin);
	}
	auto&                            bindings = m_graphics_bindings;
	std::array<PreparedBindings*, 4> descriptor_stages {};
	uint32_t                         stage_count = 0;
	for (uint32_t i = 0; i < vertex_stages.size(); i++) {
		bindings.vertex[i].skip_buffer_rebind = false;
		PrepareBindings(state.vertex_info[i].stage, bindings.vertex[i]);
		descriptor_stages[stage_count++] = &bindings.vertex[i];
	}
	if (state.ps_active) {
		const auto resolve_epoch = m_context.GetResolveCache().Epoch();
		const bool ps_bindings_reused =
		    state.ps_unchanged && !m_lod_stats &&
		    m_last_ps_bindings_epoch == resolve_epoch &&
		    m_last_ps_bindings_module == state.ps_input_info.stage.module;
		if (ps_bindings_reused) {
			bindings.pixel.runtime = &state.ps_input_info.stage;
			for (const auto& img: bindings.pixel.images) {
				BindImage(img.image_id, img.desc.type == TextureCache::BindingType::Storage);
			}
			auto&      stream      = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
			const auto draw_window = m_context.GetBufferCache().DrawWindow();
			const auto tick        = m_context.GetCommandScheduler().CurrentTick();
			const auto unmap_epoch = m_context.UnmapEpoch();
			bindings.pixel.skip_buffer_rebind =
			    bindings.pixel.cached_buffers_readonly &&
			    bindings.pixel.cached_buffers_window == draw_window &&
			    bindings.pixel.cached_buffers_tick == tick &&
			    bindings.pixel.cached_buffers_unmap_epoch == unmap_epoch &&
			    stream.Position() - bindings.pixel.cached_buffers_stream_pos <= stream.Size() / 8;
		} else {
			bindings.pixel.skip_buffer_rebind = false;
			PrepareBindings(state.ps_input_info.stage, bindings.pixel);
			m_last_ps_bindings_epoch  = resolve_epoch;
			m_last_ps_bindings_module = state.ps_input_info.stage.module;
		}
		descriptor_stages[stage_count++] = &bindings.pixel;
	} else {
		bindings.pixel.skip_buffer_rebind = false;
		m_last_ps_bindings_epoch          = 0;
		m_last_ps_bindings_module         = nullptr;
	}
	const auto stages = std::span {descriptor_stages.data(), stage_count};
	PrepareGraphicsBindings(stages, m_targets);
	PreparedVertexBuffers vertex_bindings;
	PreparedIndexBuffer   index_binding;
	vk::DeviceAddress     mesh_indices = 0;
	if (!mesh_active) {
		AcquireVertexBuffers(*this, buffer, state.vertex_info[0], vertex_bindings);
		if (index_source.host_data == nullptr && index_source.size != 0) {
			auto&      stream      = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
			const auto draw_window = m_context.GetBufferCache().DrawWindow();
			const auto tick        = m_context.GetCommandScheduler().CurrentTick();
			const auto unmap_epoch = m_context.UnmapEpoch();
			if (m_cached_ib.buffer != nullptr &&
			    m_cached_ib.address == index_source.address &&
			    m_cached_ib.size == index_source.size &&
			    m_cached_ib.guest_element_size == index_source.guest_element_size &&
			    m_cached_ib.draw_window == draw_window && m_cached_ib.tick == tick &&
			    m_cached_ib.unmap_epoch == unmap_epoch &&
			    (!m_cached_ib.is_stream ||
			     stream.Position() - m_cached_ib.stream_pos <= stream.Size() / 8)) {
				index_binding = {m_cached_ib.buffer, m_cached_ib.offset, m_cached_ib.type};
			} else {
				index_binding                  = PrepareIndexBuffer(buffer, index_source);
				m_cached_ib.address            = index_source.address;
				m_cached_ib.size               = index_source.size;
				m_cached_ib.guest_element_size = index_source.guest_element_size;
				m_cached_ib.draw_window        = draw_window;
				m_cached_ib.tick               = tick;
				m_cached_ib.unmap_epoch        = unmap_epoch;
				m_cached_ib.stream_pos         = stream.Position();
				m_cached_ib.is_stream          = (index_binding.buffer == stream.Handle());
				m_cached_ib.buffer             = index_binding.buffer;
				m_cached_ib.offset             = index_binding.offset;
				m_cached_ib.type               = index_binding.type;
			}
		} else {
			index_binding = PrepareIndexBuffer(buffer, index_source);
		}
	} else if (draw.indexed) {
		const auto [indices, offset] =
		    m_context.GetBufferCache().ObtainBuffer(index_begin, index_end - index_begin, false);
		mesh_indices = indices->BufferDeviceAddress() + offset + (index_source.address & 3u);
	}
	std::pair<Buffer*, uint64_t> args_buffer {};
	if (emit.indirect.address != 0) {
		const auto size = static_cast<uint64_t>(emit.indirect.count - 1) * emit.indirect.stride +
		                  (draw.indexed ? sizeof(vk::DrawIndexedIndirectCommand)
		                                : sizeof(vk::DrawIndirectCommand));
		args_buffer = m_context.GetBufferCache().ObtainBuffer(emit.indirect.address, size, false);
		EXIT_IF((args_buffer.second & 3u) != 0);
	}
	auto& pipeline = m_context.GetPipelineCache().GetGraphicsPipeline(buffer, state, m_targets);
	vk::ImageAspectFlags feedback_aspects;
	const auto rendering = AcquireRenderTargets(buffer, m_targets.colors, m_targets.color_count,
	                                            m_targets.depth, feedback_aspects, stages);
	vk::DeviceAddress task_params = 0;
	if (mesh_task) {
		const MeshTaskParams params {
		    .records        = args_buffer.first->BufferDeviceAddress() + args_buffer.second,
		    .index_address  = mesh_indices,
		    .stride         = emit.indirect.stride,
		    .index_size     = index_source.guest_element_size,
		    .index_limit    = draw.index_count,
		    .primitive_size = mesh.InputPrimitiveSize(),
		    .group_step     = mesh.primitives_per_group * mesh.InputPrimitiveStep(),
		    .max_groups     = limits.maxMeshWorkGroupCount[0],
		    .max_instances  = limits.maxMeshWorkGroupCount[1],
		    .max_total      = limits.maxMeshWorkGroupTotalCount,
		};
		auto& stream = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		task_params  = stream.BufferDeviceAddress() + stream.Copy(&params, sizeof(params), 8);
	}

	// Resource preparation above may synchronously finish and restart the scheduler. From this
	// point onward, every operation targets the current command buffer and cannot touch guest
	// memory.
	if (!mesh_active) {
		CommitVertexBuffers(buffer, vertex_bindings);
	}
	CommitBindings(buffer, vk::PipelineBindPoint::eGraphics, pipeline, stages);
	if (!mesh_active) {
		CommitIndexBuffer(buffer, index_binding);
	}
	using ShaderRecompiler::IR::PushData;
	if (mesh_active) {
		std::array<uint32_t, PushData::MeshDrawDwordCount> draw_data {};
		if (mesh_task) {
			draw_data[0] = static_cast<uint32_t>(task_params);
			draw_data[1] = static_cast<uint32_t>(task_params >> 32u);
		} else {
			draw_data = {draw.index_count,
			             static_cast<uint32_t>(emit.vertex_offset),
			             index_source.guest_element_size,
			             static_cast<uint32_t>(mesh_indices),
			             static_cast<uint32_t>(mesh_indices >> 32u)};
		}
		buffer.PushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0, sizeof(draw_data),
		                     draw_data.data());
	}
	if (state.ps_input_info.object_primitive_id) {
		const auto object_id = buffer.GetUserConfig().GetObjectId();
		buffer.PushConstants(pipeline.pipeline_layout, pipeline.push_stages,
		                     PushData::ObjectIdDword * sizeof(uint32_t), sizeof(object_id),
		                     &object_id);
	}
	if (const auto planes = vertex_stages.back().user_clip_planes; planes != 0) {
		buffer.PushConstants(pipeline.pipeline_layout, pipeline.push_stages,
		                     PushData::UserClipPlaneDword * sizeof(uint32_t),
		                     std::bit_width(planes) * 4u * sizeof(uint32_t),
		                     buffer.GetRegisters().GetUserClipPlanes().data());
	}

	auto& dynamic_state = m_context.GetCommandScheduler().GetDynamicState();
	UpdateGraphicsDynamicState(buffer, dynamic_state, vertex_stages.back(), m_targets.depth,
	                           rendering);
	dynamic_state.SetAttachmentFeedbackLoopAspects(feedback_aspects);
	dynamic_state.Commit(m_context.GetGraphics(), buffer);

	vk::PipelineStageFlags shader_write_stages = {};
	for (const auto& stage: vertex_stages) {
		if (HasShaderBufferWrites(stage.stage)) {
			shader_write_stages |= ShaderPipelineStages(NativeShaderStage(stage.logical_stage));
		}
	}
	if (state.ps_active && HasShaderBufferWrites(state.ps_input_info.stage)) {
		shader_write_stages |= vk::PipelineStageFlagBits::eFragmentShader;
	}
	if (shader_write_stages) {
		// As for dispatches, buffer writes wait for earlier accesses to the memory.
		buffer.EndRendering();
		ShaderWriteHazardBarrier(buffer, shader_write_stages);
	}
	buffer.BeginRendering(rendering);
	buffer.BindGraphicsPipeline(pipeline.pipeline);
	auto&         occlusion_queries = m_context.GetOcclusionQueries();
	const int32_t occlusion_query   = occlusion_queries.Begin(buffer);
	if (mesh_task) {
		buffer.DrawMeshTasksEXT(emit.indirect.count, 1, 1);
	} else if (mesh_active) {
		buffer.DrawMeshTasksEXT(mesh_groups, draw.instance_count, 1);
	} else if (args_buffer.first == nullptr) {
		EmitDrawPrimitives(ucfg, buffer, draw, emit);
	} else if (draw.indexed) {
		buffer.DrawIndexedIndirect(args_buffer.first->Handle(), args_buffer.second,
		                           emit.indirect.count, emit.indirect.stride);
	} else {
		buffer.DrawIndirect(args_buffer.first->Handle(), args_buffer.second, emit.indirect.count,
		                    emit.indirect.stride);
	}
	occlusion_queries.End(buffer, occlusion_query);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Draws);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::DrawInstances, draw.instance_count);
	if (g_draw_reuse_telemetry_enabled) {
		g_draw_reuse_telemetry.RecordDraw(buffer, draw, state, m_targets, rendering, pipeline,
		                                  bindings.vertex[0], bindings.pixel, vertex_bindings,
		                                  index_binding, mesh_active,
		                                  emit.indirect.address != 0);
	}

	if (shader_write_stages) {
		buffer.EndRendering();
		ShaderWriteBarrier(buffer, shader_write_stages);
	}
	buffer.FlushRecordChunkIfLarge();
}

// Vulkan offsets for a prepared draw, or nullopt when its indirect records need the CPU:
// quad-list draws for counts, tessellation draws for the index/SGPR prolog and mesh draws without
// room for the task payload. Indirect records carry their own offsets.
static std::optional<DrawEmitInfo> ResolveDrawEmit(const HW::UserConfig&        ucfg,
                                                   const ShaderVertexInputInfo& vs,
                                                   DrawOffsetSource             source,
                                                   int32_t                      first_vertex,
                                                   uint32_t                     first_instance,
                                                   const DrawIndirectArgs&      indirect) {
	if ((indirect.address != 0 || source == DrawOffsetSource::IndirectArgs) &&
	    ucfg.GetIndexOffset() != 0) {
		static std::once_flag warning_once;
		std::call_once(warning_once, [&] {
			Log::WriteToConsoleAndLog(fmt::format(
			    "GPU: indirect draw ignores GE_INDX_OFFSET=0x{:08x}; geometry may be incorrect.\n",
			    ucfg.GetIndexOffset()));
		});
	}
	if (indirect.address != 0) {
		if (!vs.indirect_draw ||
		    ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy ||
		    vs.indirect_offsets != indirect.offsets) {
			return std::nullopt;
		}
		return DrawEmitInfo {.indirect = indirect};
	}
	if (source == DrawOffsetSource::IndirectArgs) {
		// Native fetches consume the patched SGPRs; rewritten fetches need Vulkan offsets.
		return vs.has_dynamic_vertex_fetch ? DrawEmitInfo {first_vertex, first_instance} : DrawEmitInfo {};
	}
	const auto [vertex_offset, instance_offset] = ResolveDrawOffsets(ucfg.GetIndexOffset(), vs);
	return DrawEmitInfo {vertex_offset + first_vertex, instance_offset};
}

bool RenderExecutor::DrawIndex(CommandBuffer& buffer, const DrawIndexArgs& args,
                               DrawRenderState* preprepared_state) {
	KYTY_PROFILER_FUNCTION();

	EXIT_IF(args.offset_source == DrawOffsetSource::DrawState && args.first_instance != 0);
	m_context.GetCommandScheduler().PopPendingOperations();
	auto& ucfg   = buffer.GetUserConfig();
	auto& sh_ctx = buffer.GetShaders();

	Common::LockGuard lock(m_context.GetMutex());
	if (args.index_count == 0 || (args.instance_count == 0 && args.indirect.address == 0)) {
		return true;
	}

	if (ConsumeMetadataColorOperation(buffer) || DepthStencilCopy(buffer) ||
	    ResolveColorTargets(buffer)) {
		ResetBindings();
		return true;
	}

	if (!DrawHasValidVertexShader(sh_ctx)) {
		return true;
	}

	if (graphics_debug_dump_enabled()) {
		LOGF("GraphicsRenderDrawIndex():Shader:\n");
		uc_print("GraphicsRenderDrawIndex():UserConfig:", ucfg);
		hw_print(buffer);

		LOGF("GraphicsRenderDrawIndex():Parameters:\n"
		     "\t index_type_and_size = 0x%08" PRIx32 "\n"
		     "\t index_count         = 0x%08" PRIx32 "\n"
		     "\t index_addr          = 0x%016" PRIx64 "\n"
		     "\t instance_count      = 0x%08" PRIx32 "\n"
		     "\t base_vertex         = 0x%08" PRIx32 "\n"
		     "\t first_instance      = 0x%08" PRIx32 "\n",
		     args.index_type_and_size, args.index_count,
		     reinterpret_cast<uint64_t>(args.index_addr), args.instance_count,
		     static_cast<uint32_t>(args.base_vertex), args.first_instance);
	}

	uc_check(ucfg);

	hw_check(buffer);

	DrawRenderState  local_state;
	DrawRenderState& state = preprepared_state != nullptr ? *preprepared_state : local_state;
	if (preprepared_state == nullptr) {
		state.indirect_offsets = args.indirect.offsets;
		state.indirect_draw    = args.indirect.address != 0;
	}
	if (!GetDrawTopology(ucfg, state.topology)) {
		return true;
	}

	DrawIndexBufferSource index_source {};
	index_source.address = reinterpret_cast<uint64_t>(args.index_addr);
	switch (static_cast<Prospero::IndexType>(args.index_type_and_size)) {
		case Prospero::IndexType::kIndex16: index_source.guest_element_size = 2; break;
		case Prospero::IndexType::kIndex32: index_source.guest_element_size = 4; break;
		case Prospero::IndexType::kIndex8: index_source.guest_element_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", args.index_type_and_size);
	}
	index_source.size = static_cast<uint64_t>(args.index_count) * index_source.guest_element_size;
	state.primitive_restart_enable = ResolvePrimitiveRestart(buffer, index_source);

	std::vector<uint16_t> expanded_indices;
	if (index_source.guest_element_size == 1) {
		EXIT_NOT_IMPLEMENTED(args.index_addr == nullptr);
		const auto* src = static_cast<const uint8_t*>(args.index_addr);
		expanded_indices.resize(args.index_count);
		for (uint32_t i = 0; i < args.index_count; i++) {
			expanded_indices[i] =
			    state.primitive_restart_enable && src[i] == 0xffu ? 0xffffu : src[i];
		}
		index_source.host_data = expanded_indices.data();
		index_source.size      = expanded_indices.size() * sizeof(uint16_t);
	}

	const DrawCallInfo draw {true, args.index_count, args.instance_count};
	if (!PrepareDrawRenderState(buffer, draw, state, preprepared_state != nullptr)) {
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, m_targets, args.index_type_and_size, args.index_addr);
	const auto emit = ResolveDrawEmit(ucfg, state.vertex_info[0], args.offset_source,
	                                  args.base_vertex, args.first_instance, args.indirect);
	if (emit) {
		ExecutePreparedDraw(buffer, draw, state, *emit, index_source);
	}
	ResetBindings();
	return emit.has_value();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool RenderExecutor::DrawAuto(CommandBuffer& buffer, const DrawAutoArgs& args,
                              DrawRenderState* preprepared_state) {
	KYTY_PROFILER_FUNCTION();

	EXIT_IF(args.offset_source == DrawOffsetSource::DrawState && args.first_instance != 0);
	m_context.GetCommandScheduler().PopPendingOperations();
	auto& ucfg   = buffer.GetUserConfig();
	auto& sh_ctx = buffer.GetShaders();

	Common::LockGuard lock(m_context.GetMutex());
	if (args.indirect.address == 0 && (args.vertex_count == 0 || args.instance_count == 0)) {
		return true;
	}

	if (ConsumeMetadataColorOperation(buffer) || DepthStencilCopy(buffer) ||
	    ResolveColorTargets(buffer)) {
		ResetBindings();
		return true;
	}

	if (!DrawHasValidVertexShader(sh_ctx)) {
		return true;
	}

	if (graphics_debug_dump_enabled()) {
		LOGF("GraphicsRenderDrawIndexAuto():Shader:\n");
		uc_print("GraphicsRenderDrawIndexAuto():UserConfig:", ucfg);
		hw_print(buffer);

		LOGF("GraphicsRenderDrawIndexAuto():Parameters:\n"
		     "\t vertex_count        = 0x%08" PRIx32 "\n"
		     "\t instance_count      = 0x%08" PRIx32 "\n"
		     "\t first_vertex        = 0x%08" PRIx32 "\n"
		     "\t first_instance      = 0x%08" PRIx32 "\n",
		     args.vertex_count, args.instance_count, args.first_vertex, args.first_instance);
	}

	uc_check(ucfg);

	hw_check(buffer);

	const DrawCallInfo draw {false, args.vertex_count, args.instance_count};

	DrawRenderState  local_state;
	DrawRenderState& state = preprepared_state != nullptr ? *preprepared_state : local_state;
	if (preprepared_state == nullptr) {
		state.indirect_offsets = args.indirect.offsets;
		state.indirect_draw    = args.indirect.address != 0;
	}
	if (!GetDrawTopology(ucfg, state.topology)) {
		ResetBindings();
		return true;
	}
	if (!PrepareDrawRenderState(buffer, draw, state, preprepared_state != nullptr)) {
		ResetBindings();
		return true;
	}

	const bool rect_list = Prospero::IsRectList(ucfg.GetPrimType());
	if (rect_list && state.vertex_info[0].buffers_num == 0 &&
	    state.vertex_info[0].stage.module->info.param_export_mask == 0 &&
	    state.ps_input_info.input_num != 0) {
		if (graphics_debug_dump_enabled()) {
			LOGF("DrawIndexAuto: skipping rect-list draw with no VS param exports and PS inputs: "
			     "ps_inputs=%u ps=0x%016" PRIx64 " es=0x%016" PRIx64 " gs=0x%016" PRIx64 "\n",
			     state.ps_input_info.input_num, sh_ctx.GetPs().ps_regs.data_addr,
			     sh_ctx.GetVs().es_regs.data_addr, sh_ctx.GetVs().gs_regs.data_addr);
		}
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, m_targets, 0, nullptr);
	const auto emit = ResolveDrawEmit(ucfg, state.vertex_info[0], args.offset_source,
	                                  static_cast<int32_t>(args.first_vertex), args.first_instance,
	                                  args.indirect);
	if (emit) {
		ExecutePreparedDraw(buffer, draw, state, *emit, {});
	}
	ResetBindings();
	return emit.has_value();
}

bool RenderExecutor::ResolveColorTargets(CommandBuffer& buffer) {
	const auto& hw = buffer.GetRegisters();
	if (hw.GetColorControl().mode != 3) {
		return false;
	}
	InvalidateCachedTargets();

	const auto& src_rt = hw.GetRenderTarget(0);
	const auto& dst_rt = hw.GetRenderTarget(1);
	if (src_rt.base.addr == 0 || dst_rt.base.addr == 0) {
		return false;
	}

	RenderColorInfo src {};
	RenderColorInfo dst {};
	ResolveRenderColorTarget(buffer, src, 0, true, true);
	ResolveRenderColorTarget(buffer, dst, 1, true, true);
	if (src.desc.info.data.address == dst.desc.info.data.address &&
	    src.guest_mip_level == dst.guest_mip_level &&
	    src.guest_array_layer == dst.guest_array_layer) {
		return true;
	}

	auto& cache = m_context.GetTextureCache();
	cache.MarkGpuWritten(dst.image_id);
	auto& source      = cache.GetImage(src.image_id);
	auto& destination = cache.GetImage(dst.image_id);
	destination.Resolve(source,
	                    {src.desc.view_info.base_level, 1, src.desc.view_info.base_layer, 1},
	                    {dst.desc.view_info.base_level, 1, dst.desc.view_info.base_layer, 1});
	return true;
}

} // namespace Libs::Graphics
