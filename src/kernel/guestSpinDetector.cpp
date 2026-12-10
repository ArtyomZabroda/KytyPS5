#include "kernel/guestSpinDetector.h"

#include "common/singleton.h"
#include "common/threads.h"
#include "loader/runtimeLinker.h"

#include <Zydis/Zydis.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
#include <linux/perf_event.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::LibKernel {

namespace {

ZydisDecoder& GetSpinZydisDecoder() {
	static ZydisDecoder decoder = []() {
		ZydisDecoder d {};
		ZydisDecoderInit(&d, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
		return d;
	}();
	return decoder;
}

bool IsHeavyComputeInstruction(const ZydisDecodedInstruction& insn) {
	switch (insn.meta.category) {
		case ZYDIS_CATEGORY_X87_ALU:
		case ZYDIS_CATEGORY_SSE:
		case ZYDIS_CATEGORY_AVX:
		case ZYDIS_CATEGORY_AVX2:
		case ZYDIS_CATEGORY_AVX512:
		case ZYDIS_CATEGORY_FMA4:
		case ZYDIS_CATEGORY_AES:
		case ZYDIS_CATEGORY_SHA:
		case ZYDIS_CATEGORY_PCLMULQDQ: return true;
		default: break;
	}
	switch (insn.mnemonic) {
		case ZYDIS_MNEMONIC_MUL:
		case ZYDIS_MNEMONIC_IMUL:
		case ZYDIS_MNEMONIC_DIV:
		case ZYDIS_MNEMONIC_IDIV: return true;
		default: return false;
	}
}

bool IsCasInstruction(const ZydisDecodedInstruction& insn) {
	switch (insn.mnemonic) {
		case ZYDIS_MNEMONIC_CMPXCHG:
		case ZYDIS_MNEMONIC_CMPXCHG8B:
		case ZYDIS_MNEMONIC_CMPXCHG16B:
		case ZYDIS_MNEMONIC_XCHG: return true;
		default: return false;
	}
}

ZydisRegister EnclosingGpr(ZydisRegister reg) {
	if (reg == ZYDIS_REGISTER_NONE) {
		return ZYDIS_REGISTER_NONE;
	}
	return ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, reg);
}

bool TryGetBackwardBranchTarget(
    const ZydisDecodedInstruction& insn,
    const std::array<ZydisDecodedOperand, ZYDIS_MAX_OPERAND_COUNT>& operands, uint64_t insn_addr,
    uint64_t* out_target) {
	if (insn.meta.category != ZYDIS_CATEGORY_COND_BR &&
	    insn.meta.category != ZYDIS_CATEGORY_UNCOND_BR) {
		return false;
	}
	for (uint8_t i = 0; i < insn.operand_count_visible; ++i) {
		if (operands[i].type != ZYDIS_OPERAND_TYPE_IMMEDIATE) {
			continue;
		}
		uint64_t target = 0;
		if (ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&insn, &operands[i], insn_addr, &target)) &&
		    target < insn_addr) {
			*out_target = target;
			return true;
		}
	}
	return false;
}

} // namespace

SpinCodeVerdict ClassifySpinCodeWindow(const uint8_t* code, size_t size, uint64_t base_addr,
                                       uint64_t cluster_start, uint64_t cluster_end) {
	if (code == nullptr || size == 0 || cluster_start < base_addr || cluster_end < cluster_start ||
	    cluster_start >= base_addr + size) {
		return SpinCodeVerdict::Unknown;
	}

	constexpr uint64_t MAX_LOOP_BYTES = 256;
	auto&              decoder        = GetSpinZydisDecoder();
	const uint64_t     buf_end        = base_addr + size;

	// Pass 1: decode forward from cluster_start (an exact instruction boundary from PERF_SAMPLE_IP)
	// to find the tightest backward branch enclosing the hot cluster.
	const uint64_t scan_end   = std::min(buf_end, cluster_end + 64);
	uint64_t       loop_start = 0;
	uint64_t       loop_end   = 0;
	bool           found_loop = false;

	uint64_t pc = cluster_start;
	while (pc < scan_end) {
		ZydisDecodedInstruction                                  insn {};
		std::array<ZydisDecodedOperand, ZYDIS_MAX_OPERAND_COUNT> operands {};
		const auto status = ZydisDecoderDecodeFull(&decoder, code + (pc - base_addr),
		                                           buf_end - pc, &insn, operands.data());
		if (!ZYAN_SUCCESS(status) || insn.length == 0) {
			break;
		}
		uint64_t target = 0;
		if (TryGetBackwardBranchTarget(insn, operands, pc, &target) && target >= base_addr &&
		    (pc + insn.length) - target <= MAX_LOOP_BYTES && target <= cluster_end) {
			loop_start = target;
			loop_end   = pc + insn.length;
			found_loop = true;
			break;
		}
		if (insn.meta.category == ZYDIS_CATEGORY_RET) {
			break;
		}
		pc += insn.length;
	}

	if (!found_loop || loop_end <= loop_start || loop_end > buf_end) {
		return SpinCodeVerdict::Unknown;
	}

	// Pass 2: decode the exact loop body [loop_start, loop_end) from the known branch target.
	bool has_pause             = false;
	bool has_cas               = false;
	bool has_mem_read          = false;
	bool has_indexed_mem       = false;
	bool has_non_cas_mem_write = false;
	bool has_call              = false;
	bool has_heavy_compute     = false;

	std::unordered_set<ZydisRegister> mem_base_regs;
	std::unordered_set<ZydisRegister> written_regs;

	pc = loop_start;
	while (pc < loop_end) {
		ZydisDecodedInstruction                                  insn {};
		std::array<ZydisDecodedOperand, ZYDIS_MAX_OPERAND_COUNT> operands {};
		const auto status = ZydisDecoderDecodeFull(&decoder, code + (pc - base_addr),
		                                           loop_end - pc, &insn, operands.data());
		if (!ZYAN_SUCCESS(status) || insn.length == 0) {
			return SpinCodeVerdict::Unknown;
		}
		if (IsHeavyComputeInstruction(insn)) {
			has_heavy_compute = true;
		}
		if (insn.mnemonic == ZYDIS_MNEMONIC_PAUSE) {
			has_pause = true;
		}
		const bool is_cas = IsCasInstruction(insn);
		if (is_cas) {
			has_cas = true;
		}
		if (insn.meta.category == ZYDIS_CATEGORY_CALL) {
			has_call = true;
		}

		for (uint8_t i = 0; i < insn.operand_count_visible; ++i) {
			const auto& op = operands[i];
			if (op.type == ZYDIS_OPERAND_TYPE_MEMORY) {
				if ((op.actions & ZYDIS_OPERAND_ACTION_READ) != 0) {
					has_mem_read = true;
				}
				if ((op.actions & ZYDIS_OPERAND_ACTION_WRITE) != 0 && !is_cas) {
					has_non_cas_mem_write = true;
				}
				if (op.mem.index != ZYDIS_REGISTER_NONE) {
					has_indexed_mem = true;
				}
				const auto base = EnclosingGpr(op.mem.base);
				if (base != ZYDIS_REGISTER_NONE && base != ZYDIS_REGISTER_RIP &&
				    base != ZYDIS_REGISTER_RSP && base != ZYDIS_REGISTER_RBP) {
					mem_base_regs.insert(base);
				}
			} else if (op.type == ZYDIS_OPERAND_TYPE_REGISTER &&
			           (op.actions & ZYDIS_OPERAND_ACTION_WRITE) != 0) {
				const auto reg = EnclosingGpr(op.reg.value);
				if (reg != ZYDIS_REGISTER_NONE) {
					written_regs.insert(reg);
				}
			}
		}

		pc += insn.length;
	}

	bool mem_base_mutated = false;
	for (const auto base: mem_base_regs) {
		if (written_regs.contains(base)) {
			mem_base_mutated = true;
			break;
		}
	}

	if (has_heavy_compute) {
		return SpinCodeVerdict::ComputeLoop;
	}
	if (has_pause) {
		return SpinCodeVerdict::SpinLoop;
	}
	if (has_cas && !has_indexed_mem && !mem_base_mutated && !has_non_cas_mem_write) {
		return SpinCodeVerdict::SpinLoop;
	}
	if (has_mem_read && !has_indexed_mem && !mem_base_mutated && !has_non_cas_mem_write &&
	    !has_call && (loop_end - loop_start) <= 96) {
		return SpinCodeVerdict::SpinLoop;
	}
	return SpinCodeVerdict::Unknown;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX

namespace {

struct ThreadSchedStat {
	uint64_t cpu_ns       = 0;
	uint64_t runnable_ns = 0;
	uint64_t dispatches  = 0;
};

std::optional<ThreadSchedStat> ReadLinuxThreadSchedStat(uint64_t tid) {
	std::ifstream file("/proc/self/task/" + std::to_string(tid) + "/schedstat");
	ThreadSchedStat stat;
	if (!(file >> stat.cpu_ns >> stat.runnable_ns >> stat.dispatches) ||
	    (stat.cpu_ns == 0 && stat.runnable_ns == 0 && stat.dispatches == 0)) {
		return std::nullopt;
	}
	return stat;
}

std::optional<ThreadSchedStat> SchedStatDelta(const std::optional<ThreadSchedStat>& previous,
                                             const std::optional<ThreadSchedStat>& current) {
	if (!previous || !current || current->cpu_ns < previous->cpu_ns ||
	    current->runnable_ns < previous->runnable_ns || current->dispatches < previous->dispatches) {
		return std::nullopt;
	}
	return ThreadSchedStat {current->cpu_ns - previous->cpu_ns,
	                        current->runnable_ns - previous->runnable_ns,
	                        current->dispatches - previous->dispatches};
}

bool HasSignificantRunnableDelay(const ThreadSchedStat& delta, double elapsed_ns) {
	// Protect short dispatches that repeatedly wait for CPU. Runnable delay alone can also be
	// large for sustained CPU consumers on an oversubscribed host.
	constexpr uint64_t MAX_MEAN_DISPATCH_NS = 250'000;
	return delta.dispatches > 0 && static_cast<double>(delta.runnable_ns) >= elapsed_ns * 0.05 &&
	       delta.runnable_ns >= delta.cpu_ns / 2 &&
	       delta.cpu_ns / delta.dispatches <= MAX_MEAN_DISPATCH_NS;
}

bool ReadLinuxThreadCpuTicks(uint64_t tid, uint64_t* out_ticks) {
	std::ifstream file("/proc/self/task/" + std::to_string(tid) + "/stat");
	std::string   line;
	if (!std::getline(file, line)) {
		return false;
	}
	const auto rparen = line.rfind(')');
	if (rparen == std::string::npos || rparen + 2 >= line.size()) {
		return false;
	}
	const char* p     = line.c_str() + rparen + 2;
	int         field = 3;
	uint64_t    utime = 0;
	uint64_t    stime = 0;
	while (*p != '\0' && field <= 15) {
		while (*p == ' ') {
			++p;
		}
		if (field == 14) {
			utime = std::strtoull(p, nullptr, 10);
		} else if (field == 15) {
			stime = std::strtoull(p, nullptr, 10);
		}
		while (*p != '\0' && *p != ' ') {
			++p;
		}
		++field;
	}
	*out_ticks = utime + stime;
	return true;
}

struct PerfRingSampler {
	int    fd        = -1;
	void*  mmap_base = nullptr;
	size_t mmap_size = 0;
	size_t page_size = 0;

	~PerfRingSampler() { Close(); }

	bool Open(uint64_t tid, bool* out_permission_denied) {
		Close();
		const long ps = sysconf(_SC_PAGESIZE);
		if (ps <= 0) {
			return false;
		}
		page_size = static_cast<size_t>(ps);
		// 1 metadata page + 2 data pages (12 KiB on 4K pages): plenty for 250 ms @ 500 Hz.
		mmap_size = page_size * 3;

		perf_event_attr attr {};
		attr.type           = PERF_TYPE_SOFTWARE;
		attr.size           = sizeof(attr);
		attr.config         = PERF_COUNT_SW_TASK_CLOCK;
		attr.sample_period  = 2'000'000; // 2 ms (500 Hz)
		attr.sample_type    = PERF_SAMPLE_IP;
		attr.exclude_kernel = 1;
		attr.exclude_hv     = 1;
		attr.disabled       = 0;

		const long ret = syscall(SYS_perf_event_open, &attr, static_cast<pid_t>(tid), -1, -1,
		                         PERF_FLAG_FD_CLOEXEC);
		if (ret < 0) {
			if (errno == EACCES || errno == EPERM || errno == ENOSYS) {
				*out_permission_denied = true;
			}
			return false;
		}
		fd = static_cast<int>(ret);

		void* mem = mmap(nullptr, mmap_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
		if (mem == MAP_FAILED) {
			Close();
			return false;
		}
		mmap_base = mem;
		return true;
	}

	void Close() {
		if (mmap_base != nullptr) {
			munmap(mmap_base, mmap_size);
			mmap_base = nullptr;
		}
		if (fd >= 0) {
			close(fd);
			fd = -1;
		}
		mmap_size = 0;
	}

	[[nodiscard]] bool IsOpen() const { return fd >= 0 && mmap_base != nullptr; }

	void DrainIps(std::vector<uint64_t>* out_ips) {
		out_ips->clear();
		if (!IsOpen()) {
			return;
		}
		auto*          meta      = static_cast<perf_event_mmap_page*>(mmap_base);
		const size_t   data_size = mmap_size - page_size;
		const size_t   data_mask = data_size - 1;
		const uint8_t* data_base = static_cast<const uint8_t*>(mmap_base) + page_size;

		const uint64_t head = __atomic_load_n(&meta->data_head, __ATOMIC_ACQUIRE);
		uint64_t       tail = meta->data_tail;

		auto read_bytes = [&](uint64_t offset, void* dst, size_t len) {
			const size_t pos   = static_cast<size_t>(offset) & data_mask;
			const size_t first = std::min(len, data_size - pos);
			std::memcpy(dst, data_base + pos, first);
			if (first < len) {
				std::memcpy(static_cast<uint8_t*>(dst) + first, data_base, len - first);
			}
		};

		while (tail + sizeof(perf_event_header) <= head) {
			perf_event_header hdr {};
			read_bytes(tail, &hdr, sizeof(hdr));
			if (hdr.size < sizeof(perf_event_header) || tail + hdr.size > head) {
				tail = head;
				break;
			}
			if (hdr.type == PERF_RECORD_SAMPLE &&
			    hdr.size >= sizeof(perf_event_header) + sizeof(uint64_t)) {
				uint64_t ip = 0;
				read_bytes(tail + sizeof(perf_event_header), &ip, sizeof(ip));
				if (ip != 0) {
					out_ips->push_back(ip);
				}
			}
			tail += hdr.size;
		}
		__atomic_store_n(&meta->data_tail, tail, __ATOMIC_RELEASE);
	}
};

} // namespace

struct GuestSpinDetector::Impl {
	struct ThreadState {
		std::optional<ThreadSchedStat>   sched_stat;
		std::optional<uint64_t>          ticks;
		int                             spin_streak    = 0;
		int                             no_spin_streak = 0;
		bool                            evicted        = false;
		uint64_t                        seen_gen       = 0;
		Common::Thread::SavedCpuAffinity saved_affinity {};
		PerfRingSampler                 sampler;
	};

	struct CacheKey {
		int32_t  program_id = -1;
		uint64_t rva        = 0;
		bool     operator==(const CacheKey& other) const = default;
	};

	struct CacheKeyHash {
		size_t operator()(const CacheKey& k) const {
			return std::hash<int32_t>()(k.program_id) ^ (std::hash<uint64_t>()(k.rva) << 1u);
		}
	};

	SpinCodeVerdict ClassifyCluster(uint64_t cluster_start, uint64_t cluster_end) {
		auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();
		if (rt == nullptr) {
			return SpinCodeVerdict::Unknown;
		}

		// Copy executable segment bytes while RuntimeLinker holds its loader lock so UnloadProgram
		// cannot race with memory reads.
		std::array<uint8_t, 512>                  buf {};
		Loader::RuntimeLinker::ExecutableCodeWindow win {};
		if (!rt->CopyExecutableCodeWindow(cluster_start, cluster_end, buf.data(), buf.size(),
		                                  &win)) {
			return SpinCodeVerdict::Unknown;
		}

		const CacheKey key {win.program_id, win.rva};
		if (const auto it = code_cache.find(key); it != code_cache.end()) {
			return it->second;
		}

		const auto verdict =
		    ClassifySpinCodeWindow(buf.data(), win.len, win.win_start, cluster_start, cluster_end);
		if (code_cache.size() >= 1024) {
			code_cache.clear();
		}
		code_cache.emplace(key, verdict);
		return verdict;
	}

	void RestoreIfEvicted(uint64_t tid, ThreadState& st) {
		if (!st.evicted) {
			return;
		}
		if (Common::Thread::RestoreThreadAffinity(tid, &st.saved_affinity)) {
			st.evicted = false;
		}
	}

	void Tick(const std::vector<SpinCandidateSnapshot>& threads, double elapsed_sec) {
		if (elapsed_sec <= 0.0 || !Common::Thread::HasProtectedGuestCore()) {
			return;
		}
		const long clk_tck = sysconf(_SC_CLK_TCK);
		if (clk_tck <= 0) {
			return;
		}

		size_t guest_logical_cpus = 0;
		for (const auto& core: Common::Thread::GetGuestPhysicalCores()) {
			guest_logical_cpus += core.size();
		}
		if (guest_logical_cpus < 2) {
			return;
		}

		++sample_gen;

		// Delay candidates include all guest priorities. Keep the original priority filter for
		// spin profiling and for the CPU-pressure fallback.
		struct MeasuredThread {
			const SpinCandidateSnapshot* info;
			ThreadState*                 state;
			double                       cpu_pct;
			bool                         delayed;
		};
		std::vector<MeasuredThread> measured;
		measured.reserve(threads.size());
		const double elapsed_ns          = elapsed_sec * 1e9;
		double       total_guest_cpu_pct = 0.0;
		bool         have_schedstats     = false;
		bool         has_delayed_guest   = false;

		for (const auto& info: threads) {
			if (info.host_tid == 0) {
				continue;
			}
			auto& st    = states.try_emplace(info.host_tid).first->second;
			st.seen_gen = sample_gen;

			const auto current_stat = ReadLinuxThreadSchedStat(info.host_tid);
			const auto delta        = SchedStatDelta(st.sched_stat, current_stat);
			st.sched_stat           = current_stat;
			have_schedstats |= current_stat.has_value();

			const bool delayed = delta && HasSignificantRunnableDelay(*delta, elapsed_ns) &&
			                     Common::Thread::CanThreadUseProtectedGuestCore(info.host_tid);
			has_delayed_guest |= delayed;

			// If a previously evicted thread moved out of default priority (696..720), restore its
			// affinity immediately before skipping it.
			if (info.guest_priority < 696 || info.guest_priority > 720) {
				RestoreIfEvicted(info.host_tid, st);
				st.sampler.Close();
				st.ticks.reset();
				st.spin_streak    = 0;
				st.no_spin_streak = 0;
				continue;
			}

			double cpu_pct = 0.0;
			if (current_stat) {
				if (delta) {
					cpu_pct = 100.0 * static_cast<double>(delta->cpu_ns) / elapsed_ns;
				}
				st.ticks.reset();
			} else {
				uint64_t ticks = 0;
				if (ReadLinuxThreadCpuTicks(info.host_tid, &ticks)) {
					if (st.ticks && ticks >= *st.ticks) {
						cpu_pct = 100.0 * static_cast<double>(ticks - *st.ticks) /
						          (static_cast<double>(clk_tck) * elapsed_sec);
					}
					st.ticks = ticks;
				} else {
					st.ticks.reset();
				}
			}
			total_guest_cpu_pct += cpu_pct;
			measured.push_back({&info, &st, cpu_pct, delayed});
		}

		// Use the old utilization heuristic only when no guest thread supplied schedstat.
		// A readable counter that has not advanced can be a legitimate zero-delay observation.
		const double pressure_threshold =
		    std::max(100.0, static_cast<double>(guest_logical_cpus > 2 ? guest_logical_cpus - 2 : 1) *
		                        75.0);
		const bool protect_core =
		    have_schedstats ? has_delayed_guest : total_guest_cpu_pct >= pressure_threshold;

		// Pass 2: sample hot candidates (>= 40% CPU so oversubscribed 4C/8T hosts still qualify)
		// and apply/expire affinity-only eviction with TTL.
		std::vector<uint64_t> ips;
		for (const auto& m: measured) {
			const auto& info = *m.info;
			auto&       st   = *m.state;

			if (!perf_unavailable && m.cpu_pct >= 40.0 && !st.sampler.IsOpen()) {
				st.sampler.Open(info.host_tid, &perf_unavailable);
			} else if (m.cpu_pct < 30.0 && st.sampler.IsOpen()) {
				st.sampler.Close();
			}

			bool confirmed_spin = false;
			if (m.cpu_pct >= 40.0 && info.max_consecutive_hle_ebusy >= 256) {
				confirmed_spin = true;
			} else if (st.sampler.IsOpen()) {
				st.sampler.DrainIps(&ips);
				if (ips.size() >= 24) {
					std::ranges::sort(ips);
					size_t best_l = 0;
					size_t best_r = 0;
					size_t l      = 0;
					for (size_t r = 0; r < ips.size(); ++r) {
						while (ips[r] - ips[l] > 128) {
							++l;
						}
						if (r - l > best_r - best_l) {
							best_l = l;
							best_r = r;
						}
					}
					const size_t cluster_count = best_r - best_l + 1;
					if (cluster_count * 2 >= ips.size() &&
					    ClassifyCluster(ips[best_l], ips[best_r]) == SpinCodeVerdict::SpinLoop) {
						confirmed_spin = true;
					}
				}
			}

			if (confirmed_spin && protect_core && !m.delayed) {
				st.spin_streak++;
				st.no_spin_streak = 0;
				if (!st.evicted && st.spin_streak >= 2) {
					st.evicted = Common::Thread::EvictThreadFromProtectedCore(info.host_tid,
					                                                        &st.saved_affinity);
				}
			} else {
				st.spin_streak = 0;
				if (st.evicted) {
					st.no_spin_streak++;
					// TTL: restore affinity after 4 unconfirmed windows (1.0 s), whether the
					// thread calmed down, switched to compute, or samples became unknown.
					if (st.no_spin_streak >= 4) {
						RestoreIfEvicted(info.host_tid, st);
					}
				}
			}
		}

		// Clean up exited threads (and restore affinity if a thread disappeared from candidates
		// while still alive).
		for (auto it = states.begin(); it != states.end();) {
			if (it->second.seen_gen != sample_gen) {
				RestoreIfEvicted(it->first, it->second);
				it = states.erase(it);
			} else {
				++it;
			}
		}
	}

	bool                                                        perf_unavailable = false;
	uint64_t                                                    sample_gen       = 0;
	std::unordered_map<uint64_t, ThreadState>                    states;
	std::unordered_map<CacheKey, SpinCodeVerdict, CacheKeyHash> code_cache;
};

GuestSpinDetector::GuestSpinDetector(): m_impl(new Impl()) {}
GuestSpinDetector::~GuestSpinDetector() {
	delete m_impl;
}

void GuestSpinDetector::Tick(const std::vector<SpinCandidateSnapshot>& threads,
                             double elapsed_sec) {
	m_impl->Tick(threads, elapsed_sec);
}

#endif // KYTY_PLATFORM == KYTY_PLATFORM_LINUX

} // namespace Libs::LibKernel
