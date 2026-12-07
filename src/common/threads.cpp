#include "common/threads.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono> // IWYU pragma: keep
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <unordered_map>

#ifdef __linux__
#include <fstream>
#include <sched.h>
#include <string>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
// IWYU pragma: no_include <winbase.h>
#include <bitset>
#endif

namespace Common {

namespace {

constexpr int      GUEST_CPU_COUNT  = 13;
constexpr uint64_t GUEST_CPU_MASK   = (1ull << GUEST_CPU_COUNT) - 1;
constexpr uint64_t GUEST_CORE6_MASK = 1ull << 12;

int CountLogicalCpus(const std::vector<Thread::PhysicalCoreInfo>& cores) {
	int total = 0;
	for (const auto& c: cores) {
		total += static_cast<int>(c.siblings.size());
	}
	return total;
}

std::vector<size_t> RankCores(const std::vector<Thread::PhysicalCoreInfo>& cores) {
	std::vector<size_t> ranked(cores.size());
	for (size_t i = 0; i < cores.size(); ++i) {
		ranked[i] = i;
	}
	std::ranges::sort(ranked, [&](size_t a, size_t b) {
		const auto& ca = cores[a];
		const auto& cb = cores[b];
		return std::tuple(!ca.is_efficiency_core, ca.performance, ca.frequency, ca.lowest_cpu) >
		       std::tuple(!cb.is_efficiency_core, cb.performance, cb.frequency, cb.lowest_cpu);
	});
	return ranked;
}

constexpr bool IsGpuWorkerRole(Thread::HostThreadRole role) noexcept {
	return role == Thread::HostThreadRole::GpuWorker ||
	       role == Thread::HostThreadRole::GpuPoolWorker;
}

std::atomic<uint64_t> g_gpu_pool_spin_ns {0};

} // namespace

std::pair<int, int> Thread::ComputeGpuBudgetBounds(const std::vector<PhysicalCoreInfo>& cores,
                                                   int active_gpu_workers) {
	const int p = static_cast<int>(cores.size());
	const int l = CountLogicalCpus(cores);
	if (p < 4 || (p == 4 && l < 8)) {
		return {0, 0};
	}
	const int workers = std::max(0, active_gpu_workers);
	int       min_b   = 1;
	int       max_b   = 1;
	if (p == 4) {
		min_b = 1;
		max_b = workers >= 2 ? 2 : 1;
	} else if (p <= 6) {
		min_b = 1;
		max_b = workers > 0 ? 2 : 1;
	} else if (p <= 8) {
		min_b = 1;
		max_b = std::min(3, 1 + workers);
	} else if (p <= 12) {
		min_b = workers > 0 ? 2 : 1;
		max_b = std::min(4, 1 + workers);
	} else {
		min_b = workers > 0 ? 2 : 1;
		max_b = std::min(std::min(6, p - 7), 1 + workers);
	}
	max_b = std::max(1, max_b);
	min_b = std::min(min_b, max_b);
	return {min_b, max_b};
}

Thread::CoreAllocationPlan Thread::ComputeCoreAllocationPlan(
    const std::vector<PhysicalCoreInfo>& cores, int requested_gpu_budget,
    int active_gpu_workers) {
	CoreAllocationPlan plan;
	if (cores.empty()) {
		return plan;
	}

	const auto [min_b, max_b] = ComputeGpuBudgetBounds(cores, active_gpu_workers);
	plan.gpu_budget_min       = min_b;
	plan.gpu_budget_max       = max_b;
	const int budget          = std::clamp(requested_gpu_budget, min_b, max_b);
	plan.active_gpu_budget    = budget;

	const size_t      p = cores.size();
	std::vector<bool> is_reserved(p, false);
	int               primary_llc = 0;

	if (budget >= 1) {
		const auto          ranked      = RankCores(cores);
		const size_t        primary_idx = ranked[0];
		const PhysicalCoreInfo& primary = cores[primary_idx];
		is_reserved[primary_idx]        = true;
		primary_llc                     = primary.llc_id;

		std::vector<size_t> worker_indices;
		const int           needed_workers = budget - 1;
		for (const size_t idx: ranked) {
			if (static_cast<int>(worker_indices.size()) >= needed_workers) {
				break;
			}
			if (!is_reserved[idx] && cores[idx].llc_id == primary_llc) {
				is_reserved[idx] = true;
				worker_indices.push_back(idx);
			}
		}
		for (const size_t idx: ranked) {
			if (static_cast<int>(worker_indices.size()) >= needed_workers) {
				break;
			}
			if (!is_reserved[idx]) {
				is_reserved[idx] = true;
				worker_indices.push_back(idx);
			}
		}

		if (budget == 1) {
			if (active_gpu_workers > 0 && primary.siblings.size() >= 2) {
				plan.gpu_primary_cpus.push_back(primary.siblings[0]);
				plan.gpu_worker_cpus.push_back(primary.siblings[1]);
				plan.gpu_shares_primary_smt = true;
			} else {
				plan.gpu_primary_cpus       = primary.siblings;
				plan.gpu_worker_cpus        = primary.siblings;
				plan.gpu_shares_primary_smt = false;
			}
		} else {
			plan.gpu_primary_cpus       = primary.siblings;
			plan.gpu_shares_primary_smt = false;
			for (const size_t idx: worker_indices) {
				plan.gpu_worker_cpus.insert(plan.gpu_worker_cpus.end(),
				                            cores[idx].siblings.begin(),
				                            cores[idx].siblings.end());
			}
		}
		if (plan.gpu_worker_cpus.size() >= 2) {
			plan.gpu_pool_worker_cpus.assign(plan.gpu_worker_cpus.begin() + 1,
			                                 plan.gpu_worker_cpus.end());
			plan.gpu_pool_isolated = true;
		} else {
			plan.gpu_pool_worker_cpus = plan.gpu_worker_cpus;
			plan.gpu_pool_isolated    = false;
		}
	}

	for (size_t i = 0; i < p; ++i) {
		if (!is_reserved[i]) {
			plan.guest_core_indices.push_back(i);
		}
	}
	std::ranges::sort(plan.guest_core_indices, [&](size_t a, size_t b) {
		return cores[a].lowest_cpu < cores[b].lowest_cpu;
	});

	if (budget >= 1) {
		std::map<int, int> other_llc_p_counts;
		for (const size_t idx: plan.guest_core_indices) {
			if (!cores[idx].is_efficiency_core && cores[idx].llc_id != primary_llc) {
				other_llc_p_counts[cores[idx].llc_id]++;
			}
		}
		int preferred_guest_llc = -1;
		int best_count          = 0;
		for (const auto& [llc, cnt]: other_llc_p_counts) {
			if (cnt >= 7 && cnt > best_count) {
				best_count          = cnt;
				preferred_guest_llc = llc;
			}
		}
		if (preferred_guest_llc >= 0) {
			std::ranges::stable_partition(plan.guest_core_indices, [&](size_t idx) {
				return !cores[idx].is_efficiency_core && cores[idx].llc_id == preferred_guest_llc;
			});
		}
	}

	for (const size_t idx: plan.guest_core_indices) {
		const auto& sibs = cores[idx].siblings;
		plan.guest_all_cpus.insert(plan.guest_all_cpus.end(), sibs.begin(), sibs.end());
	}

	if (plan.guest_core_indices.size() >= 7 || plan.guest_core_indices.size() <= 4) {
		// On >=7 guest cores each PS5 core maps 1:1; on constrained guest domains (<=4 physical
		// cores, e.g. 6C/12T with 2 GPU cores), let both Core 0-5 and Core 6 guest threads share
		// the full guest domain symmetrically so neither pool starves on a single logical CPU.
		plan.guest_pool_cpus  = plan.guest_all_cpus;
		plan.guest_core6_cpus = plan.guest_all_cpus;
	} else {
		const int core6_cpu = cores[plan.guest_core_indices.back()].siblings.back();
		plan.guest_core6_cpus.push_back(core6_cpu);
		for (const int cpu: plan.guest_all_cpus) {
			if (cpu != core6_cpu) {
				plan.guest_pool_cpus.push_back(cpu);
			}
		}
		if (plan.guest_pool_cpus.empty()) {
			plan.guest_pool_cpus = plan.guest_all_cpus;
		}
	}

	for (const size_t idx: plan.guest_core_indices) {
		if (cores[idx].is_efficiency_core) {
			const auto& sibs = cores[idx].siblings;
			plan.host_background_cpus.insert(plan.host_background_cpus.end(), sibs.begin(),
			                                 sibs.end());
		}
	}
	if (plan.host_background_cpus.empty()) {
		plan.host_background_cpus = plan.guest_pool_cpus;
	}

	return plan;
}

namespace {

int RecommendedGpuWorkerCountForTopology(const std::vector<Thread::PhysicalCoreInfo>& cores) {
	if (cores.empty()) {
		return 0;
	}
	const auto [min_b, max_b] = Thread::ComputeGpuBudgetBounds(cores, 8);
	(void)min_b;
	if (max_b <= 0) {
		return 0;
	}
	const auto plan = Thread::ComputeCoreAllocationPlan(cores, max_b, 8);
	return std::clamp(static_cast<int>(plan.gpu_pool_worker_cpus.size()), 0, 6);
}

} // namespace

int Thread::AdaptiveGpuBudgetController::Update(double gpu_primary_util,
                                                double gpu_worker_util_cores, double guest_util,
                                                int    gpu_worker_capacity_cores,
                                                bool sharing_primary_smt, int current_budget,
                                                int min_budget, int max_budget) {
	const bool guest_has_headroom = guest_util < 0.65;
	const bool smt_pressure =
	    sharing_primary_smt &&
	    ((guest_has_headroom && gpu_primary_util > 0.65 && gpu_worker_util_cores > 0.10) ||
	     (gpu_primary_util > 0.75 && gpu_worker_util_cores > 0.25));
	const bool worker_pressure =
	    gpu_worker_capacity_cores > 0 &&
	    gpu_worker_util_cores > 0.70 * static_cast<double>(gpu_worker_capacity_cores);
	const bool scale_up_cond = current_budget < max_budget && (smt_pressure || worker_pressure);

	const int  reduced_cap = std::max(1, gpu_worker_capacity_cores - 1);
	const bool gpu_light   = gpu_primary_util < 0.60 &&
	                       gpu_worker_util_cores < 0.30 * static_cast<double>(reduced_cap);
	const bool guest_pressured_smt_relief =
	    current_budget == min_budget + 1 && guest_util > 0.85 && gpu_worker_util_cores < 0.20;
	const bool scale_down_cond =
	    current_budget > min_budget && (gpu_light || guest_pressured_smt_relief);

	if (scale_up_cond) {
		++m_up_streak;
		m_down_streak = 0;
		if (m_up_streak >= 3) {
			m_up_streak = 0;
			return current_budget + 1;
		}
	} else if (scale_down_cond) {
		++m_down_streak;
		m_up_streak = 0;
		if (m_down_streak >= 6) {
			m_down_streak = 0;
			return current_budget - 1;
		}
	} else {
		m_up_streak   = 0;
		m_down_streak = 0;
	}
	return current_budget;
}

uint64_t Thread::DominantGuestThreadController::Update(uint64_t top1_tid, double top1_util,
                                                       double top2_util, double isolated_util,
                                                       double other_guest_util_cores,
                                                       bool   can_isolate,
                                                       int    remaining_pool_logical_cpus) {
	if (!can_isolate) {
		Reset();
		return 0;
	}

	const bool pool_saturated =
	    remaining_pool_logical_cpus > 0 &&
	    other_guest_util_cores >= 0.58 * static_cast<double>(remaining_pool_logical_cpus);
	const bool pool_overloaded =
	    remaining_pool_logical_cpus > 0 &&
	    other_guest_util_cores >= 0.68 * static_cast<double>(remaining_pool_logical_cpus);

	const bool top1_dominant = !pool_saturated && top1_tid != 0 && top1_util >= 0.80 &&
	                           other_guest_util_cores >= 0.50 && (top1_util - top2_util) >= 0.15;

	if (top1_dominant && top1_tid != m_isolated_tid) {
		if (top1_tid == m_candidate_tid) {
			++m_promote_streak;
		} else {
			m_candidate_tid  = top1_tid;
			m_promote_streak = 1;
		}
		if (m_promote_streak >= 2) {
			m_isolated_tid   = top1_tid;
			m_candidate_tid  = 0;
			m_promote_streak = 0;
			m_release_streak = 0;
			return m_isolated_tid;
		}
	} else {
		m_candidate_tid  = 0;
		m_promote_streak = 0;
	}

	if (m_isolated_tid != 0) {
		if (pool_overloaded) {
			Reset();
			return 0;
		}
		const bool uniform_parallel = top2_util >= 0.78 && (top1_util - top2_util) < 0.10;
		const bool release_cond = isolated_util < 0.65 || other_guest_util_cores < 0.25 ||
		                          uniform_parallel || pool_saturated;
		if (release_cond) {
			++m_release_streak;
			const int release_threshold = pool_saturated ? 2 : 4;
			if (m_release_streak >= release_threshold) {
				Reset();
			}
		} else {
			m_release_streak = 0;
		}
	}

	return m_isolated_tid;
}

#ifdef __linux__

namespace {

cpu_set_t BuildCpuSetFromList(const std::vector<int>& cpus) {
	cpu_set_t set {};
	for (const int cpu: cpus) {
		if (cpu >= 0 && cpu < CPU_SETSIZE) {
			CPU_SET(cpu, &set);
		}
	}
	return set;
}

int LowestCpuInList(const std::vector<int>& cpus) {
	if (cpus.empty()) {
		return -1;
	}
	return *std::ranges::min_element(cpus);
}

bool SoftGpuAffinityEnabled() noexcept {
	static const bool enabled = [] {
		const char* env = std::getenv("KYTY_SOFT_GPU_AFFINITY");
		return env != nullptr && env[0] != '\0' && env[0] != '0';
	}();
	return enabled;
}

void ApplyLowPriorityNice(uint64_t host_tid, Thread::GuestThreadTier tier, int guest_priority) {
	if (tier != Thread::GuestThreadTier::Low || host_tid == 0) {
		return;
	}
	const int clamped  = std::clamp(guest_priority, 701, 767);
	const int nice_val = 5 + ((clamped - 701) * 5) / 66;
	(void)setpriority(PRIO_PROCESS, static_cast<id_t>(host_tid), nice_val);
}

uint64_t ReadThreadCpuNs(pthread_t pt) {
	clockid_t cid {};
	if (pthread_getcpuclockid(pt, &cid) != 0) {
		return 0;
	}
	timespec ts {};
	if (clock_gettime(cid, &ts) != 0) {
		return 0;
	}
	return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

uint64_t ReadProcessCpuNs() {
	timespec ts {};
	if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) {
		return 0;
	}
	return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

class CoreScheduler {
public:
	static CoreScheduler& Instance() {
		static CoreScheduler instance;
		return instance;
	}

	~CoreScheduler() {
		{
			std::lock_guard lock(m_mutex);
			m_stop_monitor = true;
		}
		m_cv.notify_all();
		if (m_monitor_thread.joinable()) {
			m_monitor_thread.join();
		}
	}

	void Initialize() {
		std::lock_guard lock(m_mutex);
		(void)m_cores.size();
	}

	int RecommendedGpuWorkerCount() const {
		std::lock_guard lock(m_mutex);
		return RecommendedGpuWorkerCountForTopology(m_cores);
	}

	bool ShouldGpuPoolSpin() const noexcept {
		return m_gpu_pool_isolated.load(std::memory_order_acquire);
	}

	bool HasTopology() const {
		std::lock_guard lock(m_mutex);
		return !m_cores.empty();
	}

	void RestoreProcessAffinity() const {
		std::lock_guard lock(m_mutex);
		if (m_plan.active_gpu_budget > 0) {
			sched_setaffinity(0, sizeof(m_allowed), &m_allowed);
		}
	}

	int RegisterHostThread(uint64_t tid, pthread_t pt, Thread::HostThreadRole role) {
		std::lock_guard lock(m_mutex);
		if (m_cores.empty()) {
			if (role == Thread::HostThreadRole::HostBackground && tid != 0) {
				(void)setpriority(PRIO_PROCESS, static_cast<id_t>(tid), 10);
			}
			return -1;
		}
		const bool inserted =
		    m_host_threads
		        .insert_or_assign(tid,
		                          HostEntry {pt, role, ReadThreadCpuNs(pt)})
		        .second;
		if (IsGpuWorkerRole(role) && inserted) {
			++m_active_gpu_workers;
			if (role == Thread::HostThreadRole::GpuPoolWorker) {
				++m_active_gpu_pool_workers;
			}
			RecomputePlanAndReapplyGpuUnlocked();
		}
		if (role == Thread::HostThreadRole::HostBackground && tid != 0) {
			(void)setpriority(PRIO_PROCESS, static_cast<id_t>(tid), 10);
		} else if (SoftGpuAffinityEnabled() && tid != 0 &&
		           (role == Thread::HostThreadRole::GpuPrimary || IsGpuWorkerRole(role))) {
			if (setpriority(PRIO_PROCESS, static_cast<id_t>(tid), -5) == 0) {
				m_can_boost_gpu_nice = true;
			}
		}
		ApplyHostAffinityUnlocked(pt, role);
		if ((role == Thread::HostThreadRole::GpuPrimary || IsGpuWorkerRole(role)) &&
		    !m_monitor_started) {
			const auto [min_b, max_b] =
			    Thread::ComputeGpuBudgetBounds(m_cores, std::max(1, m_active_gpu_workers));
			if (max_b > min_b) {
				m_monitor_started = true;
				m_monitor_thread  = std::thread([this] { MonitorLoop(); });
			}
		}
		return AssignedCpuForRoleUnlocked(role);
	}

	void UnregisterHostThread(uint64_t tid, Thread::HostThreadRole role) {
		std::lock_guard lock(m_mutex);
		const auto      erased = m_host_threads.erase(tid);
		if (IsGpuWorkerRole(role) && erased > 0) {
			if (m_active_gpu_workers > 0) {
				--m_active_gpu_workers;
			}
			if (role == Thread::HostThreadRole::GpuPoolWorker && m_active_gpu_pool_workers > 0) {
				--m_active_gpu_pool_workers;
			}
			RecomputePlanAndReapplyGpuUnlocked();
		}
	}

	int ApplyHostThreadOneShot(Thread::HostThreadRole role) {
		std::lock_guard lock(m_mutex);
		if (role == Thread::HostThreadRole::HostBackground) {
			(void)setpriority(PRIO_PROCESS, static_cast<id_t>(::syscall(SYS_gettid)), 10);
		}
		if (m_cores.empty()) {
			return -1;
		}
		ApplyHostAffinityUnlocked(pthread_self(), role);
		return AssignedCpuForRoleUnlocked(role);
	}

	void ApplyGuestThread(pthread_t pt, uint64_t host_tid, Thread::GuestThreadTier tier,
	                      uint64_t guest_mask, int guest_priority, bool register_thread) {
		std::lock_guard lock(m_mutex);
		if (register_thread && host_tid != 0) {
			auto it = m_guest_threads.find(host_tid);
			if (it != m_guest_threads.end()) {
				it->second.pt             = pt;
				it->second.tier           = tier;
				it->second.guest_mask     = guest_mask;
				it->second.guest_priority = guest_priority;
			} else {
				m_guest_threads.emplace(
				    host_tid, GuestEntry {pt, tier, guest_mask, guest_priority, ReadThreadCpuNs(pt)});
			}
		}
		cpu_set_t cpuset {};
		if (BuildGuestCpuSetUnlocked(host_tid, tier, guest_mask, &cpuset)) {
			pthread_setaffinity_np(pt, sizeof(cpuset), &cpuset);
		}
		if (tier == Thread::GuestThreadTier::Low) {
			ApplyLowPriorityNice(host_tid, tier, guest_priority);
		} else if (SoftGpuAffinityEnabled() && !m_can_boost_gpu_nice && host_tid != 0) {
			(void)setpriority(PRIO_PROCESS, static_cast<id_t>(host_tid), 4);
		}
	}

	void UnregisterGuest(uint64_t host_tid) {
		if (host_tid == 0) {
			return;
		}
		std::lock_guard lock(m_mutex);
		m_guest_threads.erase(host_tid);
		if (host_tid == m_isolated_guest_tid) {
			m_isolated_guest_tid = 0;
			m_dominant_controller.Reset();
			ReapplyAllUnlocked();
		}
	}

	Thread::CoreSchedulerStats GetStats() const {
		std::lock_guard            lock(m_mutex);
		Thread::CoreSchedulerStats s;
		s.physical_cores         = static_cast<int>(m_cores.size());
		s.logical_cores          = CountLogicalCpus(m_cores);
		s.gpu_budget             = m_plan.active_gpu_budget;
		s.gpu_budget_min         = m_plan.gpu_budget_min;
		s.gpu_budget_max         = m_plan.gpu_budget_max;
		s.gpu_primary_logical    = static_cast<int>(m_plan.gpu_primary_cpus.size());
		s.gpu_worker_logical     = static_cast<int>(m_plan.gpu_worker_cpus.size());
		s.guest_logical          = static_cast<int>(m_plan.guest_all_cpus.size());
		s.active_gpu_workers     = m_active_gpu_workers;
		s.gpu_shares_primary_smt = m_plan.gpu_shares_primary_smt;
		s.gpu_primary_util       = m_last_primary_util;
		s.gpu_worker_util_cores  = m_last_worker_util_cores;
		return s;
	}

	Thread::ThreadDomain ClassifyThread(uint64_t os_tid) const {
		std::lock_guard lock(m_mutex);
		if (const auto it = m_host_threads.find(os_tid); it != m_host_threads.end()) {
			switch (it->second.role) {
				case Thread::HostThreadRole::GpuPrimary: return Thread::ThreadDomain::GpuPrimary;
				case Thread::HostThreadRole::GpuWorker:
				case Thread::HostThreadRole::GpuPoolWorker: return Thread::ThreadDomain::GpuWorker;
				case Thread::HostThreadRole::HostBackground:
					return Thread::ThreadDomain::Background;
			}
		}
		if (m_guest_threads.contains(os_tid)) {
			return Thread::ThreadDomain::Guest;
		}
		return Thread::ThreadDomain::Other;
	}

private:
	struct HostEntry {
		pthread_t              pt {};
		Thread::HostThreadRole role {};
		uint64_t               last_cpu_ns = 0;
	};

	struct GuestEntry {
		pthread_t               pt {};
		Thread::GuestThreadTier tier {};
		uint64_t                guest_mask     = 0;
		int                     guest_priority = 700;
		uint64_t                last_cpu_ns    = 0;
	};

	CoreScheduler() {
		const char* no_reserve = std::getenv("KYTY_NO_RESERVE_GPU_CORE");
		if (no_reserve != nullptr && std::strcmp(no_reserve, "1") == 0) {
			return;
		}
		if (sched_getaffinity(0, sizeof(m_allowed), &m_allowed) != 0) {
			return;
		}
		std::map<int, Thread::PhysicalCoreInfo> by_first;
		for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
			if (!CPU_ISSET(cpu, &m_allowed)) {
				continue;
			}
			const auto path  = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
			int        first = 0;
			if (!(std::ifstream(path + "topology/thread_siblings_list") >> first)) {
				return;
			}
			auto& core = by_first[first];
			core.siblings.push_back(cpu);
			core.lowest_cpu =
			    core.siblings.size() == 1 ? cpu : std::min(core.lowest_cpu, cpu);
			std::ifstream(path + "acpi_cppc/highest_perf") >> core.performance;
			std::ifstream(path + "cpufreq/cpuinfo_max_freq") >> core.frequency;
			int llc = -1;
			if (!(std::ifstream(path + "cache/index3/id") >> llc)) {
				if (!(std::ifstream(path + "topology/physical_package_id") >> llc)) {
					llc = 0;
				}
			}
			core.llc_id = llc;
		}
		m_cores.reserve(by_first.size());
		unsigned max_perf = 0;
		unsigned max_freq = 0;
		size_t   max_sibs = 0;
		for (auto& [first, core]: by_first) {
			(void)first;
			std::ranges::sort(core.siblings);
			max_perf = std::max(max_perf, core.performance);
			max_freq = std::max(max_freq, core.frequency);
			max_sibs = std::max(max_sibs, core.siblings.size());
			m_cores.push_back(std::move(core));
		}
		std::ranges::sort(m_cores, {}, &Thread::PhysicalCoreInfo::lowest_cpu);
		for (auto& core: m_cores) {
			if ((max_perf > 0 && core.performance > 0 && core.performance < max_perf) ||
			    (max_sibs >= 2 && core.siblings.size() == 1 && max_freq > 0 &&
			     core.frequency < max_freq)) {
				core.is_efficiency_core = true;
			}
		}

		const auto [min_b, max_b] = Thread::ComputeGpuBudgetBounds(m_cores, 0);
		(void)max_b;
		m_current_budget = min_b;
		m_plan           = Thread::ComputeCoreAllocationPlan(m_cores, m_current_budget, 0);
		UpdateMasksFromPlanUnlocked();

		if (m_plan.active_gpu_budget > 0) {
			if (sched_setaffinity(0, sizeof(m_guest_all_mask), &m_guest_all_mask) != 0) {
				m_cores.clear();
				m_plan           = {};
				m_current_budget = 0;
			}
		}
	}

	void UpdateMasksFromPlanUnlocked() {
		m_gpu_primary_mask = BuildCpuSetFromList(m_plan.gpu_primary_cpus);
		if (m_plan.gpu_pool_isolated && m_active_gpu_pool_workers > 0) {
			m_gpu_worker_mask      = BuildCpuSetFromList({m_plan.gpu_worker_cpus[0]});
			m_gpu_pool_worker_mask = BuildCpuSetFromList(m_plan.gpu_pool_worker_cpus);
			m_gpu_pool_isolated.store(true, std::memory_order_release);
		} else {
			m_gpu_worker_mask      = BuildCpuSetFromList(m_plan.gpu_worker_cpus);
			m_gpu_pool_worker_mask = BuildCpuSetFromList(m_plan.gpu_pool_worker_cpus);
			m_gpu_pool_isolated.store(false, std::memory_order_release);
		}
		if (SoftGpuAffinityEnabled()) {
			// Keep Thread_Gpu's primary physical core 100% exclusive while letting guest threads
			// spill onto idle GpuWorker/GpuPoolWorker cores at lower nice priority.
			cpu_set_t soft_guest = m_allowed;
			for (const int cpu: m_plan.gpu_primary_cpus) {
				if (cpu >= 0 && cpu < CPU_SETSIZE) {
					CPU_CLR(cpu, &soft_guest);
				}
			}
			if (CPU_COUNT(&soft_guest) == 0) {
				soft_guest = m_allowed;
			}
			m_guest_all_mask   = soft_guest;
			m_guest_pool_mask  = soft_guest;
			m_guest_core6_mask = soft_guest;
		} else {
			m_guest_all_mask   = BuildCpuSetFromList(m_plan.guest_all_cpus);
			m_guest_pool_mask  = BuildCpuSetFromList(m_plan.guest_pool_cpus);
			m_guest_core6_mask = BuildCpuSetFromList(m_plan.guest_core6_cpus);
		}
		m_host_background_mask = BuildCpuSetFromList(m_plan.host_background_cpus);
	}

	int AssignedCpuForRoleUnlocked(Thread::HostThreadRole role) const {
		switch (role) {
			case Thread::HostThreadRole::GpuPrimary:
				return LowestCpuInList(m_plan.gpu_primary_cpus);
			case Thread::HostThreadRole::GpuWorker:
				return LowestCpuInList(m_plan.gpu_worker_cpus);
			case Thread::HostThreadRole::GpuPoolWorker:
				return LowestCpuInList(m_plan.gpu_pool_worker_cpus);
			case Thread::HostThreadRole::HostBackground: return -1;
		}
		return -1;
	}

	void ApplyHostAffinityUnlocked(pthread_t pt, Thread::HostThreadRole role) const {
		switch (role) {
			case Thread::HostThreadRole::GpuPrimary:
				if (CPU_COUNT(&m_gpu_primary_mask) > 0) {
					pthread_setaffinity_np(pt, sizeof(m_gpu_primary_mask), &m_gpu_primary_mask);
				}
				break;
			case Thread::HostThreadRole::GpuWorker:
				if (CPU_COUNT(&m_gpu_worker_mask) > 0) {
					pthread_setaffinity_np(pt, sizeof(m_gpu_worker_mask), &m_gpu_worker_mask);
				}
				break;
			case Thread::HostThreadRole::GpuPoolWorker:
				if (CPU_COUNT(&m_gpu_pool_worker_mask) > 0) {
					pthread_setaffinity_np(pt, sizeof(m_gpu_pool_worker_mask),
					                       &m_gpu_pool_worker_mask);
				}
				break;
			case Thread::HostThreadRole::HostBackground:
				if (CPU_COUNT(&m_host_background_mask) > 0) {
					pthread_setaffinity_np(pt, sizeof(m_host_background_mask),
					                       &m_host_background_mask);
				}
				break;
		}
	}

	bool CanIsolateDominantGuestUnlocked() const noexcept {
		static const bool disabled = [] {
			const char* env = std::getenv("KYTY_NO_ISOLATE_MAIN_GUEST");
			return env != nullptr && env[0] != '\0' && env[0] != '0';
		}();
		if (disabled || m_plan.guest_core_indices.size() < 3) {
			return false;
		}
		const auto& iso_core = m_cores[m_plan.guest_core_indices[0]];
		return iso_core.siblings.size() >= 2;
	}

	bool BuildGuestCpuSetUnlocked(uint64_t host_tid, Thread::GuestThreadTier tier,
	                              uint64_t guest_mask, cpu_set_t* out) const {
		CPU_ZERO(out);
		if (m_cores.empty()) {
			return false;
		}
		bool ok = false;
		if (m_plan.guest_core_indices.size() >= 7) {
			const uint64_t effective = guest_mask & GUEST_CPU_MASK;
			if (effective == 0 || effective == GUEST_CPU_MASK) {
				*out = m_guest_all_mask;
				ok   = true;
			} else {
				for (int g = 0; g < GUEST_CPU_COUNT; ++g) {
					if ((effective & (1ull << g)) == 0) {
						continue;
					}
					const size_t ps5_core = static_cast<size_t>(g / 2);
					const size_t ps5_sib  = static_cast<size_t>(g % 2);
					const auto&  host_core = m_cores[m_plan.guest_core_indices[ps5_core]];
					CPU_SET(host_core.siblings[ps5_sib % host_core.siblings.size()], out);
				}
				ok = CPU_COUNT(out) > 0;
			}
		} else if (tier == Thread::GuestThreadTier::High) {
			*out = m_guest_all_mask;
			ok   = true;
		} else {
			const uint64_t effective = guest_mask & GUEST_CPU_MASK;
			if (effective == GUEST_CORE6_MASK) {
				*out = m_guest_core6_mask;
			} else if (effective != 0 && (effective & GUEST_CORE6_MASK) == 0) {
				*out = m_guest_pool_mask;
			} else {
				*out = m_guest_all_mask;
			}
			ok = true;
		}
		if (!ok) {
			return false;
		}

		// When a single guest thread is saturated and clearly dominates the guest domain, isolate
		// it on sibling 0 of the top guest P-core and keep all other guest threads off that core's
		// SMT siblings so its single-thread IPC is not throttled by worker threads.
		if (m_isolated_guest_tid != 0 && CanIsolateDominantGuestUnlocked()) {
			const auto& iso_core = m_cores[m_plan.guest_core_indices[0]];
			if (host_tid != 0 && host_tid == m_isolated_guest_tid) {
				CPU_ZERO(out);
				CPU_SET(iso_core.siblings[0], out);
				return true;
			}
			cpu_set_t filtered = *out;
			for (const int sib: iso_core.siblings) {
				if (sib >= 0 && sib < CPU_SETSIZE) {
					CPU_CLR(sib, &filtered);
				}
			}
			if (CPU_COUNT(&filtered) > 0) {
				*out = filtered;
			}
		}
		return true;
	}

	void RecomputePlanAndReapplyGpuUnlocked() {
		const auto new_plan =
		    Thread::ComputeCoreAllocationPlan(m_cores, m_current_budget, m_active_gpu_workers);
		m_current_budget = new_plan.active_gpu_budget;
		m_plan           = new_plan;
		UpdateMasksFromPlanUnlocked();
		for (const auto& [tid, entry]: m_host_threads) {
			(void)tid;
			if (entry.role == Thread::HostThreadRole::GpuPrimary || IsGpuWorkerRole(entry.role)) {
				ApplyHostAffinityUnlocked(entry.pt, entry.role);
			}
		}
	}

	void ReapplyAllUnlocked() {
		UpdateMasksFromPlanUnlocked();
		for (const auto& [tid, entry]: m_host_threads) {
			(void)tid;
			ApplyHostAffinityUnlocked(entry.pt, entry.role);
		}
		for (const auto& [tid, entry]: m_guest_threads) {
			cpu_set_t cpuset {};
			if (BuildGuestCpuSetUnlocked(tid, entry.tier, entry.guest_mask, &cpuset)) {
				pthread_setaffinity_np(entry.pt, sizeof(cpuset), &cpuset);
			}
		}
	}

	void MonitorLoop() {
		(void)setpriority(PRIO_PROCESS, static_cast<id_t>(::syscall(SYS_gettid)), 10);
		{
			std::lock_guard lock(m_mutex);
			if (CPU_COUNT(&m_host_background_mask) > 0) {
				sched_setaffinity(0, sizeof(m_host_background_mask), &m_host_background_mask);
			}
		}

		auto     prev_wall    = std::chrono::steady_clock::now();
		auto     prev_proc_ns = ReadProcessCpuNs();
		uint64_t prev_spin_ns = g_gpu_pool_spin_ns.load(std::memory_order_relaxed);
		while (true) {
			std::unique_lock lock(m_mutex);
			if (m_cv.wait_for(lock, std::chrono::milliseconds(250),
			                  [this] { return m_stop_monitor; })) {
				break;
			}
			const auto     now = std::chrono::steady_clock::now();
			const uint64_t dt_ns =
			    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			                              now - prev_wall)
			                              .count());
			prev_wall                  = now;
			const uint64_t cur_proc_ns = ReadProcessCpuNs();
			const uint64_t proc_delta  = cur_proc_ns > prev_proc_ns ? cur_proc_ns - prev_proc_ns : 0;
			prev_proc_ns               = cur_proc_ns;
			const uint64_t cur_spin_ns = g_gpu_pool_spin_ns.load(std::memory_order_relaxed);
			const uint64_t spin_delta  = cur_spin_ns > prev_spin_ns ? cur_spin_ns - prev_spin_ns : 0;
			prev_spin_ns               = cur_spin_ns;
			if (dt_ns == 0 || m_cores.empty()) {
				continue;
			}

			uint64_t primary_delta = 0;
			uint64_t worker_delta  = 0;
			for (auto& [tid, entry]: m_host_threads) {
				(void)tid;
				if (entry.role != Thread::HostThreadRole::GpuPrimary &&
				    !IsGpuWorkerRole(entry.role)) {
					continue;
				}
				const uint64_t cur_ns = ReadThreadCpuNs(entry.pt);
				if (cur_ns > entry.last_cpu_ns) {
					const uint64_t d = cur_ns - entry.last_cpu_ns;
					if (entry.role == Thread::HostThreadRole::GpuPrimary) {
						primary_delta += d;
					} else {
						worker_delta += d;
					}
				}
				entry.last_cpu_ns = cur_ns;
			}

			const uint64_t gpu_delta = primary_delta + worker_delta;
			const uint64_t guest_delta =
			    proc_delta > gpu_delta ? proc_delta - gpu_delta : 0;
			const uint64_t effective_worker_delta =
			    worker_delta > spin_delta ? worker_delta - spin_delta : 0;
			const int guest_logical =
			    std::max(1, static_cast<int>(m_plan.guest_all_cpus.size()));
			const double guest_util = std::clamp(
			    static_cast<double>(guest_delta) /
			        (static_cast<double>(dt_ns) * static_cast<double>(guest_logical)),
			    0.0, 1.0);

			const double primary_util = std::clamp(
			    static_cast<double>(primary_delta) / static_cast<double>(dt_ns), 0.0, 1.0);
			const double worker_util_cores =
			    static_cast<double>(effective_worker_delta) / static_cast<double>(dt_ns);
			m_last_primary_util      = primary_util;
			m_last_worker_util_cores = worker_util_cores;
			const int worker_cap =
			    m_plan.gpu_shares_primary_smt ? 1 : std::max(0, m_current_budget - 1);

			const int next_budget = m_controller.Update(
			    primary_util, worker_util_cores, guest_util, worker_cap,
			    m_plan.gpu_shares_primary_smt, m_current_budget, m_plan.gpu_budget_min,
			    m_plan.gpu_budget_max);
			bool need_reapply = false;
			if (next_budget != m_current_budget) {
				m_current_budget = next_budget;
				m_plan = Thread::ComputeCoreAllocationPlan(m_cores, m_current_budget,
				                                           m_active_gpu_workers);
				need_reapply = true;
			}

			// Measure per-guest-thread utilization to universally detect any single-thread
			// bottleneck (main thread, render thread, etc.) and isolate it on an exclusive P-core.
			uint64_t top1_tid                = 0;
			double   top1_util               = 0.0;
			double   top2_util               = 0.0;
			double   isolated_util           = 0.0;
			double   total_guest_thread_util = 0.0;
			for (auto& [tid, entry]: m_guest_threads) {
				const uint64_t cur_ns = ReadThreadCpuNs(entry.pt);
				const uint64_t d      = cur_ns > entry.last_cpu_ns ? cur_ns - entry.last_cpu_ns : 0;
				entry.last_cpu_ns     = cur_ns;
				const double util =
				    std::clamp(static_cast<double>(d) / static_cast<double>(dt_ns), 0.0, 1.0);
				total_guest_thread_util += util;
				if (tid == m_isolated_guest_tid) {
					isolated_util = util;
				}
				const uint64_t effective = entry.guest_mask & GUEST_CPU_MASK;
				const bool     eligible =
				    entry.tier != Thread::GuestThreadTier::Low && effective != GUEST_CORE6_MASK;
				if (!eligible) {
					continue;
				}
				if (util > top1_util) {
					top2_util = top1_util;
					top1_util = util;
					top1_tid  = tid;
				} else if (util > top2_util) {
					top2_util = util;
				}
			}
			const double other_guest_util = std::max(0.0, total_guest_thread_util - top1_util);
			const bool   can_isolate      = CanIsolateDominantGuestUnlocked();
			int          remaining_pool_logical = 0;
			if (can_isolate) {
				const int iso_sibs =
				    static_cast<int>(m_cores[m_plan.guest_core_indices[0]].siblings.size());
				remaining_pool_logical =
				    std::max(0, static_cast<int>(m_plan.guest_pool_cpus.size()) - iso_sibs);
			}
			const uint64_t next_isolated = m_dominant_controller.Update(
			    top1_tid, top1_util, top2_util, isolated_util, other_guest_util, can_isolate,
			    remaining_pool_logical);
			if (next_isolated != m_isolated_guest_tid) {
				m_isolated_guest_tid = next_isolated;
				need_reapply         = true;
			}

			if (need_reapply) {
				ReapplyAllUnlocked();
			}
		}
	}

	mutable std::mutex                      m_mutex;
	std::condition_variable                 m_cv;
	std::thread                             m_monitor_thread;
	bool                                    m_monitor_started        = false;
	bool                                    m_stop_monitor           = false;
	bool                                    m_can_boost_gpu_nice     = false;
	int                                     m_active_gpu_workers      = 0;
	int                                     m_active_gpu_pool_workers = 0;
	int                                     m_current_budget          = 0;
	double                                  m_last_primary_util       = 0.0;
	double                                  m_last_worker_util_cores  = 0.0;
	std::atomic<bool>                       m_gpu_pool_isolated {false};
	cpu_set_t                               m_allowed {};
	cpu_set_t                               m_gpu_primary_mask {};
	cpu_set_t                               m_gpu_worker_mask {};
	cpu_set_t                               m_gpu_pool_worker_mask {};
	cpu_set_t                               m_guest_all_mask {};
	cpu_set_t                               m_guest_pool_mask {};
	cpu_set_t                               m_guest_core6_mask {};
	cpu_set_t                               m_host_background_mask {};
	std::vector<Thread::PhysicalCoreInfo>   m_cores;
	Thread::CoreAllocationPlan              m_plan;
	Thread::AdaptiveGpuBudgetController     m_controller;
	Thread::DominantGuestThreadController   m_dominant_controller;
	uint64_t                                m_isolated_guest_tid = 0;
	std::unordered_map<uint64_t, HostEntry> m_host_threads;
	std::unordered_map<uint64_t, GuestEntry> m_guest_threads;
};

} // namespace

#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

constexpr DWORD KYTY_CS_SPIN_COUNT = 4000;

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

// High-resolution waitable timers need Windows 10 1803, the floor MapViewOfFile3 already sets.
static void SleepHighResolution100ns(uint64_t units_100ns) {
	if (units_100ns == 0) {
		return;
	}
	// Closed when the thread exits.
	thread_local const std::unique_ptr<void, decltype(&CloseHandle)> timer {
	    CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
		                       TIMER_ALL_ACCESS),
	    &CloseHandle};
	LARGE_INTEGER due_time {};
	due_time.QuadPart = -static_cast<LONGLONG>(units_100ns);
	if (SetWaitableTimerEx(timer.get(), &due_time, 0, nullptr, nullptr, nullptr, 0) != 0) {
		WaitForSingleObject(timer.get(), INFINITE);
	}
}

// IWYU pragma: no_include <minwindef.h>
// IWYU pragma: no_include <synchapi.h>
// IWYU pragma: no_include <minwinbase.h>
// IWYU pragma: no_include <errhandlingapi.h>
// IWYU pragma: no_include <winerror.h>

static CRITICAL_SECTION* ToCs(unsigned char* storage) {
	return reinterpret_cast<CRITICAL_SECTION*>(storage);
}

static CONDITION_VARIABLE* ToCv(void** storage) {
	return reinterpret_cast<CONDITION_VARIABLE*>(storage);
}

namespace {

uint64_t FileTimeToNs(const FILETIME& ft) {
	ULARGE_INTEGER u {};
	u.LowPart  = ft.dwLowDateTime;
	u.HighPart = ft.dwHighDateTime;
	return u.QuadPart * 100ull;
}

uint64_t ReadProcessCpuNsWin() {
	FILETIME create {}, exit {}, kernel {}, user {};
	if (GetProcessTimes(GetCurrentProcess(), &create, &exit, &kernel, &user) == 0) {
		return 0;
	}
	return FileTimeToNs(kernel) + FileTimeToNs(user);
}

uint64_t ReadThreadCpuNsWin(HANDLE thread_handle) {
	FILETIME create {}, exit {}, kernel {}, user {};
	if (thread_handle == nullptr ||
	    GetThreadTimes(thread_handle, &create, &exit, &kernel, &user) == 0) {
		return 0;
	}
	return FileTimeToNs(kernel) + FileTimeToNs(user);
}

int ApplyWindowsCpuSetsToThread(HANDLE thread_handle, const std::vector<int>& set_ids,
                                const std::unordered_map<int, int>& to_logical) {
	if (thread_handle == nullptr || set_ids.empty()) {
		return -1;
	}
	std::vector<ULONG> ids;
	ids.reserve(set_ids.size());
	int first = -1;
	for (const int id: set_ids) {
		ids.push_back(static_cast<ULONG>(id));
		if (const auto it = to_logical.find(id); it != to_logical.end()) {
			first = first < 0 ? it->second : std::min(first, it->second);
		}
	}
	if (SetThreadSelectedCpuSets(thread_handle, ids.data(), static_cast<ULONG>(ids.size())) == 0) {
		return -1;
	}
	return first;
}

class WindowsCoreScheduler {
public:
	static WindowsCoreScheduler& Instance() {
		static WindowsCoreScheduler instance;
		return instance;
	}

	~WindowsCoreScheduler() {
		{
			std::lock_guard lock(m_mutex);
			m_stop_monitor = true;
		}
		m_cv.notify_all();
		if (m_monitor_thread.joinable()) {
			m_monitor_thread.join();
		}
		std::lock_guard lock(m_mutex);
		for (auto& [tid, entry]: m_host_threads) {
			(void)tid;
			if (entry.handle != nullptr) {
				CloseHandle(entry.handle);
			}
		}
		m_host_threads.clear();
	}

	int RecommendedGpuWorkerCount() const {
		std::lock_guard lock(m_mutex);
		return RecommendedGpuWorkerCountForTopology(m_cores);
	}

	bool ShouldGpuPoolSpin() const noexcept {
		return m_gpu_pool_isolated.load(std::memory_order_acquire);
	}

	Thread::CoreSchedulerStats GetStats() const {
		std::lock_guard            lock(m_mutex);
		Thread::CoreSchedulerStats s;
		s.physical_cores         = static_cast<int>(m_cores.size());
		s.logical_cores          = CountLogicalCpus(m_cores);
		s.gpu_budget             = m_plan.active_gpu_budget;
		s.gpu_budget_min         = m_plan.gpu_budget_min;
		s.gpu_budget_max         = m_plan.gpu_budget_max;
		s.gpu_primary_logical    = static_cast<int>(m_plan.gpu_primary_cpus.size());
		s.gpu_worker_logical     = static_cast<int>(m_plan.gpu_worker_cpus.size());
		s.guest_logical          = static_cast<int>(m_plan.guest_all_cpus.size());
		s.active_gpu_workers     = m_active_gpu_workers;
		s.gpu_shares_primary_smt = m_plan.gpu_shares_primary_smt;
		s.gpu_primary_util       = m_last_primary_util;
		s.gpu_worker_util_cores  = m_last_worker_util_cores;
		return s;
	}

	Thread::ThreadDomain ClassifyThread(uint64_t os_tid) const {
		std::lock_guard lock(m_mutex);
		if (const auto it = m_host_threads.find(os_tid); it != m_host_threads.end()) {
			switch (it->second.role) {
				case Thread::HostThreadRole::GpuPrimary: return Thread::ThreadDomain::GpuPrimary;
				case Thread::HostThreadRole::GpuWorker:
				case Thread::HostThreadRole::GpuPoolWorker: return Thread::ThreadDomain::GpuWorker;
				case Thread::HostThreadRole::HostBackground:
					return Thread::ThreadDomain::Background;
			}
		}
		return Thread::ThreadDomain::Other;
	}

	int RegisterHostThread(uint64_t tid, Thread::HostThreadRole role) {
		std::lock_guard lock(m_mutex);
		ApplyThreadPriorityWin(GetCurrentThread(), role);
		if (!m_valid) {
			return -1;
		}
		HANDLE dup = nullptr;
		if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &dup,
		                    THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION,
		                    FALSE, 0) == 0) {
			return ApplyHostAffinityUnlocked(GetCurrentThread(), role);
		}
		const auto it       = m_host_threads.find(tid);
		const bool inserted = it == m_host_threads.end();
		if (!inserted && it->second.handle != nullptr) {
			CloseHandle(it->second.handle);
		}
		m_host_threads.insert_or_assign(
		    tid, HostEntry {dup, role, ReadThreadCpuNsWin(dup)});
		if (IsGpuWorkerRole(role) && inserted) {
			++m_active_gpu_workers;
			if (role == Thread::HostThreadRole::GpuPoolWorker) {
				++m_active_gpu_pool_workers;
			}
			RecomputePlanAndReapplyUnlocked(false);
		}
		const int assigned = ApplyHostAffinityUnlocked(dup, role);
		if ((role == Thread::HostThreadRole::GpuPrimary || IsGpuWorkerRole(role)) &&
		    !m_monitor_started) {
			const auto [min_b, max_b] =
			    Thread::ComputeGpuBudgetBounds(m_cores, std::max(1, m_active_gpu_workers));
			if (max_b > min_b) {
				m_monitor_started = true;
				m_monitor_thread  = std::thread([this] { MonitorLoop(); });
			}
		}
		return assigned;
	}

	void UnregisterHostThread(uint64_t tid, Thread::HostThreadRole role) {
		std::lock_guard lock(m_mutex);
		const auto      it = m_host_threads.find(tid);
		if (it == m_host_threads.end()) {
			return;
		}
		if (it->second.handle != nullptr) {
			CloseHandle(it->second.handle);
		}
		m_host_threads.erase(it);
		if (IsGpuWorkerRole(role)) {
			if (m_active_gpu_workers > 0) {
				--m_active_gpu_workers;
			}
			if (role == Thread::HostThreadRole::GpuPoolWorker && m_active_gpu_pool_workers > 0) {
				--m_active_gpu_pool_workers;
			}
			RecomputePlanAndReapplyUnlocked(false);
		}
	}

	int ApplyHostThreadOneShot(Thread::HostThreadRole role) {
		std::lock_guard lock(m_mutex);
		ApplyThreadPriorityWin(GetCurrentThread(), role);
		if (!m_valid) {
			return -1;
		}
		return ApplyHostAffinityUnlocked(GetCurrentThread(), role);
	}

private:
	struct HostEntry {
		HANDLE                 handle = nullptr;
		Thread::HostThreadRole role {};
		uint64_t               last_cpu_ns = 0;
	};

	WindowsCoreScheduler() {
		const char* no_reserve = std::getenv("KYTY_NO_RESERVE_GPU_CORE");
		if (no_reserve != nullptr && std::strcmp(no_reserve, "1") == 0) {
			return;
		}
		DWORD_PTR      process_mask = 0;
		DWORD_PTR      system_mask  = 0;
		GROUP_AFFINITY thread_affinity {};
		ULONG          count = 0;
		if (GetActiveProcessorGroupCount() != 1 ||
		    GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) == 0 ||
		    GetThreadGroupAffinity(GetCurrentThread(), &thread_affinity) == 0 ||
		    process_mask != system_mask || thread_affinity.Mask != process_mask ||
		    GetProcessDefaultCpuSets(GetCurrentProcess(), nullptr, 0, &count) == 0 || count != 0 ||
		    GetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0, &count) == 0 || count != 0) {
			return;
		}
		ULONG size = 0;
		GetSystemCpuSetInformation(nullptr, 0, &size, GetCurrentProcess(), 0);
		std::vector<uint8_t> buffer(size);
		if (GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()),
		                               size, &size, GetCurrentProcess(), 0) == 0) {
			return;
		}
		std::map<BYTE, Thread::PhysicalCoreInfo> by_core;
		BYTE                                     max_eff = 0;
		for (ULONG offset = 0; offset < size;) {
			const auto& entry =
			    *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&buffer[offset]);
			offset += entry.Size;
			if (entry.Type != CpuSetInformation ||
			    (entry.CpuSet.Allocated != 0 && entry.CpuSet.AllocatedToTargetProcess == 0)) {
				continue;
			}
			auto& core = by_core[entry.CpuSet.CoreIndex];
			core.siblings.push_back(static_cast<int>(entry.CpuSet.Id));
			core.lowest_cpu = core.siblings.size() == 1
			                      ? static_cast<int>(entry.CpuSet.LogicalProcessorIndex)
			                      : std::min(core.lowest_cpu,
			                                 static_cast<int>(entry.CpuSet.LogicalProcessorIndex));
			core.performance = std::max<unsigned>(core.performance, entry.CpuSet.EfficiencyClass);
			core.frequency   = std::max<unsigned>(core.frequency, entry.CpuSet.SchedulingClass);
			core.llc_id      = static_cast<int>(entry.CpuSet.LastLevelCacheIndex);
			max_eff          = std::max(max_eff, entry.CpuSet.EfficiencyClass);
			m_set_id_to_logical[static_cast<int>(entry.CpuSet.Id)] =
			    static_cast<int>(entry.CpuSet.LogicalProcessorIndex);
		}
		for (auto& [cid, core]: by_core) {
			(void)cid;
			if (max_eff > 0 && core.performance < max_eff) {
				core.is_efficiency_core = true;
			}
			m_cores.push_back(std::move(core));
		}
		std::ranges::sort(m_cores, {}, &Thread::PhysicalCoreInfo::lowest_cpu);
		const auto [min_b, max_b] = Thread::ComputeGpuBudgetBounds(m_cores, 0);
		(void)max_b;
		m_current_budget = min_b;
		m_plan           = Thread::ComputeCoreAllocationPlan(m_cores, m_current_budget, 0);
		m_gpu_pool_isolated.store(false, std::memory_order_release);
		if (m_plan.active_gpu_budget > 0 && ApplyProcessDefaultGuestSetsUnlocked()) {
			m_valid = true;
		}
	}

	static void ApplyThreadPriorityWin(HANDLE thread_handle, Thread::HostThreadRole role) {
		switch (role) {
			case Thread::HostThreadRole::GpuPrimary:
				SetThreadPriority(thread_handle, THREAD_PRIORITY_ABOVE_NORMAL);
				break;
			case Thread::HostThreadRole::GpuWorker:
			case Thread::HostThreadRole::GpuPoolWorker: break;
			case Thread::HostThreadRole::HostBackground:
				SetThreadPriority(thread_handle, THREAD_PRIORITY_BELOW_NORMAL);
				break;
		}
	}

	bool ApplyProcessDefaultGuestSetsUnlocked() const {
		if (m_plan.guest_all_cpus.empty()) {
			return false;
		}
		std::vector<ULONG> guest_sets;
		guest_sets.reserve(m_plan.guest_all_cpus.size());
		for (const int id: m_plan.guest_all_cpus) {
			guest_sets.push_back(static_cast<ULONG>(id));
		}
		return SetProcessDefaultCpuSets(GetCurrentProcess(), guest_sets.data(),
		                                static_cast<ULONG>(guest_sets.size())) != 0;
	}

	int ApplyHostAffinityUnlocked(HANDLE thread_handle, Thread::HostThreadRole role) const {
		switch (role) {
			case Thread::HostThreadRole::GpuPrimary:
				return ApplyWindowsCpuSetsToThread(thread_handle, m_plan.gpu_primary_cpus,
				                                   m_set_id_to_logical);
			case Thread::HostThreadRole::GpuWorker:
				if (m_plan.gpu_pool_isolated && m_active_gpu_pool_workers > 0) {
					const std::vector<int> isolated {m_plan.gpu_worker_cpus[0]};
					return ApplyWindowsCpuSetsToThread(thread_handle, isolated,
					                                   m_set_id_to_logical);
				}
				return ApplyWindowsCpuSetsToThread(thread_handle, m_plan.gpu_worker_cpus,
				                                   m_set_id_to_logical);
			case Thread::HostThreadRole::GpuPoolWorker:
				return ApplyWindowsCpuSetsToThread(thread_handle, m_plan.gpu_pool_worker_cpus,
				                                   m_set_id_to_logical);
			case Thread::HostThreadRole::HostBackground:
				(void)ApplyWindowsCpuSetsToThread(thread_handle, m_plan.host_background_cpus,
				                                  m_set_id_to_logical);
				return -1;
		}
		return -1;
	}

	void RecomputePlanAndReapplyUnlocked(bool include_guest_process_default) {
		const auto new_plan =
		    Thread::ComputeCoreAllocationPlan(m_cores, m_current_budget, m_active_gpu_workers);
		m_current_budget = new_plan.active_gpu_budget;
		m_plan           = new_plan;
		m_gpu_pool_isolated.store(m_plan.gpu_pool_isolated && m_active_gpu_pool_workers > 0,
		                          std::memory_order_release);
		if (include_guest_process_default) {
			(void)ApplyProcessDefaultGuestSetsUnlocked();
		}
		for (const auto& [tid, entry]: m_host_threads) {
			(void)tid;
			if (entry.handle != nullptr) {
				(void)ApplyHostAffinityUnlocked(entry.handle, entry.role);
			}
		}
	}

	void MonitorLoop() {
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
		{
			std::lock_guard lock(m_mutex);
			if (m_valid) {
				(void)ApplyHostAffinityUnlocked(GetCurrentThread(),
				                                Thread::HostThreadRole::HostBackground);
			}
		}

		auto     prev_wall    = std::chrono::steady_clock::now();
		auto     prev_proc_ns = ReadProcessCpuNsWin();
		uint64_t prev_spin_ns = g_gpu_pool_spin_ns.load(std::memory_order_relaxed);
		while (true) {
			std::unique_lock lock(m_mutex);
			if (m_cv.wait_for(lock, std::chrono::milliseconds(250),
			                  [this] { return m_stop_monitor; })) {
				break;
			}
			const auto     now = std::chrono::steady_clock::now();
			const uint64_t dt_ns =
			    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			                              now - prev_wall)
			                              .count());
			prev_wall                  = now;
			const uint64_t cur_proc_ns = ReadProcessCpuNsWin();
			const uint64_t proc_delta  = cur_proc_ns > prev_proc_ns ? cur_proc_ns - prev_proc_ns : 0;
			prev_proc_ns               = cur_proc_ns;
			const uint64_t cur_spin_ns = g_gpu_pool_spin_ns.load(std::memory_order_relaxed);
			const uint64_t spin_delta  = cur_spin_ns > prev_spin_ns ? cur_spin_ns - prev_spin_ns : 0;
			prev_spin_ns               = cur_spin_ns;
			if (dt_ns == 0 || !m_valid) {
				continue;
			}

			uint64_t primary_delta = 0;
			uint64_t worker_delta  = 0;
			for (auto& [tid, entry]: m_host_threads) {
				(void)tid;
				if (entry.role != Thread::HostThreadRole::GpuPrimary &&
				    !IsGpuWorkerRole(entry.role)) {
					continue;
				}
				const uint64_t cur_ns = ReadThreadCpuNsWin(entry.handle);
				if (cur_ns > entry.last_cpu_ns) {
					const uint64_t d = cur_ns - entry.last_cpu_ns;
					if (entry.role == Thread::HostThreadRole::GpuPrimary) {
						primary_delta += d;
					} else {
						worker_delta += d;
					}
				}
				entry.last_cpu_ns = cur_ns;
			}

			const uint64_t gpu_delta = primary_delta + worker_delta;
			const uint64_t guest_delta =
			    proc_delta > gpu_delta ? proc_delta - gpu_delta : 0;
			const uint64_t effective_worker_delta =
			    worker_delta > spin_delta ? worker_delta - spin_delta : 0;
			const int guest_logical =
			    std::max(1, static_cast<int>(m_plan.guest_all_cpus.size()));
			const double guest_util = std::clamp(
			    static_cast<double>(guest_delta) /
			        (static_cast<double>(dt_ns) * static_cast<double>(guest_logical)),
			    0.0, 1.0);

			const double primary_util = std::clamp(
			    static_cast<double>(primary_delta) / static_cast<double>(dt_ns), 0.0, 1.0);
			const double worker_util_cores =
			    static_cast<double>(effective_worker_delta) / static_cast<double>(dt_ns);
			m_last_primary_util      = primary_util;
			m_last_worker_util_cores = worker_util_cores;
			const int worker_cap =
			    m_plan.gpu_shares_primary_smt ? 1 : std::max(0, m_current_budget - 1);

			const int next_budget = m_controller.Update(
			    primary_util, worker_util_cores, guest_util, worker_cap,
			    m_plan.gpu_shares_primary_smt, m_current_budget, m_plan.gpu_budget_min,
			    m_plan.gpu_budget_max);
			if (next_budget != m_current_budget) {
				m_current_budget = next_budget;
				RecomputePlanAndReapplyUnlocked(true);
			}
		}
	}

	mutable std::mutex                      m_mutex;
	std::condition_variable                 m_cv;
	std::thread                             m_monitor_thread;
	bool                                    m_valid                  = false;
	bool                                    m_monitor_started        = false;
	bool                                    m_stop_monitor           = false;
	bool                                    m_can_boost_gpu_nice     = false;
	int                                     m_active_gpu_workers      = 0;
	int                                     m_active_gpu_pool_workers = 0;
	int                                     m_current_budget          = 0;
	double                                  m_last_primary_util       = 0.0;
	double                                  m_last_worker_util_cores  = 0.0;
	std::atomic<bool>                       m_gpu_pool_isolated {false};
	std::vector<Thread::PhysicalCoreInfo>   m_cores;
	std::unordered_map<int, int>            m_set_id_to_logical;
	Thread::CoreAllocationPlan              m_plan;
	Thread::AdaptiveGpuBudgetController     m_controller;
	Thread::DominantGuestThreadController   m_dominant_controller;
	uint64_t                                m_isolated_guest_tid = 0;
	std::unordered_map<uint64_t, HostEntry> m_host_threads;
};

} // namespace

#endif

static std::thread::id g_main_thread;

void InitializeThreads() {
	g_main_thread = std::this_thread::get_id();
#ifdef __linux__
	CoreScheduler::Instance().Initialize();
#endif
}

void Thread::SleepMicro(uint32_t micros) {
	SleepNano(uint64_t {micros} * 1000);
}

void Thread::SleepNano(uint64_t nanos) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	SleepHighResolution100ns((nanos + 99) / 100);
#elif defined(__APPLE__) // no clock_nanosleep
	std::this_thread::sleep_for(std::chrono::nanoseconds(nanos));
#else
	if (nanos == 0) {
		return;
	}
	constexpr uint64_t NANOS_PER_SEC = 1000000000;
	// An absolute deadline preserves the requested sleep across signal interruptions.
	timespec deadline {};
	clock_gettime(CLOCK_MONOTONIC, &deadline);
	auto target_nsec = static_cast<uint64_t>(deadline.tv_nsec) + nanos;
	deadline.tv_sec += static_cast<time_t>(target_nsec / NANOS_PER_SEC);
	deadline.tv_nsec = static_cast<long>(target_nsec % NANOS_PER_SEC);
	while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, nullptr) == EINTR) {
	}
#endif
}

bool Thread::IsMainThread() {
	return g_main_thread == std::this_thread::get_id();
}

int Thread::GetRecommendedGpuWorkerCount() {
#ifdef __linux__
	return CoreScheduler::Instance().RecommendedGpuWorkerCount();
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return WindowsCoreScheduler::Instance().RecommendedGpuWorkerCount();
#else
	return 1;
#endif
}

bool Thread::ShouldGpuPoolSpin() {
#ifdef __linux__
	return CoreScheduler::Instance().ShouldGpuPoolSpin();
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return WindowsCoreScheduler::Instance().ShouldGpuPoolSpin();
#else
	return false;
#endif
}

void Thread::RecordGpuPoolSpinNs(uint64_t spin_ns) noexcept {
	g_gpu_pool_spin_ns.fetch_add(spin_ns, std::memory_order_relaxed);
}

uint64_t Thread::GetGpuPoolSpinNs() noexcept {
	return g_gpu_pool_spin_ns.load(std::memory_order_relaxed);
}

Thread::CoreSchedulerStats Thread::GetCoreSchedulerStats() {
#ifdef __linux__
	return CoreScheduler::Instance().GetStats();
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return WindowsCoreScheduler::Instance().GetStats();
#else
	return {};
#endif
}

Thread::ThreadDomain Thread::ClassifyThreadDomain(uint64_t os_tid) {
#ifdef __linux__
	return CoreScheduler::Instance().ClassifyThread(os_tid);
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return WindowsCoreScheduler::Instance().ClassifyThread(os_tid);
#else
	(void)os_tid;
	return ThreadDomain::Other;
#endif
}

Thread::ScopedHostThreadRole::ScopedHostThreadRole(HostThreadRole role): m_role(role) {
#ifdef __linux__
	m_thread_key   = static_cast<uint64_t>(::syscall(SYS_gettid));
	m_assigned_cpu = CoreScheduler::Instance().RegisterHostThread(m_thread_key, pthread_self(),
	                                                              m_role);
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	m_thread_key   = static_cast<uint64_t>(GetCurrentThreadId());
	m_assigned_cpu = WindowsCoreScheduler::Instance().RegisterHostThread(m_thread_key, m_role);
#else
	m_assigned_cpu = ApplyHostThreadScheduling(m_role);
#endif
}

Thread::ScopedHostThreadRole::~ScopedHostThreadRole() {
#ifdef __linux__
	CoreScheduler::Instance().UnregisterHostThread(m_thread_key, m_role);
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	WindowsCoreScheduler::Instance().UnregisterHostThread(m_thread_key, m_role);
#endif
}

int Thread::ApplyHostThreadScheduling(HostThreadRole role) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return WindowsCoreScheduler::Instance().ApplyHostThreadOneShot(role);
#elif defined(__linux__)
	return CoreScheduler::Instance().ApplyHostThreadOneShot(role);
#else
	(void)role;
	return -1;
#endif
}

int Thread::ReserveCoreForCurrentThread() {
	return ApplyHostThreadScheduling(HostThreadRole::GpuPrimary);
}

#ifdef __linux__
void Thread::RestoreProcessAffinity() {
	CoreScheduler::Instance().RestoreProcessAffinity();
}

void Thread::ApplyGuestThreadSchedulingForPthread(pthread_t thread, uint64_t host_tid,
                                                  GuestThreadTier tier, uint64_t guest_mask,
                                                  int guest_priority) {
	CoreScheduler::Instance().ApplyGuestThread(thread, host_tid, tier, guest_mask, guest_priority,
	                                           true);
}

void Thread::UnregisterGuestThread(uint64_t host_tid) {
	CoreScheduler::Instance().UnregisterGuest(host_tid);
}
#endif

void Thread::ApplyGuestThreadScheduling(GuestThreadTier tier, uint64_t guest_mask,
                                        int guest_priority) {
#ifdef __linux__
	CoreScheduler::Instance().ApplyGuestThread(
	    pthread_self(), static_cast<uint64_t>(::syscall(SYS_gettid)), tier, guest_mask,
	    guest_priority, true);
#else
	(void)tier;
	(void)guest_mask;
	(void)guest_priority;
#endif
}

int Thread::GetThreadIdUnique() {
	static std::atomic<int> counter = 0;
	static thread_local int tid     = ++counter;
	return tid;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
Mutex::Mutex() {
	static_assert(sizeof(CRITICAL_SECTION) == sizeof(m_cs) &&
	              alignof(CRITICAL_SECTION) <= alignof(Mutex));
	InitializeCriticalSectionAndSpinCount(ToCs(m_cs), KYTY_CS_SPIN_COUNT);
}

Mutex::~Mutex() {
	DeleteCriticalSection(ToCs(m_cs));
}

void Mutex::Lock() {
	EnterCriticalSection(ToCs(m_cs));
}

void Mutex::Unlock() {
	LeaveCriticalSection(ToCs(m_cs));
}

void CondVar::Signal() {
	WakeConditionVariable(ToCv(&m_cv));
}

void CondVar::SignalAll() {
	WakeAllConditionVariable(ToCv(&m_cv));
}
#endif

void CondVar::Wait(Mutex* mutex) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// A guest signal queued as a special user APC runs only when the wait returns.
	SleepConditionVariableCS(ToCv(&m_cv), ToCs(mutex->m_cs), 10);
#else
	m_cv.wait(mutex->m_mutex);
#endif
}

bool CondVar::WaitFor(Mutex* mutex, uint32_t micros) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return SleepConditionVariableCS(ToCv(&m_cv), ToCs(mutex->m_cs),
	                                micros < 1000 ? 1 : micros / 1000) != 0 ||
	       GetLastError() != ERROR_TIMEOUT;
#else
	return m_cv.wait_for(mutex->m_mutex, std::chrono::microseconds(micros)) ==
	       std::cv_status::no_timeout;
#endif
}

} // namespace Common
