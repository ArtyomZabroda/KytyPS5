#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/subsystems.h"
#include "common/threads.h"
#include "common/timer.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"

#include <gtest/gtest.h>

#ifdef __linux__
#include <algorithm>
#include <latch>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#endif

namespace {

namespace LibKernel = Libs::LibKernel;

void* KYTY_SYSV_ABI ReturnNull(void*) {
	return nullptr;
}

TEST(KernelThread, SleepEndsAtItsDeadline) {
	const auto start = Common::SteadyNs();
	EXPECT_EQ(LibKernel::KernelUsleep(1000000), 0);
	const auto elapsed = Common::SteadyNs() - start;
	EXPECT_GE(elapsed, 1000000000u);
	EXPECT_LT(elapsed, 1004000000u);
}

TEST(KernelThread, ThreadsWithoutACpuSetTakeTheCreatorsCpus) {
	LibKernel::KernelCpumask mask = 0;
	EXPECT_EQ(LibKernel::PthreadGetaffinity(LibKernel::PthreadSelf(), &mask), 0);
	EXPECT_EQ(mask, 0x1fffu);

	LibKernel::PthreadAttr attr = nullptr;
	ASSERT_EQ(LibKernel::PthreadAttrInit(&attr), 0);
	EXPECT_EQ(LibKernel::PthreadAttrGetaffinity(&attr, &mask), 0);
	EXPECT_EQ(mask, ~LibKernel::KernelCpumask {0});

	ASSERT_EQ(LibKernel::PthreadSetaffinity(LibKernel::PthreadSelf(), 0x24), 0);
	const auto child_affinity = [&mask](const LibKernel::PthreadAttr* child_attr) {
		LibKernel::Pthread thread = nullptr;
		EXPECT_EQ(LibKernel::PthreadCreate(&thread, child_attr, ReturnNull, nullptr, "Affinity"), 0);
		EXPECT_EQ(LibKernel::PthreadGetaffinity(thread, &mask), 0);
		EXPECT_EQ(LibKernel::PthreadJoin(thread, nullptr), 0);
		return mask;
	};
	EXPECT_EQ(child_affinity(&attr), 0x24u);
	EXPECT_EQ(child_affinity(nullptr), 0x24u);
	ASSERT_EQ(LibKernel::PthreadAttrSetaffinity(&attr, 0x3), 0);
	EXPECT_EQ(child_affinity(&attr), 0x3u);
	EXPECT_EQ(LibKernel::PthreadAttrDestroy(&attr), 0);
	EXPECT_EQ(LibKernel::PthreadSetaffinity(LibKernel::PthreadSelf(), 0x1fff), 0);
}

#ifdef __linux__
void* KYTY_SYSV_ABI CheckLowPriorityNice(void* arg) {
	auto* out_nice = static_cast<int*>(arg);
	*out_nice      = getpriority(PRIO_PROCESS, static_cast<id_t>(::syscall(SYS_gettid)));
	return nullptr;
}

TEST(KernelThread, CoreTiersIsolateNormalFromGpuCoreAndExpandHigh) {
	const auto hw_cpus = static_cast<int>(std::thread::hardware_concurrency());
	if (hw_cpus < 8) {
		GTEST_SKIP() << "Requires at least 8 logical host CPUs";
	}

	ASSERT_EQ(LibKernel::PthreadSetprio(LibKernel::PthreadSelf(), 700), 0);
	cpu_set_t normal_set {};
	ASSERT_EQ(sched_getaffinity(0, sizeof(normal_set), &normal_set), 0);
	const int normal_count = CPU_COUNT(&normal_set);
	EXPECT_GE(normal_count, 2);
	EXPECT_LT(normal_count, hw_cpus);

	// Exclusive PS5 Core-6 mask (0x1000) must be disjoint from cores 0..5 (0x0fff) on <8P hosts.
	ASSERT_EQ(LibKernel::PthreadSetaffinity(LibKernel::PthreadSelf(), 0x1000), 0);
	cpu_set_t core6_set {};
	ASSERT_EQ(sched_getaffinity(0, sizeof(core6_set), &core6_set), 0);

	ASSERT_EQ(LibKernel::PthreadSetaffinity(LibKernel::PthreadSelf(), 0x0fff), 0);
	cpu_set_t pool_set {};
	ASSERT_EQ(sched_getaffinity(0, sizeof(pool_set), &pool_set), 0);

	cpu_set_t core6_overlap {};
	CPU_AND(&core6_overlap, &core6_set, &pool_set);
	EXPECT_EQ(CPU_COUNT(&core6_overlap), 0);
	EXPECT_EQ(LibKernel::PthreadSetaffinity(LibKernel::PthreadSelf(), 0x1fff), 0);

	ASSERT_EQ(LibKernel::PthreadSetprio(LibKernel::PthreadSelf(), 680), 0);
	cpu_set_t high_set {};
	ASSERT_EQ(sched_getaffinity(0, sizeof(high_set), &high_set), 0);
	EXPECT_GE(CPU_COUNT(&high_set), normal_count);
	if (hw_cpus < 14) {
		EXPECT_GT(CPU_COUNT(&high_set), CPU_COUNT(&pool_set));
	}

	// High-tier guest threads must never preempt the dedicated GpuPrimary core.
	cpu_set_t primary_set {};
	std::thread([&] {
		Common::Thread::ScopedHostThreadRole gpu_role(Common::Thread::HostThreadRole::GpuPrimary);
		sched_getaffinity(0, sizeof(primary_set), &primary_set);
	}).join();
	cpu_set_t high_gpu_overlap {};
	CPU_AND(&high_gpu_overlap, &high_set, &primary_set);
	EXPECT_EQ(CPU_COUNT(&high_gpu_overlap), 0);

	ASSERT_EQ(LibKernel::PthreadSetprio(LibKernel::PthreadSelf(), 700), 0);
	cpu_set_t restored_set {};
	ASSERT_EQ(sched_getaffinity(0, sizeof(restored_set), &restored_set), 0);
	EXPECT_EQ(CPU_COUNT(&restored_set), normal_count);

	LibKernel::PthreadAttr attr = nullptr;
	ASSERT_EQ(LibKernel::PthreadAttrInit(&attr), 0);
	LibKernel::KernelSchedParam param {.sched_priority = 740};
	ASSERT_EQ(LibKernel::PthreadAttrSetschedparam(&attr, &param), 0);

	int                child_nice = 0;
	LibKernel::Pthread child      = nullptr;
	ASSERT_EQ(LibKernel::PthreadCreate(&child, &attr, CheckLowPriorityNice, &child_nice, "LowPrio"),
	          0);
	EXPECT_GE(LibKernel::PthreadGetPriorityForKernel(child), 740);
	ASSERT_EQ(LibKernel::PthreadJoin(child, nullptr), 0);
	EXPECT_GE(child_nice, 5);
	EXPECT_EQ(LibKernel::PthreadAttrDestroy(&attr), 0);
}

TEST(KernelThread, HostThreadRolesIsolateGpuPrimaryWorkerAndBackground) {
	const auto hw_cpus = static_cast<int>(std::thread::hardware_concurrency());
	if (hw_cpus < 8) {
		GTEST_SKIP() << "Requires at least 8 logical host CPUs";
	}

	cpu_set_t  primary_set {};
	cpu_set_t  worker_set {};
	cpu_set_t  bg_set {};
	int        primary_cpu = -1;
	int        worker_cpu  = -1;
	int        bg_nice     = 0;
	std::latch registered_latch(3);
	std::latch release_latch(1);
	std::latch sampled_latch(3);

	std::thread t_primary([&] {
		Common::Thread::ScopedHostThreadRole role(Common::Thread::HostThreadRole::GpuPrimary);
		primary_cpu = role.AssignedCpu();
		registered_latch.count_down();
		release_latch.wait();
		sched_getaffinity(0, sizeof(primary_set), &primary_set);
		sampled_latch.arrive_and_wait();
	});
	std::thread t_worker([&] {
		Common::Thread::ScopedHostThreadRole role(Common::Thread::HostThreadRole::GpuWorker);
		worker_cpu = role.AssignedCpu();
		registered_latch.count_down();
		release_latch.wait();
		sched_getaffinity(0, sizeof(worker_set), &worker_set);
		sampled_latch.arrive_and_wait();
	});
	std::thread t_bg([&] {
		Common::Thread::ScopedHostThreadRole role(Common::Thread::HostThreadRole::HostBackground);
		registered_latch.count_down();
		release_latch.wait();
		sched_getaffinity(0, sizeof(bg_set), &bg_set);
		bg_nice = getpriority(PRIO_PROCESS, static_cast<id_t>(::syscall(SYS_gettid)));
		sampled_latch.arrive_and_wait();
	});

	registered_latch.wait();
	release_latch.count_down();
	t_primary.join();
	t_worker.join();
	t_bg.join();

	EXPECT_GE(primary_cpu, 0);
	EXPECT_GE(worker_cpu, 0);
	EXPECT_GE(CPU_COUNT(&primary_set), 1);
	EXPECT_GE(CPU_COUNT(&worker_set), 1);
	EXPECT_GE(bg_nice, 10);

	cpu_set_t gpu_overlap {};
	CPU_AND(&gpu_overlap, &primary_set, &worker_set);
	EXPECT_EQ(CPU_COUNT(&gpu_overlap), 0);

	cpu_set_t bg_overlap {};
	CPU_AND(&bg_overlap, &worker_set, &bg_set);
	EXPECT_EQ(CPU_COUNT(&bg_overlap), 0);
}

TEST(KernelThread, SyntheticTopologyAllocationScalesAcrossCpus) {
	using Common::Thread::ComputeCoreAllocationPlan;
	using Common::Thread::PhysicalCoreInfo;

	auto make_smt = [](int p_cores, int llc_split_at, unsigned perf_split_at,
	                   int e_cores) -> std::vector<PhysicalCoreInfo> {
		std::vector<PhysicalCoreInfo> cores;
		int                           logical = 0;
		for (int i = 0; i < p_cores; ++i) {
			PhysicalCoreInfo c;
			c.siblings           = {logical, logical + p_cores};
			c.lowest_cpu         = logical;
			c.performance        = (perf_split_at > 0 && static_cast<unsigned>(i) >= perf_split_at)
			                           ? 200u
			                           : 160u;
			c.frequency          = 5000000u;
			c.llc_id             = (llc_split_at > 0 && i >= llc_split_at) ? 1 : 0;
			c.is_efficiency_core = false;
			cores.push_back(std::move(c));
			++logical;
		}
		for (int i = 0; i < e_cores; ++i) {
			PhysicalCoreInfo c;
			const int        cpu = p_cores * 2 + i;
			c.siblings           = {cpu};
			c.lowest_cpu         = cpu;
			c.performance        = 100u;
			c.frequency          = 3500000u;
			c.llc_id             = 0;
			c.is_efficiency_core = true;
			cores.push_back(std::move(c));
		}
		return cores;
	};

	auto contains = [](const std::vector<int>& v, int x) {
		return std::ranges::find(v, x) != v.end();
	};

	// 4c/8t: 1 core split on SMT when 1 worker, 2 cores when >=2 workers.
	const auto c4_1 = ComputeCoreAllocationPlan(make_smt(4, 0, 0, 0), 1, 1);
	EXPECT_EQ(c4_1.gpu_budget_min, 1);
	EXPECT_EQ(c4_1.gpu_budget_max, 1);
	EXPECT_TRUE(c4_1.gpu_shares_primary_smt);
	EXPECT_EQ(c4_1.gpu_primary_cpus.size(), 1u);
	EXPECT_EQ(c4_1.gpu_worker_cpus.size(), 1u);
	EXPECT_FALSE(c4_1.gpu_pool_isolated);
	EXPECT_EQ(c4_1.gpu_pool_worker_cpus.size(), 1u);
	EXPECT_EQ(c4_1.guest_core6_cpus.size(), c4_1.guest_all_cpus.size());

	const auto c4_2 = ComputeCoreAllocationPlan(make_smt(4, 0, 0, 0), 2, 2);
	EXPECT_EQ(c4_2.gpu_budget_max, 2);
	EXPECT_EQ(c4_2.active_gpu_budget, 2);
	EXPECT_FALSE(c4_2.gpu_shares_primary_smt);
	EXPECT_EQ(c4_2.gpu_primary_cpus.size(), 2u);
	EXPECT_EQ(c4_2.gpu_worker_cpus.size(), 2u);
	EXPECT_TRUE(c4_2.gpu_pool_isolated);
	EXPECT_EQ(c4_2.gpu_pool_worker_cpus.size(), 1u);

	// 6c/12t: scales from 1 core (SMT split) to 2 cores (whole primary core + 1 worker core).
	const auto c6_min = ComputeCoreAllocationPlan(make_smt(6, 0, 0, 0), 1, 1);
	EXPECT_EQ(c6_min.active_gpu_budget, 1);
	EXPECT_TRUE(c6_min.gpu_shares_primary_smt);
	EXPECT_FALSE(c6_min.gpu_pool_isolated);
	EXPECT_EQ(c6_min.gpu_pool_worker_cpus.size(), 1u);
	EXPECT_EQ(c6_min.guest_core_indices.size(), 5u);
	EXPECT_EQ(c6_min.guest_core6_cpus.size(), 1u);

	const auto c6_max = ComputeCoreAllocationPlan(make_smt(6, 0, 0, 0), 2, 2);
	EXPECT_EQ(c6_max.active_gpu_budget, 2);
	EXPECT_FALSE(c6_max.gpu_shares_primary_smt);
	EXPECT_EQ(c6_max.gpu_primary_cpus.size(), 2u);
	EXPECT_EQ(c6_max.gpu_worker_cpus.size(), 2u);
	EXPECT_TRUE(c6_max.gpu_pool_isolated);
	EXPECT_EQ(c6_max.gpu_pool_worker_cpus.size(), 1u);
	EXPECT_EQ(c6_max.guest_core_indices.size(), 4u);

	// 8c/16t: scales up to 3 GPU cores.
	const auto c8 = ComputeCoreAllocationPlan(make_smt(8, 0, 0, 0), 3, 2);
	EXPECT_EQ(c8.gpu_budget_max, 3);
	EXPECT_EQ(c8.active_gpu_budget, 3);
	EXPECT_EQ(c8.gpu_primary_cpus.size(), 2u);
	EXPECT_EQ(c8.gpu_worker_cpus.size(), 4u);
	EXPECT_TRUE(c8.gpu_pool_isolated);
	EXPECT_EQ(c8.gpu_pool_worker_cpus.size(), 3u);

	// 12c/24t (2 CCDs, split at core 6): GPU workers stay on primary CCD, >=7 guest cores remain.
	const auto c12_cores = make_smt(12, 6, 6, 0);
	const auto c12       = ComputeCoreAllocationPlan(c12_cores, 3, 2);
	EXPECT_EQ(c12.active_gpu_budget, 3);
	EXPECT_GE(c12.guest_core_indices.size(), 7u);
	for (const int cpu: c12.gpu_worker_cpus) {
		EXPECT_GE(cpu % 12, 6);
	}

	// 16c/32t (2 CCDs, split at core 8): GPU on CCD 1, guest cores prefer CCD 0 (8 cores >= 7).
	const auto c16_cores = make_smt(16, 8, 8, 0);
	const auto c16       = ComputeCoreAllocationPlan(c16_cores, 4, 3);
	EXPECT_EQ(c16.active_gpu_budget, 4);
	EXPECT_GE(c16.guest_core_indices.size(), 7u);
	EXPECT_EQ(c16_cores[c16.guest_core_indices[0]].llc_id, 0);

	// 8P+8E hybrid: HostBackground prefers E-cores, GPU stays on P-cores.
	const auto hybrid_cores = make_smt(8, 0, 0, 8);
	const auto hybrid       = ComputeCoreAllocationPlan(hybrid_cores, 2, 1);
	EXPECT_EQ(hybrid.active_gpu_budget, 2);
	for (const int cpu: hybrid.gpu_primary_cpus) {
		EXPECT_LT(cpu, 16);
	}
	for (const int cpu: hybrid.host_background_cpus) {
		EXPECT_GE(cpu, 16);
		EXPECT_FALSE(contains(hybrid.gpu_primary_cpus, cpu));
		EXPECT_FALSE(contains(hybrid.gpu_worker_cpus, cpu));
	}
}

TEST(KernelThread, AdaptiveGpuBudgetControllerHysteresis) {
	Common::Thread::AdaptiveGpuBudgetController ctrl;
	int                                         budget = 1;

	// Two noisy spikes must NOT trigger scale-up.
	budget = ctrl.Update(0.85, 0.40, 0.80, 1, true, budget, 1, 2);
	EXPECT_EQ(budget, 1);
	budget = ctrl.Update(0.85, 0.40, 0.80, 1, true, budget, 1, 2);
	EXPECT_EQ(budget, 1);
	// Quiet window resets streak.
	budget = ctrl.Update(0.50, 0.10, 0.80, 1, true, budget, 1, 2);
	EXPECT_EQ(budget, 1);

	// Busy guest (>=0.65): worker at 0.20 (<0.25) must NOT scale up even with high primary load.
	for (int i = 0; i < 4; ++i) {
		budget = ctrl.Update(0.80, 0.20, 0.82, 1, true, budget, 1, 2);
		EXPECT_EQ(budget, 1);
	}

	// Busy guest (>=0.65): worker at 0.30 (>0.25) scales up 1 -> 2 after 3 windows.
	budget = ctrl.Update(0.80, 0.30, 0.82, 1, true, budget, 1, 2);
	budget = ctrl.Update(0.80, 0.30, 0.82, 1, true, budget, 1, 2);
	budget = ctrl.Update(0.80, 0.30, 0.82, 1, true, budget, 1, 2);
	EXPECT_EQ(budget, 2);

	// Six consecutive low-load windows scale down 2 -> 1.
	for (int i = 0; i < 5; ++i) {
		budget = ctrl.Update(0.40, 0.10, 0.50, 1, false, budget, 1, 2);
		EXPECT_EQ(budget, 2);
	}
	budget = ctrl.Update(0.40, 0.10, 0.50, 1, false, budget, 1, 2);
	EXPECT_EQ(budget, 1);

	// Guest has headroom (<0.65, e.g. Astro's Playroom): softer threshold (>0.65 primary, >0.10 worker) scales up 1 -> 2.
	budget = ctrl.Update(0.75, 0.18, 0.49, 1, true, budget, 1, 2);
	budget = ctrl.Update(0.75, 0.18, 0.49, 1, true, budget, 1, 2);
	budget = ctrl.Update(0.75, 0.18, 0.49, 1, true, budget, 1, 2);
	EXPECT_EQ(budget, 2);

	// If guest becomes heavily pressured (>0.85) while workers are light (<0.20), scale back down 2 -> 1 after 6 windows.
	for (int i = 0; i < 5; ++i) {
		budget = ctrl.Update(0.75, 0.15, 0.90, 1, false, budget, 1, 2);
		EXPECT_EQ(budget, 2);
	}
	budget = ctrl.Update(0.75, 0.15, 0.90, 1, false, budget, 1, 2);
	EXPECT_EQ(budget, 1);
}

TEST(KernelThread, CoreSchedulerStatsAndThreadDomainClassification) {
	const auto stats = Common::Thread::GetCoreSchedulerStats();
	EXPECT_GT(stats.physical_cores, 0);
	EXPECT_GT(stats.logical_cores, 0);
	EXPECT_GE(stats.gpu_budget, stats.gpu_budget_min);

	Common::Thread::ThreadDomain domain = Common::Thread::ThreadDomain::Other;
	std::thread([&] {
		Common::Thread::ScopedHostThreadRole role(Common::Thread::HostThreadRole::GpuPrimary);
		domain = Common::Thread::ClassifyThreadDomain(
		    static_cast<uint64_t>(::syscall(SYS_gettid)));
	}).join();
	EXPECT_EQ(domain, Common::Thread::ThreadDomain::GpuPrimary);
}
#endif

TEST(KernelThread, DominantGuestThreadControllerHysteresis) {
	Common::Thread::DominantGuestThreadController ctrl;

	// Uniform parallel workload (90% vs 88%) must not isolate a single thread.
	for (int i = 0; i < 4; ++i) {
		EXPECT_EQ(ctrl.Update(100, 0.90, 0.88, 0.0, 3.0, true), 0u);
	}

	// Single dominant saturated thread (94% vs 24% + 2.0 other cores) promotes after 2 ticks.
	EXPECT_EQ(ctrl.Update(100, 0.94, 0.24, 0.0, 2.0, true), 0u);
	EXPECT_EQ(ctrl.Update(100, 0.94, 0.24, 0.0, 2.0, true), 100u);

	// Stays isolated while hot.
	EXPECT_EQ(ctrl.Update(100, 0.88, 0.25, 0.88, 2.0, true), 100u);

	// Releases after 4 consecutive light ticks (< 0.65).
	EXPECT_EQ(ctrl.Update(100, 0.50, 0.20, 0.50, 1.0, true), 100u);
	EXPECT_EQ(ctrl.Update(100, 0.50, 0.20, 0.50, 1.0, true), 100u);
	EXPECT_EQ(ctrl.Update(100, 0.50, 0.20, 0.50, 1.0, true), 100u);
	EXPECT_EQ(ctrl.Update(100, 0.50, 0.20, 0.50, 1.0, true), 0u);

	// Topology unable to isolate immediately resets.
	EXPECT_EQ(ctrl.Update(200, 0.92, 0.20, 0.0, 1.5, true, 6), 0u);
	EXPECT_EQ(ctrl.Update(200, 0.92, 0.20, 0.0, 1.5, true, 6), 200u);
	EXPECT_EQ(ctrl.Update(200, 0.92, 0.20, 0.92, 1.5, false, 6), 0u);

	// Saturated remaining guest pool (>=58% of remaining logical CPUs) blocks promotion and
	// releases quickly (>=68% releases immediately, 58-68% releases in 2 ticks).
	EXPECT_EQ(ctrl.Update(300, 0.90, 0.40, 0.0, 3.6, true, 6), 0u);
	EXPECT_EQ(ctrl.Update(300, 0.90, 0.40, 0.0, 3.6, true, 6), 0u);

	EXPECT_EQ(ctrl.Update(300, 0.90, 0.25, 0.0, 2.5, true, 6), 0u);
	EXPECT_EQ(ctrl.Update(300, 0.90, 0.25, 0.0, 2.5, true, 6), 300u);
	EXPECT_EQ(ctrl.Update(300, 0.90, 0.35, 0.90, 3.6, true, 6), 300u);
	EXPECT_EQ(ctrl.Update(300, 0.90, 0.35, 0.90, 3.6, true, 6), 0u);

	EXPECT_EQ(ctrl.Update(300, 0.90, 0.25, 0.0, 2.5, true, 6), 0u);
	EXPECT_EQ(ctrl.Update(300, 0.90, 0.25, 0.0, 2.5, true, 6), 300u);
	EXPECT_EQ(ctrl.Update(300, 0.90, 0.42, 0.90, 4.2, true, 6), 0u);
}

TEST(KernelThread, KernelPriorityReflectsGuestPthreadSetprio) {
	ASSERT_EQ(LibKernel::PthreadSetprio(LibKernel::PthreadSelf(), 680), 0);
	EXPECT_EQ(LibKernel::PthreadGetPriorityForKernel(LibKernel::PthreadSelf()), 680);
	EXPECT_EQ(LibKernel::PthreadSetprio(LibKernel::PthreadSelf(), 700), 0);
	EXPECT_EQ(LibKernel::PthreadGetPriorityForKernel(LibKernel::PthreadSelf()), 700);
}

} // namespace

int main(int argc, char** argv) {
	Common::InitializeThreads();
	Common::Subsystems subsystems;
	subsystems.Initialize<Config::Lifecycle>();
	subsystems.Initialize<Log::Lifecycle>();
	// Guest threads allocate their TLS in guest memory.
	subsystems.Initialize<LibKernel::Memory::Lifecycle>();
	LibKernel::Initialize();
	LibKernel::PthreadInitSelfForMainThread();
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
