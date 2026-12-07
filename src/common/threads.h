#ifndef KYTY_COMMON_THREADS_H_
#define KYTY_COMMON_THREADS_H_

#include "common/common.h"

#include <utility>
#include <vector>

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#include <condition_variable>
#include <mutex>
#endif

#ifdef __linux__
#include <pthread.h>
#endif

namespace Common {

// Call on the main thread before starting other threads.
void InitializeThreads();

namespace Thread {

void SleepMicro(uint32_t micros);
void SleepNano(uint64_t nanos);
bool IsMainThread();
// Unique per thread; never reused by another thread.
int GetThreadIdUnique();
enum class GuestThreadTier {
	High,
	Normal,
	Low,
};

enum class HostThreadRole {
	GpuPrimary,
	GpuWorker,
	GpuPoolWorker,
	HostBackground,
};

enum class ThreadDomain {
	GpuPrimary,
	GpuWorker,
	Guest,
	Background,
	Other,
};

struct CoreSchedulerStats {
	int    physical_cores         = 0;
	int    logical_cores          = 0;
	int    gpu_budget             = 0;
	int    gpu_budget_min         = 0;
	int    gpu_budget_max         = 0;
	int    gpu_primary_logical    = 0;
	int    gpu_worker_logical     = 0;
	int    guest_logical          = 0;
	int    active_gpu_workers     = 0;
	bool   gpu_shares_primary_smt = false;
	double gpu_primary_util       = 0.0;
	double gpu_worker_util_cores  = 0.0;
};

struct PhysicalCoreInfo {
	std::vector<int> siblings;
	int              lowest_cpu         = 0;
	unsigned         performance        = 0;
	unsigned         frequency          = 0;
	int              llc_id             = 0;
	bool             is_efficiency_core = false;
};

struct CoreAllocationPlan {
	std::vector<int>    gpu_primary_cpus;
	std::vector<int>    gpu_worker_cpus;
	std::vector<int>    gpu_pool_worker_cpus;
	std::vector<int>    guest_all_cpus;
	std::vector<int>    guest_pool_cpus;
	std::vector<int>    guest_core6_cpus;
	std::vector<int>    host_background_cpus;
	std::vector<size_t> guest_core_indices;
	int                 gpu_budget_min         = 0;
	int                 gpu_budget_max         = 0;
	int                 active_gpu_budget      = 0;
	bool                gpu_shares_primary_smt = false;
	bool                gpu_pool_isolated      = false;
};

std::pair<int, int> ComputeGpuBudgetBounds(const std::vector<PhysicalCoreInfo>& cores,
                                           int                                  active_gpu_workers);
CoreAllocationPlan  ComputeCoreAllocationPlan(const std::vector<PhysicalCoreInfo>& cores,
                                              int requested_gpu_budget, int active_gpu_workers);

class AdaptiveGpuBudgetController {
public:
	int Update(double gpu_primary_util, double gpu_worker_util_cores, double guest_util,
	           int gpu_worker_capacity_cores, bool sharing_primary_smt, int current_budget,
	           int min_budget, int max_budget);

private:
	int m_up_streak   = 0;
	int m_down_streak = 0;
};

// Universally detects when a single guest thread is saturated and clearly dominates the guest
// domain so it can be granted an SMT-isolated physical P-core without hurting uniform parallel
// workloads.
class DominantGuestThreadController {
public:
	uint64_t Update(uint64_t top1_tid, double top1_util, double top2_util, double isolated_util,
	                double other_guest_util_cores, bool can_isolate,
	                int remaining_pool_logical_cpus = 0);
	void     Reset() noexcept {
		m_isolated_tid   = 0;
		m_candidate_tid  = 0;
		m_promote_streak = 0;
		m_release_streak = 0;
	}

private:
	uint64_t m_isolated_tid   = 0;
	uint64_t m_candidate_tid  = 0;
	int      m_promote_streak = 0;
	int      m_release_streak = 0;
};

int                GetRecommendedGpuWorkerCount();
bool               ShouldGpuPoolSpin();
void               RecordGpuPoolSpinNs(uint64_t spin_ns) noexcept;
uint64_t           GetGpuPoolSpinNs() noexcept;
CoreSchedulerStats GetCoreSchedulerStats();
ThreadDomain       ClassifyThreadDomain(uint64_t os_tid);

class ScopedHostThreadRole {
public:
	explicit ScopedHostThreadRole(HostThreadRole role);
	~ScopedHostThreadRole();

	ScopedHostThreadRole(const ScopedHostThreadRole&)            = delete;
	ScopedHostThreadRole& operator=(const ScopedHostThreadRole&) = delete;

	[[nodiscard]] int AssignedCpu() const { return m_assigned_cpu; }

private:
	HostThreadRole m_role;
	uint64_t       m_thread_key   = 0;
	int            m_assigned_cpu = -1;
};

// Applies host core-tier affinity (and nice/priority where appropriate) for the calling emulator
// thread. Returns the lowest logical CPU of the assigned dedicated GPU pool, or -1 if none.
int ApplyHostThreadScheduling(HostThreadRole role);
// Gives the calling thread the host's top-ranked physical core, which other emulator threads
// leave. Returns the lowest logical processor it reserves, or -1 when no core is reserved.
int ReserveCoreForCurrentThread();
#ifdef __linux__
// Gives the calling thread the affinity the process started with, which exec keeps.
void RestoreProcessAffinity();
void ApplyGuestThreadSchedulingForPthread(pthread_t thread, uint64_t host_tid,
                                          GuestThreadTier tier, uint64_t guest_mask,
                                          int guest_priority);
void UnregisterGuestThread(uint64_t host_tid);
#endif
void ApplyGuestThreadScheduling(GuestThreadTier tier, uint64_t guest_mask, int guest_priority);

} // namespace Thread

// Recursive.
class Mutex {
public:
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	Mutex();
	~Mutex();

	void Lock();
	void Unlock();

	KYTY_CLASS_NO_COPY(Mutex);

private:
	// A CRITICAL_SECTION.
	alignas(8) unsigned char m_cs[40];
#else
	void Lock() { m_mutex.lock(); }
	void Unlock() { m_mutex.unlock(); }

private:
	std::recursive_mutex m_mutex;
#endif

	friend class CondVar;
};

class CondVar {
public:
	CondVar() = default;

	void Wait(Mutex* mutex);
	bool WaitFor(Mutex* mutex, uint32_t micros);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	void Signal();
	void SignalAll();
#else
	void Signal() { m_cv.notify_one(); }
	void SignalAll() { m_cv.notify_all(); }
#endif

	KYTY_CLASS_NO_COPY(CondVar);

private:
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// A CONDITION_VARIABLE, whose initial state is zero.
	void* m_cv = nullptr;
#else
	std::condition_variable_any m_cv;
#endif
};

class LockGuard {
public:
	using mutex_type = Mutex;

	// NOLINTNEXTLINE(google-runtime-references)
	explicit LockGuard(mutex_type& m): m_mutex(m) { m_mutex.Lock(); }

	~LockGuard() { m_mutex.Unlock(); }

	KYTY_CLASS_NO_COPY(LockGuard);

private:
	mutex_type& m_mutex;
};

} // namespace Common

#endif /* KYTY_COMMON_THREADS_H_ */
