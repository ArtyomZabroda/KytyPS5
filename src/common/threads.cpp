#include "common/threads.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono> // IWYU pragma: keep
#include <ctime>
#include <memory>
#include <thread>
#include <tuple>

#ifdef __linux__
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <sched.h>
#include <string>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

static const cpu_set_t& GetInitialProcessAffinity() {
	static const auto initial = []() -> cpu_set_t {
		cpu_set_t allowed {};
		CPU_ZERO(&allowed);
		sched_getaffinity(0, sizeof(allowed), &allowed);
		return allowed;
	}();
	return initial;
}

struct CoreReservation {
	cpu_set_t allowed {};
	cpu_set_t cpus {};
	int       first = -1;
};

// Threads inherit affinity, so the calling thread and every thread it starts later leave the core.
static const CoreReservation& GetCoreReservation() {
	static const auto reservation = []() -> CoreReservation {
		cpu_set_t allowed {};
		if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
			return {};
		}
		struct Core {
			cpu_set_t cpus {};
			int       lowest      = CPU_SETSIZE;
			unsigned  performance = 0;
			unsigned  frequency   = 0;
		};
		// Keyed by the first CPU of the core's sibling list, which can lie outside the affinity.
		std::map<int, Core> cores;
		for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
			if (!CPU_ISSET(cpu, &allowed)) {
				continue;
			}
			const auto path  = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
			int        first = 0;
			if (!(std::ifstream(path + "topology/thread_siblings_list") >> first)) {
				return {};
			}
			auto& core = cores[first];
			CPU_SET(cpu, &core.cpus);
			core.lowest = std::min(core.lowest, cpu);
			std::ifstream(path + "acpi_cppc/highest_perf") >> core.performance;
			std::ifstream(path + "cpufreq/cpuinfo_max_freq") >> core.frequency;
		}
		// Leave the guest at least the seven cores a PS5 game expects for its own threads.
		if (cores.size() < 8) {
			return {};
		}
		// The highest performance, then frequency, then the last core; core 0 serves interrupts.
		const auto best = std::ranges::max_element(cores, {}, [](const auto& entry) {
			return std::tuple(entry.second.performance, entry.second.frequency, entry.first);
		});
		// Without either value the fastest core is unknown.
		if (best->second.performance == 0 && best->second.frequency == 0) {
			return {};
		}
		cpu_set_t others {};
		CPU_XOR(&others, &allowed, &best->second.cpus);
		if (sched_setaffinity(0, sizeof(others), &others) != 0) {
			return {};
		}
		return {allowed, best->second.cpus, best->second.lowest};
	}();
	return reservation;
}

struct GuestCpuPool {
	std::vector<std::vector<int>> cores;
	cpu_set_t                     all_guest_cpus {};
	cpu_set_t                     spin_allowed_cpus {};
	bool                          has_protected_core = false;
};

static const GuestCpuPool& GetGuestCpuPool() {
	static const auto pool = []() -> GuestCpuPool {
		GuestCpuPool out;
		CPU_ZERO(&out.all_guest_cpus);
		CPU_ZERO(&out.spin_allowed_cpus);

		const auto& res = GetCoreReservation();
		if (res.first >= 0) {
			CPU_XOR(&out.all_guest_cpus, &res.allowed, &res.cpus);
		} else if (sched_getaffinity(0, sizeof(out.all_guest_cpus), &out.all_guest_cpus) != 0) {
			return out;
		}

		std::map<int, std::vector<int>> by_core;
		for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
			if (!CPU_ISSET(cpu, &out.all_guest_cpus)) {
				continue;
			}
			const auto path  = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
			int        first = 0;
			if (!(std::ifstream(path + "topology/thread_siblings_list") >> first)) {
				return out;
			}
			by_core[first].push_back(cpu);
		}

		out.cores.reserve(by_core.size());
		for (auto& [first, cpus]: by_core) {
			std::ranges::sort(cpus);
			out.cores.push_back(std::move(cpus));
		}

		// Designate one protected physical core (all of its SMT siblings) on hosts with fewer than
		// 13 guest-available logical CPUs (e.g. 4C/8T, 6C/12T, 8C/8T), where PS5's 13 guest threads
		// oversubscribe the host. Pick the last physical core (avoiding core 0 interrupts).
		if (out.cores.size() >= 2 && CPU_COUNT(&out.all_guest_cpus) < 13) {
			out.spin_allowed_cpus = out.all_guest_cpus;
			for (int cpu: out.cores.back()) {
				CPU_CLR(cpu, &out.spin_allowed_cpus);
			}
			out.has_protected_core = CPU_COUNT(&out.spin_allowed_cpus) > 0;
		}
		return out;
	}();
	return pool;
}
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
// IWYU pragma: no_include <winbase.h>

#include <bitset>
#include <vector>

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

static int ReserveCore() {
	// Leave explicit affinity/CPU-set policies and multi-group systems alone.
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
		return -1;
	}
	ULONG size = 0;
	GetSystemCpuSetInformation(nullptr, 0, &size, GetCurrentProcess(), 0);
	std::vector<uint8_t> buffer(size);
	if (GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()),
	                               size, &size, GetCurrentProcess(), 0) == 0) {
		return -1;
	}
	using CpuSet = decltype(SYSTEM_CPU_SET_INFORMATION::CpuSet);
	std::vector<const CpuSet*> sets;
	std::bitset<256>           cores;
	for (ULONG offset = 0; offset < size;) {
		const auto& entry = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&buffer[offset]);
		offset += entry.Size;
		if (entry.Type != CpuSetInformation ||
		    (entry.CpuSet.Allocated != 0 && entry.CpuSet.AllocatedToTargetProcess == 0)) {
			continue;
		}
		sets.push_back(&entry.CpuSet);
		cores.set(entry.CpuSet.CoreIndex);
	}
	// Leave the guest at least the seven cores a PS5 game expects for its own threads.
	if (cores.count() < 8) {
		return -1;
	}
	// Highest efficiency, then scheduling class, then the last core; core 0 serves interrupts.
	const auto* best = *std::ranges::max_element(sets, {}, [](const CpuSet* set) {
		return std::tuple(set->EfficiencyClass, set->SchedulingClass, set->CoreIndex);
	});

	std::vector<ULONG> reserved;
	std::vector<ULONG> others;
	int                first = best->LogicalProcessorIndex;
	for (const auto* set: sets) {
		if (set->CoreIndex == best->CoreIndex) {
			reserved.push_back(set->Id);
			first = std::min<int>(first, set->LogicalProcessorIndex);
		} else {
			others.push_back(set->Id);
		}
	}
	if (SetProcessDefaultCpuSets(GetCurrentProcess(), others.data(),
	                             static_cast<ULONG>(others.size())) == 0) {
		return -1;
	}
	if (SetThreadSelectedCpuSets(GetCurrentThread(), reserved.data(),
	                             static_cast<ULONG>(reserved.size())) == 0) {
		SetProcessDefaultCpuSets(GetCurrentProcess(), nullptr, 0);
		return -1;
	}
	return first;
}

#endif

namespace Common {

static std::thread::id g_main_thread;

void InitializeThreads() {
	g_main_thread = std::this_thread::get_id();
#ifdef __linux__
	GetInitialProcessAffinity();
	GetCoreReservation();
	GetGuestCpuPool();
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

int Thread::ReserveCoreForCurrentThread() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return ReserveCore();
#elif defined(__linux__)
	const auto& core = GetCoreReservation();
	return core.first >= 0 && sched_setaffinity(0, sizeof(core.cpus), &core.cpus) == 0 ? core.first
	                                                                                   : -1;
#else
	return -1;
#endif
}

#ifdef __linux__
void Thread::RestoreProcessAffinity() {
	if (const auto& core = GetCoreReservation(); core.first >= 0) {
		sched_setaffinity(0, sizeof(core.allowed), &core.allowed);
	}
}

static std::atomic_bool g_rtkit_available {false};

struct RtKitSdBus;

class RtKitClient {
public:
	using OpenSystemFn     = int (*)(RtKitSdBus**);
	using CallMethodFn     = int (*)(RtKitSdBus*, const char*, const char*, const char*,
	                                 const char*, void*, void**, const char*, ...);
	using GetPropTrivialFn = int (*)(RtKitSdBus*, const char*, const char*, const char*,
	                                 const char*, void*, char, void*);
	using UnrefFn          = RtKitSdBus* (*)(RtKitSdBus*);

	~RtKitClient() {
		if (m_bus != nullptr && m_unref != nullptr) {
			m_unref(m_bus);
		}
		if (m_lib != nullptr) {
			dlclose(m_lib);
		}
	}

	bool Probe() {
		std::lock_guard lock(m_mutex);
		EnsureConnected();
		if (m_bus == nullptr || m_get_prop == nullptr) {
			return false;
		}
		int32_t   min_nice = 0;
		const int r        = m_get_prop(m_bus, "org.freedesktop.RealtimeKit1",
		                                "/org/freedesktop/RealtimeKit1",
		                                "org.freedesktop.RealtimeKit1", "MinNiceLevel", nullptr,
		                                'i', &min_nice);
		return r >= 0 && min_nice <= -6;
	}

	bool SetNice(uint64_t tid, int nice_val) {
		std::lock_guard lock(m_mutex);
		EnsureConnected();
		if (m_bus == nullptr || m_call_method == nullptr) {
			return false;
		}
		const int result = m_call_method(
		    m_bus, "org.freedesktop.RealtimeKit1", "/org/freedesktop/RealtimeKit1",
		    "org.freedesktop.RealtimeKit1", "MakeThreadHighPriority", nullptr, nullptr, "ti", tid,
		    static_cast<int32_t>(nice_val));
		return result >= 0;
	}

private:
	void EnsureConnected() {
		if (m_initialized) {
			return;
		}
		m_initialized = true;
		m_lib         = dlopen("libsystemd.so.0", RTLD_LAZY);
		if (m_lib != nullptr) {
			m_open_system = reinterpret_cast<OpenSystemFn>(dlsym(m_lib, "sd_bus_open_system"));
			m_call_method = reinterpret_cast<CallMethodFn>(dlsym(m_lib, "sd_bus_call_method"));
			m_get_prop =
			    reinterpret_cast<GetPropTrivialFn>(dlsym(m_lib, "sd_bus_get_property_trivial"));
			m_unref = reinterpret_cast<UnrefFn>(dlsym(m_lib, "sd_bus_unref"));
		}
		if (m_open_system != nullptr && m_call_method != nullptr && m_unref != nullptr) {
			if (m_open_system(&m_bus) < 0) {
				m_bus = nullptr;
			}
		}
	}

	std::mutex       m_mutex;
	void*            m_lib         = nullptr;
	OpenSystemFn     m_open_system = nullptr;
	CallMethodFn     m_call_method = nullptr;
	GetPropTrivialFn m_get_prop    = nullptr;
	UnrefFn          m_unref       = nullptr;
	RtKitSdBus*      m_bus         = nullptr;
	bool             m_initialized = false;
};

static RtKitClient& GetRtKitClient() {
	static RtKitClient client;
	return client;
}

bool Thread::ProbeRealtimeKitAvailable() {
	const bool ok = GetRtKitClient().Probe();
	g_rtkit_available.store(ok, std::memory_order_release);
	return ok;
}

int Thread::GuestPriorityToLinuxNice(int ps5_priority) {
	if (g_rtkit_available.load(std::memory_order_acquire)) {
		if (ps5_priority <= 478) {
			return -6;
		}
		if (ps5_priority <= 695) {
			return -3;
		}
		if (ps5_priority <= 720) {
			return 0;
		}
		return 6;
	}
	if (ps5_priority <= 478) {
		return 0;
	}
	if (ps5_priority <= 695) {
		return 2;
	}
	if (ps5_priority <= 720) {
		return 6;
	}
	return 12;
}

bool Thread::SetGuestThreadNice(uint64_t os_tid, int nice_value) {
	if (os_tid == 0) {
		return false;
	}
	errno             = 0;
	const int current = getpriority(PRIO_PROCESS, static_cast<id_t>(os_tid));
	if (errno == 0 && current == nice_value) {
		return true;
	}
	if (setpriority(PRIO_PROCESS, static_cast<id_t>(os_tid), nice_value) == 0) {
		return true;
	}
	if (errno == EACCES || errno == EPERM) {
		return GetRtKitClient().SetNice(os_tid, nice_value);
	}
	return false;
}

const std::vector<std::vector<int>>& Thread::GetGuestPhysicalCores() {
	return GetGuestCpuPool().cores;
}

bool Thread::HasProtectedGuestCore() {
	return GetGuestCpuPool().has_protected_core;
}

bool Thread::CanThreadUseProtectedGuestCore(uint64_t os_tid) {
	const auto& pool = GetGuestCpuPool();
	cpu_set_t current {};
	if (os_tid == 0 || !pool.has_protected_core ||
	    sched_getaffinity(static_cast<pid_t>(os_tid), sizeof(current), &current) != 0) {
		return false;
	}
	return std::ranges::any_of(pool.cores.back(), [&](int cpu) { return CPU_ISSET(cpu, &current); });
}

bool Thread::EvictThreadFromProtectedCore(uint64_t os_tid, SavedCpuAffinity* out_saved) {
	if (os_tid == 0 || out_saved == nullptr) {
		return false;
	}
	const auto& pool = GetGuestCpuPool();
	if (!pool.has_protected_core || pool.cores.empty()) {
		return false;
	}
	static_assert(sizeof(out_saved->bytes) >= sizeof(cpu_set_t));
	cpu_set_t prev {};
	if (sched_getaffinity(static_cast<pid_t>(os_tid), sizeof(prev), &prev) != 0) {
		return false;
	}
	cpu_set_t target = prev;
	for (int cpu: pool.cores.back()) {
		CPU_CLR(cpu, &target);
	}
	if (CPU_COUNT(&target) == 0 || CPU_EQUAL(&prev, &target)) {
		return false;
	}
	if (sched_setaffinity(static_cast<pid_t>(os_tid), sizeof(target), &target) != 0) {
		return false;
	}
	std::memcpy(out_saved->bytes, &prev, sizeof(prev));
	out_saved->valid = true;
	return true;
}

bool Thread::RestoreThreadAffinity(uint64_t os_tid, SavedCpuAffinity* saved) {
	if (os_tid == 0 || saved == nullptr || !saved->valid) {
		return false;
	}
	cpu_set_t prev {};
	std::memcpy(&prev, saved->bytes, sizeof(prev));
	if (sched_setaffinity(static_cast<pid_t>(os_tid), sizeof(prev), &prev) != 0) {
		return false;
	}
	saved->valid = false;
	return true;
}
#endif

void Thread::BoostCurrentThreadForGpu() {
#ifdef __linux__
	const auto tid = static_cast<uint64_t>(syscall(SYS_gettid));
	// Move Thread_Gpu off the protected core only if the nice boost succeeded. The boost lets
	// it preempt spinning workers while leaving the protected core available for guest bursts.
	if (SetGuestThreadNice(tid, -10) && HasProtectedGuestCore()) {
		SavedCpuAffinity unused {};
		EvictThreadFromProtectedCore(tid, &unused);
	}
#endif
}

Thread::ScopedProcessAffinity::ScopedProcessAffinity() {
#ifdef __linux__
	static_assert(sizeof(m_saved) >= sizeof(cpu_set_t));
	cpu_set_t prev {};
	if (sched_getaffinity(0, sizeof(prev), &prev) == 0) {
		std::memcpy(m_saved, &prev, sizeof(prev));
		const auto& initial = GetInitialProcessAffinity();
		if (CPU_COUNT(&initial) > 0 && sched_setaffinity(0, sizeof(initial), &initial) == 0) {
			m_restore = true;
		}
	}
#endif
}

Thread::ScopedProcessAffinity::~ScopedProcessAffinity() {
#ifdef __linux__
	if (m_restore) {
		cpu_set_t prev {};
		std::memcpy(&prev, m_saved, sizeof(prev));
		sched_setaffinity(0, sizeof(prev), &prev);
	}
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
