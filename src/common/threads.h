#ifndef KYTY_COMMON_THREADS_H_
#define KYTY_COMMON_THREADS_H_

#include "common/common.h"

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#include <condition_variable>
#include <mutex>
#endif

#ifdef __linux__
#include <vector>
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
// Gives the calling thread the host's top-ranked physical core, which other emulator threads
// leave. Returns the lowest logical processor it reserves, or -1 when no core is reserved.
int ReserveCoreForCurrentThread();
#ifdef __linux__
// Gives the calling thread the affinity the process started with, which exec keeps.
void RestoreProcessAffinity();
// Probes whether RealtimeKit is available (without consuming its rate-limit budget).
bool ProbeRealtimeKitAvailable();
// Maps a PS5 guest priority (256=highest .. 767=lowest) to a Linux nice value.
int GuestPriorityToLinuxNice(int ps5_priority);
// Applies a Linux nice value to a thread (by Linux TID), using RealtimeKit on EACCES/EPERM.
bool SetGuestThreadNice(uint64_t os_tid, int nice_value);
// Returns the physical core topology (each entry is a sorted list of SMT sibling CPUs) available
// to guest threads (excluding any core reserved for the host GPU thread).
const std::vector<std::vector<int>>& GetGuestPhysicalCores();
// Returns true when the host has fewer than 13 guest-available logical CPUs (and >= 2 physical
// cores) and therefore designates one protected physical core that confirmed spin-waiting guest
// threads can be evicted from.
bool HasProtectedGuestCore();
// Tests whether the thread's current affinity includes any SMT sibling of the protected core.
bool CanThreadUseProtectedGuestCore(uint64_t os_tid);
// Saved Linux cpu_set_t for reversible spin eviction.
struct SavedCpuAffinity {
	bool          valid = false;
	unsigned char bytes[128] {};
};
// Evicts a confirmed spin-waiting guest thread from all SMT siblings of the protected physical
// core while preserving the rest of its current affinity mask. Saves the prior mask in out_saved.
// Returns false if the mask would not change, no CPUs would remain, or the syscall fails.
bool EvictThreadFromProtectedCore(uint64_t os_tid, SavedCpuAffinity* out_saved);
// Restores a previously saved thread affinity mask.
bool RestoreThreadAffinity(uint64_t os_tid, SavedCpuAffinity* saved);
#endif

// Gives the calling host GPU command-processor thread elevated priority (nice -10 via RealtimeKit
// on Linux when available).
void BoostCurrentThreadForGpu();

// Temporarily restores the initial process CPU affinity for the calling thread (so host helper
// threads spawned from a restricted guest thread, such as SDL/PulseAudio, do not inherit guest
// restrictions), then restores the thread's previous affinity on destruction.
class ScopedProcessAffinity {
public:
	ScopedProcessAffinity();
	~ScopedProcessAffinity();

	KYTY_CLASS_NO_COPY(ScopedProcessAffinity);

private:
#ifdef __linux__
	bool          m_restore = false;
	unsigned char m_saved[128] {};
#endif
};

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
