#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/subsystems.h"
#include "common/threads.h"
#include "common/timer.h"
#include "kernel/guestSpinDetector.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"

#include <array>
#include <gtest/gtest.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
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

TEST(KernelThread, PosixSoloschedAttributeRoundTrips) {
	LibKernel::PthreadAttr attr = nullptr;
	ASSERT_EQ(LibKernel::PthreadAttrInit(&attr), 0);
	int solosched = 0;
	EXPECT_EQ(Libs::Posix::pthread_attr_setsolosched_np(&attr, 1), 0);
	EXPECT_EQ(LibKernel::PthreadAttrGetsolosched(&attr, &solosched), 0);
	EXPECT_EQ(solosched, 1);
	EXPECT_EQ(LibKernel::PthreadAttrDestroy(&attr), 0);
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

TEST(KernelThread, SpinClassifierDistinguishesSpinLocksFromComputeLoops) {
	constexpr uint64_t base = 0x100000;

	// 1. PAUSE + memory poll + backward branch:
	//    mov eax, [rdi] (8b 07) ; pause (f3 90) ; test eax, eax (85 c0) ; je -8 (74 f8)
	const std::array<uint8_t, 8> pause_spin {0x8b, 0x07, 0xf3, 0x90, 0x85, 0xc0, 0x74, 0xf8};
	EXPECT_EQ(LibKernel::ClassifySpinCodeWindow(pause_spin.data(), pause_spin.size(), base,
	                                            base + 2, base + 6),
	          LibKernel::SpinCodeVerdict::SpinLoop);

	// 2. LOCK CMPXCHG retry loop:
	//    xor eax, eax (31 c0) ; lock cmpxchg [rdi], ecx (f0 0f b1 0f) ; jne -8 (75 f8)
	const std::array<uint8_t, 8> cas_spin {0x31, 0xc0, 0xf0, 0x0f, 0xb1, 0x0f, 0x75, 0xf8};
	EXPECT_EQ(LibKernel::ClassifySpinCodeWindow(cas_spin.data(), cas_spin.size(), base, base + 2,
	                                            base + 6),
	          LibKernel::SpinCodeVerdict::SpinLoop);

	// 3. SSE compute loop (must NOT be classified as SpinLoop):
	//    addps xmm0, xmm1 (0f 58 c1) ; dec rcx (48 ff c9) ; jne -8 (75 f8)
	const std::array<uint8_t, 8> sse_compute {0x0f, 0x58, 0xc1, 0x48, 0xff, 0xc9, 0x75, 0xf8};
	EXPECT_EQ(LibKernel::ClassifySpinCodeWindow(sse_compute.data(), sse_compute.size(), base,
	                                            base, base + 6),
	          LibKernel::SpinCodeVerdict::ComputeLoop);

	// 4. Integer IMUL compute loop (must NOT be classified as SpinLoop):
	//    imul rax, rdx (48 0f af c2) ; dec rcx (48 ff c9) ; jne -9 (75 f7)
	const std::array<uint8_t, 9> imul_compute {0x48, 0x0f, 0xaf, 0xc2, 0x48, 0xff, 0xc9, 0x75,
	                                           0xf7};
	EXPECT_EQ(LibKernel::ClassifySpinCodeWindow(imul_compute.data(), imul_compute.size(), base,
	                                            base, base + 7),
	          LibKernel::SpinCodeVerdict::ComputeLoop);

	// 5. Pure flag poll without PAUSE (must be SpinLoop):
	//    mov eax, [rdi] (8b 07) ; test eax, eax (85 c0) ; je -6 (74 fa)
	const std::array<uint8_t, 6> flag_poll {0x8b, 0x07, 0x85, 0xc0, 0x74, 0xfa};
	EXPECT_EQ(LibKernel::ClassifySpinCodeWindow(flag_poll.data(), flag_poll.size(), base, base,
	                                            base + 4),
	          LibKernel::SpinCodeVerdict::SpinLoop);

	// 6. Indexed array summation (must NOT be classified as SpinLoop):
	//    add rax, [rdi+rcx*8] (48 03 04 cf) ; inc rcx (48 ff c1) ; cmp rcx, rdx (48 39 d1) ; jne -12 (75 f4)
	const std::array<uint8_t, 12> array_sum {0x48, 0x03, 0x04, 0xcf, 0x48, 0xff,
	                                         0xc1, 0x48, 0x39, 0xd1, 0x75, 0xf4};
	EXPECT_EQ(LibKernel::ClassifySpinCodeWindow(array_sum.data(), array_sum.size(), base, base,
	                                            base + 10),
	          LibKernel::SpinCodeVerdict::Unknown);

	// 7. Pointer-stepping array summation (must NOT be classified as SpinLoop):
	//    add rax, [rdi] (48 03 07) ; add rdi, 8 (48 83 c7 08) ; dec rcx (48 ff c9) ; jne -12 (75 f4)
	const std::array<uint8_t, 12> ptr_sum {0x48, 0x03, 0x07, 0x48, 0x83, 0xc7,
	                                       0x08, 0x48, 0xff, 0xc9, 0x75, 0xf4};
	EXPECT_EQ(LibKernel::ClassifySpinCodeWindow(ptr_sum.data(), ptr_sum.size(), base, base,
	                                            base + 10),
	          LibKernel::SpinCodeVerdict::Unknown);

	// 8. LOCK INC with local loop counter (must NOT be classified as SpinLoop):
	//    lock inc qword ptr [rdi] (f0 48 ff 07) ; dec rcx (48 ff c9) ; jne -9 (75 f7)
	const std::array<uint8_t, 9> lock_inc {0xf0, 0x48, 0xff, 0x07, 0x48, 0xff, 0xc9, 0x75, 0xf7};
	EXPECT_EQ(LibKernel::ClassifySpinCodeWindow(lock_inc.data(), lock_inc.size(), base, base,
	                                            base + 7),
	          LibKernel::SpinCodeVerdict::Unknown);

	// 9. Register-only loop with no pause/atomic/memory read:
	//    dec rcx (48 ff c9) ; jne -5 (75 fb)
	const std::array<uint8_t, 5> reg_loop {0x48, 0xff, 0xc9, 0x75, 0xfb};
	EXPECT_EQ(LibKernel::ClassifySpinCodeWindow(reg_loop.data(), reg_loop.size(), base, base,
	                                            base + 3),
	          LibKernel::SpinCodeVerdict::Unknown);
}

#if defined(__linux__)
TEST(KernelThread, ProtectedCoreEvictionAndPriorityOrderingWork) {
	const int high   = Common::Thread::GuestPriorityToLinuxNice(256);
	const int elev   = Common::Thread::GuestPriorityToLinuxNice(680);
	const int normal = Common::Thread::GuestPriorityToLinuxNice(700);
	const int low    = Common::Thread::GuestPriorityToLinuxNice(767);
	EXPECT_LT(high, elev);
	EXPECT_LT(elev, normal);
	EXPECT_LT(normal, low);

	if (Common::Thread::HasProtectedGuestCore()) {
		const auto  tid            = static_cast<uint64_t>(syscall(SYS_gettid));
		const auto& cores          = Common::Thread::GetGuestPhysicalCores();
		ASSERT_GE(cores.size(), 2u);
		const auto& first_core     = cores.front();
		const auto& protected_core = cores.back();

		// Start with a narrower mask (only core 0 + protected core) to verify exact restore.
		cpu_set_t original_mask {};
		ASSERT_EQ(sched_getaffinity(0, sizeof(original_mask), &original_mask), 0);

		cpu_set_t narrow_mask {};
		CPU_ZERO(&narrow_mask);
		for (int cpu: first_core) {
			CPU_SET(cpu, &narrow_mask);
		}
		for (int cpu: protected_core) {
			CPU_SET(cpu, &narrow_mask);
		}
		ASSERT_EQ(sched_setaffinity(0, sizeof(narrow_mask), &narrow_mask), 0);
		EXPECT_TRUE(Common::Thread::CanThreadUseProtectedGuestCore(tid));

		Common::Thread::SavedCpuAffinity saved {};
		ASSERT_TRUE(Common::Thread::EvictThreadFromProtectedCore(tid, &saved));
		EXPECT_FALSE(Common::Thread::CanThreadUseProtectedGuestCore(tid));
		Common::Thread::SavedCpuAffinity redundant {};
		EXPECT_FALSE(Common::Thread::EvictThreadFromProtectedCore(tid, &redundant));
		EXPECT_FALSE(redundant.valid);
		cpu_set_t evicted_mask {};
		ASSERT_EQ(sched_getaffinity(0, sizeof(evicted_mask), &evicted_mask), 0);
		for (int cpu: protected_core) {
			EXPECT_FALSE(CPU_ISSET(cpu, &evicted_mask));
		}
		for (int cpu: first_core) {
			EXPECT_TRUE(CPU_ISSET(cpu, &evicted_mask));
		}
		EXPECT_EQ(CPU_COUNT(&evicted_mask), static_cast<int>(first_core.size()));

		ASSERT_TRUE(Common::Thread::RestoreThreadAffinity(tid, &saved));
		EXPECT_TRUE(Common::Thread::CanThreadUseProtectedGuestCore(tid));
		cpu_set_t restored_mask {};
		ASSERT_EQ(sched_getaffinity(0, sizeof(restored_mask), &restored_mask), 0);
		EXPECT_TRUE(CPU_EQUAL(&narrow_mask, &restored_mask));

		ASSERT_EQ(sched_setaffinity(0, sizeof(original_mask), &original_mask), 0);
	}
}
#endif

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
