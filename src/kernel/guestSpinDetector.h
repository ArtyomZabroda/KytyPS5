#ifndef KYTY_KERNEL_GUEST_SPIN_DETECTOR_H_
#define KYTY_KERNEL_GUEST_SPIN_DETECTOR_H_

#include "common/common.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace Libs::LibKernel {

enum class SpinCodeVerdict : uint8_t {
	Unknown,
	SpinLoop,
	ComputeLoop,
};

// Decodes a small x86-64 guest code window [base_addr, base_addr + size) around a hot RIP
// cluster [cluster_start, cluster_end] and classifies whether the enclosing tight loop is an
// active spin-wait (PAUSE / atomic CAS / tight memory poll with backward branch and no heavy
// compute instructions) vs a compute loop or unknown code.
SpinCodeVerdict ClassifySpinCodeWindow(const uint8_t* code, size_t size, uint64_t base_addr,
                                       uint64_t cluster_start, uint64_t cluster_end);

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
struct SpinCandidateSnapshot {
	uint64_t host_tid                  = 0;
	int      guest_priority            = 700;
	uint64_t max_consecutive_hle_ebusy = 0;
};

class GuestSpinDetector {
public:
	GuestSpinDetector();
	~GuestSpinDetector();

	KYTY_CLASS_NO_COPY(GuestSpinDetector);

	void Tick(const std::vector<SpinCandidateSnapshot>& threads, double elapsed_sec);

private:
	struct Impl;
	Impl* m_impl = nullptr;
};
#endif

} // namespace Libs::LibKernel

#endif /* KYTY_KERNEL_GUEST_SPIN_DETECTOR_H_ */
