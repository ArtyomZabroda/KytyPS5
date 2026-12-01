#include "common/profiler.h"

#include "common/emulatorConfig.h"
#include "common/perfettoTrace.h"

#include <common/TracyProtocol.hpp>
#include <common/TracyVersion.hpp>
#include <cstdio>
#include <tracy/Tracy.hpp>

#ifdef KYTY_ENABLE_PERFETTO
#include <pthread.h>

PERFETTO_TRACK_EVENT_STATIC_STORAGE();
#endif

namespace Profiler {

void SetThreadName(const char* name) {
#ifdef KYTY_ENABLE_PERFETTO
	if (name != nullptr) {
		pthread_setname_np(pthread_self(), name);
	}
#endif
	if (tracy::ProfilerAvailable() && name != nullptr) {
		tracy::SetThreadName(name);
	}
}

void Initialize() {
#ifdef KYTY_ENABLE_PERFETTO
	perfetto::TracingInitArgs args;
	args.backends = perfetto::kSystemBackend;
	perfetto::Tracing::Initialize(args);
	perfetto::TrackEvent::Register();
#endif
	if (Config::ProfilerEnabled() && !tracy::ProfilerAvailable()) {
		tracy::StartupProfiler();
		TracySetProgramName("KytyPS5");
		::printf("Tracy profiler enabled: client %d.%d.%d, protocol %u, "
		         "broadcast %u, connect to 127.0.0.1:8086\n",
		         tracy::Version::Major, tracy::Version::Minor, tracy::Version::Patch,
		         tracy::ProtocolVersion, tracy::BroadcastVersion);
	}
}

void Shutdown() {
	if (tracy::ProfilerAvailable()) {
		tracy::ShutdownProfiler();
	}
}

} // namespace Profiler
