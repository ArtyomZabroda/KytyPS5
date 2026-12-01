#ifndef KYTY_COMMON_PERFETTO_TRACE_H_
#define KYTY_COMMON_PERFETTO_TRACE_H_

#ifdef KYTY_ENABLE_PERFETTO
#include <perfetto.h>

PERFETTO_DEFINE_CATEGORIES(perfetto::Category("kyty.rendering"),
                           perfetto::Category("kyty.buffer_sync"));

#define KYTY_TRACE_RENDERING(...) TRACE_EVENT("kyty.rendering", __VA_ARGS__)
#define KYTY_TRACE_RENDERING_INSTANT(...) TRACE_EVENT_INSTANT("kyty.rendering", __VA_ARGS__)
#define KYTY_TRACE_BUFFER_SYNC_BEGIN(...) TRACE_EVENT_BEGIN("kyty.buffer_sync", __VA_ARGS__)
#define KYTY_TRACE_BUFFER_SYNC_END(...) TRACE_EVENT_END("kyty.buffer_sync" __VA_OPT__(,) __VA_ARGS__)
#else
#define KYTY_TRACE_RENDERING(...) ((void)0)
#define KYTY_TRACE_RENDERING_INSTANT(...) ((void)0)
#define KYTY_TRACE_BUFFER_SYNC_BEGIN(...) ((void)0)
#define KYTY_TRACE_BUFFER_SYNC_END(...) ((void)0)
#endif

#endif // KYTY_COMMON_PERFETTO_TRACE_H_
