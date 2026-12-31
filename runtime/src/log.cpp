#include "log.h"

#include <cstdarg>
#include <cstdlib>
#include <mutex>

namespace logging {
int level = 2;
static std::mutex g_mutex;

void write(int lvl, const char* fmt, ...) {
    static const char* kTags[] = {"E", "W", "I", "D", "T"};
    std::lock_guard<std::mutex> lock(g_mutex);
    fprintf(stderr, "[%s] ", kTags[lvl < 0 ? 0 : (lvl > 4 ? 4 : lvl)]);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}
}  // namespace logging

void fatal(const char* fmt, ...) {
    fprintf(stderr, "[FATAL] ");
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
    abort();
}
