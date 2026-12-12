// Host stand-ins for the three Pico-specific TFLite Micro files (logging, timer, setup).
#include <cstdarg>
#include <cstdint>
#include <cstdio>
extern "C" void DebugLog(const char* format, va_list args) { vfprintf(stderr, format, args); }
extern "C" int DebugVsnprintf(char* buffer, size_t buf_size, const char* format, va_list vlist) {
  return vsnprintf(buffer, buf_size, format, vlist);
}
namespace tflite {
uint32_t ticks_per_second() { return 0; }
uint32_t GetCurrentTimeTicks() { return 0; }
void InitializeTarget() {}
}  // namespace tflite
