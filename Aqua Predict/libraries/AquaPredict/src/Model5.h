#pragma once
#include <stdint.h>

namespace aquapredict {
namespace detail {
double history(const double* features);
double current(const double* features);
double study(const double* features);
}

struct Estimate {
  double do_mg_l;
  bool history_used;
  bool outside_training_range;
};

// Use one instance per pond. Monotonic seconds must increase after each call.
class Model5 {
 public:
  explicit Model5(bool study_candidate = false) : study_candidate_(study_candidate) {}
  bool predict(double ph, double temperature_c, uint64_t monotonic_seconds,
               unsigned local_seconds_of_day, Estimate& result);
  void reset();

 private:
  struct Reading { uint64_t seconds; double ph, temperature; };
  static const unsigned CAPACITY = 256;
  Reading readings_[CAPACITY];
  unsigned head_ = 0, size_ = 0;
  uint64_t last_seconds_ = 0;
  bool has_last_ = false;
  bool study_candidate_ = false;
  const Reading* lagged(uint64_t now, unsigned lag_seconds) const;
};
}
