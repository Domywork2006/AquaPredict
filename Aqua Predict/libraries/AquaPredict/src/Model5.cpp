#include "Model5.h"
#include <math.h>

namespace aquapredict {
void Model5::reset() {
  head_ = size_ = 0;
  has_last_ = false;
}

const Model5::Reading* Model5::lagged(uint64_t now, unsigned lag) const {
  if (now < lag) return nullptr;
  const uint64_t target = now - lag;
  for (unsigned i = 0; i < size_; ++i) {
    const Reading& r = readings_[(head_ + CAPACITY - 1 - i) % CAPACITY];
    if (r.seconds <= target) return target - r.seconds <= 300 ? &r : nullptr;
  }
  return nullptr;
}

bool Model5::predict(double ph, double temp, uint64_t seconds, unsigned day, Estimate& out) {
  if (!isfinite(ph) || !isfinite(temp) || ph < 0 || ph > 14 || day >= 86400 ||
      (has_last_ && seconds <= last_seconds_)) return false;
  const double angle = 6.2831853071795864769 * (day / 3600.0) / 24.0;
  double x[12] = {ph, temp, sin(angle), cos(angle), 0, 0, 0, 0, 0, 0, 0, 0};
  const unsigned lags[4] = {900, 1800, 2700, 3600};
  bool complete = true;
  for (unsigned i = 0; i < 4; ++i) {
    if (!study_candidate_ && i == 2) continue;
    const Reading* r = lagged(seconds, lags[i]);
    if (!r) { complete = false; continue; }
    if (study_candidate_) {
      x[4 + i] = r->ph;
      x[8 + i] = r->temperature;
    } else {
      unsigned j = i == 3 ? 2 : i;
      x[4 + j] = r->ph;
      x[7 + j] = r->temperature;
    }
  }
  out.do_mg_l = complete ? (study_candidate_ ? detail::study(x) : detail::history(x)) : detail::current(x);
  out.history_used = complete;
  out.outside_training_range = ph < 5.3 || ph > 9.08 || temp < 21.0 || temp > 30.6;
  // Retain at most one history sample per 30 seconds to bound memory use.
  unsigned previous = (head_ + CAPACITY - 1) % CAPACITY;
  if (!size_ || seconds - readings_[previous].seconds >= 30) {
    readings_[head_] = {seconds, ph, temp};
    head_ = (head_ + 1) % CAPACITY;
    if (size_ < CAPACITY) ++size_;
  }
  last_seconds_ = seconds;
  has_last_ = true;
  return true;
}
}
