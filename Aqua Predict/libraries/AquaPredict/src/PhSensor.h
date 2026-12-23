#pragma once
#include <Arduino.h>
#include <math.h>

namespace aquapredict {
struct PhCalibration {
  double mv1, ph1, mv2, ph2;
};

inline bool phFromMillivolts(double mv, const PhCalibration& c, double& ph) {
  if (!isfinite(mv) || !isfinite(c.mv1) || !isfinite(c.mv2) ||
      !isfinite(c.ph1) || !isfinite(c.ph2) || fabs(c.mv2 - c.mv1) < 1.0) return false;
  ph = c.ph1 + (mv - c.mv1) * (c.ph2 - c.ph1) / (c.mv2 - c.mv1);
  return isfinite(ph) && ph >= 0 && ph <= 14;
}
}
