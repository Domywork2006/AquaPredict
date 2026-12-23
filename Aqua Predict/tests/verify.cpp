#include "Model5.h"
#include <iostream>
#include <iomanip>
#include <string>

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  std::string mode = argv[1];
  std::cout << std::setprecision(17);
  if (mode == "stream" || mode == "stream-study") {
    aquapredict::Model5 model(mode == "stream-study");
    double ph, temp;
    uint64_t seconds;
    unsigned day;
    while (std::cin >> ph >> temp >> seconds >> day) {
      aquapredict::Estimate result;
      if (!model.predict(ph, temp, seconds, day, result)) return 2;
      std::cout << result.do_mg_l << " " << result.history_used << " "
                << result.outside_training_range << "\n";
    }
  } else {
    int count = mode == "study" ? 12 : (mode == "history" ? 10 : 4);
    double x[12];
    while (std::cin >> x[0]) {
      for (int i = 1; i < count; ++i) if (!(std::cin >> x[i])) return 3;
      double value = count == 12 ? aquapredict::detail::study(x)
                   : count == 10 ? aquapredict::detail::history(x)
                                 : aquapredict::detail::current(x);
      std::cout << value << "\n";
    }
  }
}
