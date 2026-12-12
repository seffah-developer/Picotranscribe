// INA219 current/power monitor on the OLED's I2C bus (read from core 1, which owns that bus).
#pragma once
#include <stdbool.h>

bool ina219_init(void);                               // true if the chip answered and was configured
bool ina219_read(float *bus_v, float *current_ma);    // one reading (averaged in hardware)
