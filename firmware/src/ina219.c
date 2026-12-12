#include "ina219.h"
#include "config.h"
#include "hardware/i2c.h"

// Configuration register: 16 V bus range, shunt PGA /2 (+-80 mV = +-800 mA with 0.1 ohm),
// 12-bit ADCs averaging 16 samples each (8.5 ms per conversion), continuous shunt + bus.
#define INA219_CONFIG 0x0E67

static bool wr16(uint8_t reg, uint16_t v) {
    uint8_t b[3] = {reg, (uint8_t)(v >> 8), (uint8_t)v};
    return i2c_write_timeout_us(OLED_I2C, INA219_ADDR, b, 3, false, 3000) == 3;
}

static bool rd16(uint8_t reg, uint16_t *v) {
    uint8_t b[2];
    if (i2c_write_timeout_us(OLED_I2C, INA219_ADDR, &reg, 1, true, 3000) != 1) return false;
    if (i2c_read_timeout_us(OLED_I2C, INA219_ADDR, b, 2, false, 3000) != 2) return false;
    *v = (uint16_t)((b[0] << 8) | b[1]);
    return true;
}

bool ina219_init(void) { return wr16(0x00, INA219_CONFIG); }

bool ina219_read(float *bus_v, float *current_ma) {
    uint16_t s, b;
    if (!rd16(0x01, &s) || !rd16(0x02, &b)) return false;
    *current_ma = (float)(int16_t)s * 0.01f / INA219_SHUNT_OHMS;   // shunt LSB = 10 uV
    *bus_v = (float)(b >> 3) * 0.004f;                              // bus LSB = 4 mV
    return true;
}
