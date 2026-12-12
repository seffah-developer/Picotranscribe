// Minimal SSD1306 128x64 I2C driver with a frame buffer and a 5x7 font.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define OLED_W 128
#define OLED_H 64

bool oled_init(void);                       // returns false if no ACK at OLED_I2C_ADDR
void oled_clear(void);
void oled_pixel(int x, int y, bool on);
void oled_hline(int x0, int x1, int y);
// Draw text at pixel (x, y). scale = 1 (6x8 cell) or 2 (12x16 cell). Lowercase is drawn uppercase.
void oled_text(int x, int y, const char *s, int scale);
bool oled_flush(void);   // false if the panel stopped answering (caller should re-init)
int  oled_addr(void);                     // address in use (0x3C or 0x3D)
int  oled_bus_devices(const uint8_t **list); // I2C addresses that answered the last scan
