// PicoTranscribe — build-time configuration.
// Change pins here to match your breadboard wiring.
#pragma once

// ---------------- Audio framing ----------------
#define SAMPLE_RATE_HZ      16000
#define HOP_SAMPLES         160     // 10 ms hop  -> 100 frames/s
#define WINDOW_SAMPLES      512     // 32 ms analysis window

// Pitch search range (E2 = 82.4 Hz ... C7 = 2093 Hz, with margin)
#define F0_MIN_HZ           70.0f
#define F0_MAX_HZ           2200.0f

// YIN parameters
#define YIN_THRESHOLD       0.15f   // absolute threshold on the CMND function
#define ENERGY_GATE_DBFS    (-60.0f) // frames quieter than this skip pitch estimation (cheap gate).
                                     // INMP441: 94 dB SPL = -26 dBFS, so -60 dBFS ~ 60 dB SPL.

// ---------------- INMP441 I2S microphone ----------------
// BCLK and WS MUST be consecutive GPIOs (PIO side-set). Tie the mic's L/R pin to GND.
#define MIC_PIN_BCLK        10      // INMP441 SCK
#define MIC_PIN_WS          11      // INMP441 WS   (= MIC_PIN_BCLK + 1)
#define MIC_PIN_SD          12      // INMP441 SD
#define MIC_STREAM_GAIN_DB  24      // digital gain applied only to the int16 USB stream (6 dB steps)

// ---------------- SSD1306 OLED (I2C) ----------------
#define OLED_I2C            i2c0
#define OLED_PIN_SDA        4
#define OLED_PIN_SCL        5
#define OLED_I2C_ADDR       0x3C    // tried first; 0x3D is tried automatically
#define OLED_I2C_HZ         400000
#define OLED_SH1106         0       // set 1 if your module uses the SH1106 chip (common on 1.3" boards)
#define OLED_COL_OFFSET     0       // 0 for SSD1306, 2 for SH1106

// ---------------- MCP48x2 dual SPI DAC -> speaker/amp ----------------
#define DAC_SPI             spi0
#define DAC_PIN_SCK         18
#define DAC_PIN_MOSI        19
#define DAC_PIN_CS          17
#define DAC_PIN_LDAC        20      // or tie LDAC to GND and set to -1
#define DAC_BITS            12      // 12 for MCP4822/MCP48x2-12bit, 10 for MCP4812, 8 for MCP4802
#define DAC_SPI_HZ          10000000
// INA219 power monitor (optional) on the OLED's I2C bus
#define INA219_ADDR         0x40
#define INA219_SHUNT_OHMS   0.1f    // R100 on the usual breakout
#define INA219_PERIOD_MS    10

#define TONE_AMPLITUDE      0.45f   // fraction of full scale

// ---------------- Scope / logic-analyser test pins ----------------
#define PIN_BUSY            14      // high while a frame is being processed (compute latency)
#define PIN_NOTE            15      // high while a voiced note is detected
#define PIN_TONE_SYNC       16      // goes high when the DAC tone starts (end-to-end latency)
