# Vendored libraries

## pico-tflmicro

TensorFlow Lite Micro port for Raspberry Pi Pico boards, copied from
https://github.com/raspberrypi/pico-tflmicro at commit dfea53b (Apache-2.0; the CMSIS-NN,
flatbuffers, gemmlowp and ruy licences are in src/third_party/).

Changes made for PicoTranscribe:

- Only src/ is included; the build target comes from ../cmake/pico_tflmicro.cmake (tests and examples removed).
- src/third_party/cmsis_nn/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c: TF_LITE_PICO_MULTICORE
  is disabled. That option resets core 1 and borrows it for matrix maths, but core 1 runs the OLED
  display in this project.
