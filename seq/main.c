#include <stdio.h>
#include <stdlib.h>
#include "../bench.cuh"

// NOTE: we can use any bianary operator
enum BINOP { ADD, SUB, MUL, DIV };

float binop(float a, float b, enum BINOP op) {
  switch (op) {
  case ADD:
    return a + b;
  case SUB:
    return a - b;
  case MUL:
    return a * b;
  case DIV:
    return a / b;
  }
  return a + b;
}

void scan(float *dst, const float *src, int N, enum BINOP op) {
  if (N <= 0 || !dst || !src)
    return;

  dst[0] = src[0];

  for (int i = 1; i < N; ++i) {
    dst[i] = binop(src[i], dst[i - 1], op);
  }
}

int main(int argc, char **argv) {
  float *src, *dst;
  size_t numElements = bench::arg_n(argc, argv, 10);
  size_t numBytes = sizeof(float) * numElements;

  src = (float *)malloc(numBytes);
  dst = (float *)malloc(numBytes);

  for (size_t i = 0; i < numElements; ++i)
    src[i] = 1.0f;

  bench::Stats s = bench::time_cpu([&] { scan(dst, src, (int)numElements, ADD); });
  bench::report("seq", "add", numElements, s,
                bench::scan_min_bytes(numElements),
                bench::scan_min_flops(numElements));

  if (numElements <= 20) {
    for (size_t i = 0; i < numElements; ++i)
      printf("dst[%zu] == %f\n", i, dst[i]);
  }

  free(src);
  free(dst);
  return EXIT_SUCCESS;
}
