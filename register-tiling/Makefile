CC     = nvcc
# sm_86 = Ampere GA10x (RTX 3060 Ti, RTX A2000); -lineinfo lets ncu map metrics to source lines
FLAGS  = -O3 -arch=sm_86 -lineinfo
# extra nvcc flags, e.g. make EXTRA=-DCOARSE_FACTOR=16 TARGET=scan-cf16.out
# (tile_sweep.py --kernel register-tiling builds each tile size this way)
EXTRA ?=
TARGET = scan.out
SRC    = main.cu
DEPS   = ../bench.cuh ../common.cuh
N     ?= 2^24

.PHONY: all run clean

all: $(TARGET)

# the shared headers are dependencies so editing them triggers a rebuild
$(TARGET): $(SRC) $(DEPS)
	$(CC) $(FLAGS) $(EXTRA) $(SRC) -o $(TARGET)

# make run            -> N = 2^24
# make run N=2^20     -> any size
run: $(TARGET)
	./$(TARGET) $(N)

clean:
	rm -f *.out
