CC     = nvcc
# sm_86 = Ampere GA10x (RTX 3060 Ti, RTX A2000)
FLAGS  = -O3 -arch=sm_86
TARGET = launch.out
SRC    = main.cu
DEPS   = ../bench.cuh

.PHONY: all run clean

all: $(TARGET)

# the shared header is a dependency so editing it triggers a rebuild
$(TARGET): $(SRC) $(DEPS)
	$(CC) $(FLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f *.out
