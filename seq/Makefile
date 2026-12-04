CXX    = g++
CXXFLAGS = -Wall -Wextra -O2 -x c++
TARGET = scan.out
SRC    = main.c
DEPS   = ../bench.cuh

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC) $(DEPS)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f *.out
