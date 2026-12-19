CXX ?= g++
FLAGS = -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra

.PHONY: test bench report clean

test:
	$(CXX) $(FLAGS) -o test_engine test_all.cpp
	./test_engine

bench:
	$(CXX) $(FLAGS) -o bench_engine bench.cpp
	./bench_engine

# One command: tests + benchmark, writes the real numbers into README.md and RESULTS.md
report:
	python3 report.py

clean:
	rm -f test_engine bench_engine .build_*
