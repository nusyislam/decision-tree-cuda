CXX      ?= g++
WARN     := -std=c++17 -Wall -Wextra -Wpedantic -Wshadow
SRCS     := $(wildcard src/*.cpp)
HDRS     := $(wildcard src/*.h)

.PHONY: all test clean

all: dtree dtree_debug

dtree: $(SRCS) $(HDRS)
	$(CXX) $(WARN) -O2 -o $@ $(SRCS)

# -fno-sanitize-recover makes any UBSan report abort with a non-zero exit code,
# so `make test` fails loudly instead of just printing a warning.
dtree_debug: $(SRCS) $(HDRS)
	$(CXX) $(WARN) -g -O0 -fno-omit-frame-pointer -fsanitize=address,undefined \
	    -fno-sanitize-recover=undefined -o $@ $(SRCS)

test: dtree dtree_debug
	bash tests/test_textbook.sh ./dtree
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1 \
	    bash tests/test_textbook.sh ./dtree_debug

clean:
	rm -f dtree dtree_debug
