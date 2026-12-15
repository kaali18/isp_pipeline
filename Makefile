CC       ?= gcc
AARCH64_CC ?= aarch64-linux-gnu-gcc
CFLAGS   := -std=c99 -O2 -Wall -Wextra -Werror
NEON_FLAGS := -mcpu=cortex-a35 -DUSE_NEON

.PHONY: all test-scalar neon clean

all: test_scalar test_neon_aarch64

test_scalar: test_neon.c isp_scalar.c isp_neon.h isp_fmt.h test_data.h
	$(CC) $(CFLAGS) test_neon.c isp_scalar.c -o $@

test_neon_aarch64: test_neon.c isp_scalar.c isp_neon.c isp_neon.h isp_fmt.h test_data.h
	$(AARCH64_CC) $(CFLAGS) $(NEON_FLAGS) test_neon.c isp_scalar.c isp_neon.c -o $@

test-scalar: test_scalar
	./test_scalar

neon: test_neon_aarch64

clean:
	rm -f test_scalar test_neon_aarch64
