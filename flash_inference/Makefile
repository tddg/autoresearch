CC = clang
CFLAGS = -O3 -flto -fobjc-arc -Wall -Wno-unused-variable -DACCELERATE_NEW_LAPACK -mcpu=apple-m1
FRAMEWORKS = -framework Foundation -framework Accelerate -framework Metal
LDFLAGS = $(FRAMEWORKS) -lm

.PHONY: all clean run chat

all: flash_infer

flash_infer: infer.m
	$(CC) $(CFLAGS) infer.m -o flash_infer $(LDFLAGS)

flash_chat: chat.m infer.m
	$(CC) $(CFLAGS) -DCHAT_MODE chat.m -o flash_chat $(LDFLAGS)

chat: flash_chat
	./flash_chat

run: flash_infer
	./flash_infer

clean:
	rm -f flash_infer flash_chat
