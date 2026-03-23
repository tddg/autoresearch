CC = clang
CFLAGS = -O3 -flto -fobjc-arc -Wall -Wno-unused-variable -DACCELERATE_NEW_LAPACK -mcpu=apple-m1
FRAMEWORKS = -framework Foundation -framework Accelerate -framework Metal
LDFLAGS = $(FRAMEWORKS) -lm

TARGET = flash_infer
SRC = infer.m

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
