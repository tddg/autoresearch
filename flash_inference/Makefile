CC = clang
CFLAGS = -O2 -fobjc-arc -Wall -Wno-unused-variable -DACCELERATE_NEW_LAPACK
FRAMEWORKS = -framework Foundation -framework Accelerate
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
