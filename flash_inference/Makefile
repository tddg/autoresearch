CC = clang
CFLAGS = -O2 -fobjc-arc -Wall -Wno-unused-variable
FRAMEWORKS = -framework Metal -framework Foundation -framework CoreGraphics
LDFLAGS = $(FRAMEWORKS) -lm

TARGET = flash_infer
SRC = infer.m

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC) shaders.metal
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
