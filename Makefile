# Makefile for Vulkan Matrix Multiplication

CXX = g++
CXXFLAGS = -std=c++17 -O2 -Wall
LDFLAGS = -lvulkan

GLSLC = glslangValidator

TARGET = matmul
SHADER = matmul.comp
SHADER_SPV = matmul.spv
SOURCE = main.cpp

.PHONY: all clean run

all: $(TARGET)

$(SHADER_SPV): $(SHADER)
	$(GLSLC) -V -o $@ $<

$(TARGET): $(SOURCE) $(SHADER_SPV)
	$(CXX) $(CXXFLAGS) -o $@ $(SOURCE) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(SHADER_SPV)
