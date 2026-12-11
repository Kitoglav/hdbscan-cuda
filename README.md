# Кластеризация изображений HDBSCAN

## Требования

- Windows или Linux, видеокарта NVIDIA и совместимый драйвер.
- CUDA Toolkit 12.0 или новее с CUB и libcu++, совместимый компилятор C++17, CMake 3.24 или новее и Ninja.

## Сборка и запуск

В Windows выполняйте команды в x64 Native Tools Command Prompt, в Linux используйте обычный терминал.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --parallel
```

### Windows

```bat
build\image-hdbscan.exe --input image.png --output-csv labels.csv --output-png clusters.png
```

### Linux

```sh
./build/image-hdbscan --input image.png --output-csv labels.csv --output-png clusters.png
```
