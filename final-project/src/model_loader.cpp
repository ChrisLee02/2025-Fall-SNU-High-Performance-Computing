#include "model_loader.h"
#include <stdexcept>
#include <iostream>
#include <vector>
#include <cuda_runtime.h> // cudaMemcpy 사용을 위해 필요

// CHECK_CUDA 매크로 정의 (tensor.h에 있지만 여기서도 쓰려면 필요, 혹은 tensor.h include로 해결)
#ifndef CHECK_CUDA
#define CHECK_CUDA(call)                                                 \
  do {                                                                   \
    cudaError_t status_ = call;                                          \
    if (status_ != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error (%s:%d): %s:%s\n", __FILE__, __LINE__, \
              cudaGetErrorName(status_), cudaGetErrorString(status_));   \
      exit(EXIT_FAILURE);                                                \
    }                                                                    \
  } while (0)
#endif

ModelLoader::ModelLoader(const std::string& model_file) : model_file_(model_file) {
    load_index();
}

ModelLoader::~ModelLoader() {}

void ModelLoader::load_index() {
    std::ifstream file(model_file_, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open model file: " + model_file_);
    }
    
    // Read number of tensors
    uint32_t num_tensors;
    file.read(reinterpret_cast<char*>(&num_tensors), sizeof(uint32_t));
    
    std::cout << "Loading model index from " << model_file_ << std::endl;
    std::cout << "  Number of tensors: " << num_tensors << std::endl;
    
    // Read index for each tensor
    for (uint32_t i = 0; i < num_tensors; i++) {
        TensorInfo info;
        
        // Read name length and name
        uint32_t name_len;
        file.read(reinterpret_cast<char*>(&name_len), sizeof(uint32_t));
        std::vector<char> name_buf(name_len);
        file.read(name_buf.data(), name_len);
        info.name = std::string(name_buf.begin(), name_buf.end());
        
        // Read number of dimensions
        uint32_t ndim;
        file.read(reinterpret_cast<char*>(&ndim), sizeof(uint32_t));
        
        // Read shape
        info.shape.resize(ndim);
        for (uint32_t j = 0; j < ndim; j++) {
            uint32_t dim;
            file.read(reinterpret_cast<char*>(&dim), sizeof(uint32_t));
            info.shape[j] = dim;
        }
        
        // Read offset and size
        file.read(reinterpret_cast<char*>(&info.offset), sizeof(uint64_t));
        file.read(reinterpret_cast<char*>(&info.size), sizeof(uint64_t));
        
        index_[info.name] = info;
    }
    
    file.close();
    std::cout << "  Index loaded successfully" << std::endl;
}

Tensor ModelLoader::load_tensor(const std::string& name) {
    auto it = index_.find(name);
    if (it == index_.end()) {
        throw std::runtime_error("Tensor not found: " + name);
    }
    
    const TensorInfo& info = it->second;
    
    // 1. Host 임시 버퍼 생성 (CPU 메모리)
    // info.size는 바이트 단위입니다. float 개수는 info.size / sizeof(float)
    std::vector<char> host_buffer(info.size);
    
    // 2. 파일 열어서 Host 버퍼에 읽기
    std::ifstream file(model_file_, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open model file: " + model_file_);
    }
    
    file.seekg(info.offset);
    file.read(host_buffer.data(), info.size);
    file.close();
    
    // 3. Tensor 생성 (이때 내부적으로 cudaMalloc 호출됨)
    Tensor tensor(info.shape);
    
    // 4. Host -> Device 복사
    // Tensor 생성자에서 cudaMalloc을 했으므로 tensor.data()는 GPU 포인터입니다.
    CHECK_CUDA(cudaMemcpy(tensor.data(), host_buffer.data(), info.size, cudaMemcpyHostToDevice));
    
    return tensor;
}

bool ModelLoader::has_tensor(const std::string& name) const {
    return index_.find(name) != index_.end();
}

std::vector<size_t> ModelLoader::get_shape(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) {
        throw std::runtime_error("Tensor not found: " + name);
    }
    return it->second.shape;
}