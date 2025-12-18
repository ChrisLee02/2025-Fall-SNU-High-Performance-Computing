#include "model_loader.h"
#include <stdexcept>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <mpi.h>

ModelLoader::ModelLoader(const std::string& model_file) : model_file_(model_file) {
    load_index();
}

ModelLoader::~ModelLoader() {}

void ModelLoader::load_index() {
    int mpi_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    std::ifstream file(model_file_, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open model file: " + model_file_);
    }
    
    // Read number of tensors
    uint32_t num_tensors;
    file.read(reinterpret_cast<char*>(&num_tensors), sizeof(uint32_t));
    if (mpi_rank == 0) {
        std::cout << "Loading model index from " << model_file_ << std::endl;
        std::cout << "  Number of tensors: " << num_tensors << std::endl;
    }
    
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
    if (mpi_rank == 0) {
        std::cout << "  Index loaded successfully" << std::endl;
    }
}

Tensor ModelLoader::load_tensor(const std::string& name, int device_id) {
    auto it = index_.find(name);
    if (it == index_.end()) {
        throw std::runtime_error("Tensor not found: " + name);
    }
    
    const TensorInfo& info = it->second;
    
    // Create tensor with shape
    Tensor tensor(info.shape, device_id);
    
    // Open file and seek to tensor data
    std::ifstream file(model_file_, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open model file: " + model_file_);
    }
    
    file.seekg(info.offset);

    float* host_buf = nullptr;
    CHECK_CUDA(cudaMallocHost(&host_buf, info.size));
    file.read(reinterpret_cast<char*>(host_buf), info.size);
    file.close();

    size_t numel = tensor.size();
    
    copy_fp32_to_device_half(host_buf, numel, tensor.data(), device_id);
    CHECK_CUDA(cudaFreeHost(host_buf));
    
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

float* ModelLoader::load_tensor_fp32_device(const std::string& name, int device_id) {
    auto it = index_.find(name);
    if (it == index_.end()) {
        throw std::runtime_error("Tensor not found: " + name);
    }
    const TensorInfo& info = it->second;

    std::ifstream file(model_file_, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open model file: " + model_file_);
    }
    file.seekg(info.offset);

    float* host_buf = nullptr;
    CHECK_CUDA(cudaMallocHost(&host_buf, info.size));
    file.read(reinterpret_cast<char*>(host_buf), info.size);
    file.close();

    float* dev = nullptr;
    CHECK_CUDA(cudaSetDevice(device_id));
    CHECK_CUDA(cudaMalloc(&dev, info.size));
    CHECK_CUDA(cudaMemcpyAsync(dev, host_buf, info.size, cudaMemcpyHostToDevice, 0));
    CHECK_CUDA(cudaStreamSynchronize(0));
    CHECK_CUDA(cudaFreeHost(host_buf));
    return dev;
}
