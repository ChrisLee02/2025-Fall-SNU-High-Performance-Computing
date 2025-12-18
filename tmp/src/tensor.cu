#include "tensor.h"
#include <cstring>
#include <stdexcept>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <numeric>
#include "model_loader.h"

// Global model loader is declared in model.h
extern std::unique_ptr<ModelLoader> g_model_loader;

// Tensor class implementation - structure and data management only
// All tensor operations are implemented in layer.cu

namespace {

__global__ void fill_kernel(scalar_t* data, float value, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) data[idx] = __float2half(value);
}

__global__ void fp32_to_fp16_kernel(const float* src, scalar_t* dst, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(src[idx]);
    }
}

__global__ void fp16_to_fp32_kernel(const scalar_t* src, float* dst, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __half2float(src[idx]);
    }
}

// __global__ void copy_kernel(const float* src, float* dst, size_t n) {
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     if (idx < n) dst[idx] = src[idx];
// }

} // namespace

// Tensor constructors and destructors
Tensor::Tensor() : size_(0), data_(nullptr), owns_data_(false), device_id_(0) {}

Tensor::Tensor(const std::vector<size_t>& shape, int device_id) 
    : shape_(shape), size_(0), data_(nullptr), owns_data_(true), device_id_(device_id) {
    size_ = compute_size();
    allocate();
}

Tensor::Tensor(const std::vector<size_t>& shape, scalar_t* data, bool copy, int device_id)
    : shape_(shape), size_(0), data_(nullptr), owns_data_(copy), device_id_(device_id) {
    size_ = compute_size();
    if (copy) {
        allocate();
        cudaStream_t stream = 0;
        CHECK_CUDA(cudaSetDevice(device_id_));
        CHECK_CUDA(cudaMemcpyAsync(data_, data, size_ * sizeof(scalar_t),
                                   cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
    } else {
        data_ = data;
    }
}

Tensor::~Tensor() {
    deallocate();
}

// Copy constructor
Tensor::Tensor(const Tensor& other)
    : shape_(other.shape_), size_(other.size_), owns_data_(true), device_id_(other.device_id_) {
    if (other.size_ > 0) {
        allocate();
        CHECK_CUDA(cudaSetDevice(device_id_));
        CHECK_CUDA(cudaMemcpyAsync(data_, other.data_, size_ * sizeof(scalar_t),
                                   cudaMemcpyDeviceToDevice, 0));
        CHECK_CUDA(cudaStreamSynchronize(0));
    }
}

// Copy assignment
Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        deallocate();
        shape_ = other.shape_;
        size_ = other.size_;
        owns_data_ = true;
        device_id_ = other.device_id_;
        if (other.size_ > 0) {
            allocate();
            CHECK_CUDA(cudaSetDevice(device_id_));
            CHECK_CUDA(cudaMemcpyAsync(data_, other.data_, size_ * sizeof(scalar_t),
                                       cudaMemcpyDeviceToDevice, 0));
            CHECK_CUDA(cudaStreamSynchronize(0));
        }
    }
    return *this;
}

// Move constructor
Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)), size_(other.size_),
      data_(other.data_), owns_data_(other.owns_data_), device_id_(other.device_id_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.owns_data_ = false;
    other.device_id_ = 0;
}

// Move assignment
Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        deallocate();
        shape_ = std::move(other.shape_);
        size_ = other.size_;
        data_ = other.data_;
        owns_data_ = other.owns_data_;
        device_id_ = other.device_id_;
        
        other.data_ = nullptr;
        other.size_ = 0;
        other.owns_data_ = false;
        other.device_id_ = 0;
    }
    return *this;
}

void Tensor::allocate() {
    if (size_ > 0) {
        CHECK_CUDA(cudaSetDevice(device_id_));
        CHECK_CUDA(cudaMalloc(&data_, size_ * sizeof(scalar_t)));
    }
}

void Tensor::deallocate() {
    if (owns_data_ && data_ != nullptr) {
        CHECK_CUDA(cudaSetDevice(device_id_));
        CHECK_CUDA(cudaFree(data_));
        data_ = nullptr;
    }
}

size_t Tensor::compute_size() const {
    if (shape_.empty()) return 0;
    return std::accumulate(shape_.begin(), shape_.end(), 1ULL, std::multiplies<size_t>());
}

size_t Tensor::size(int dim) const {
    if (dim < 0) dim += shape_.size();
    if (dim < 0 || static_cast<size_t>(dim) >= shape_.size()) {
        throw std::out_of_range("Dimension out of range");
    }
    return shape_[dim];
}

size_t Tensor::compute_stride(int dim) const {
    size_t stride = 1;
    for (size_t i = dim + 1; i < shape_.size(); i++) {
        stride *= shape_[i];
    }
    return stride;
}

// Element access
scalar_t& Tensor::at(size_t i) {
    return data_[i];
}

scalar_t& Tensor::at(size_t i, size_t j) {
    return data_[i * shape_[1] + j];
}

scalar_t& Tensor::at(size_t i, size_t j, size_t k) {
    return data_[(i * shape_[1] + j) * shape_[2] + k];
}

scalar_t& Tensor::at(size_t i, size_t j, size_t k, size_t l) {
    return data_[((i * shape_[1] + j) * shape_[2] + k) * shape_[3] + l];
}

const scalar_t& Tensor::at(size_t i) const {
    return data_[i];
}

const scalar_t& Tensor::at(size_t i, size_t j) const {
    return data_[i * shape_[1] + j];
}

const scalar_t& Tensor::at(size_t i, size_t j, size_t k) const {
    return data_[(i * shape_[1] + j) * shape_[2] + k];
}

const scalar_t& Tensor::at(size_t i, size_t j, size_t k, size_t l) const {
    return data_[((i * shape_[1] + j) * shape_[2] + k) * shape_[3] + l];
}

// Reshape
void Tensor::reshape(const std::vector<size_t>& new_shape) {
    size_t new_size = std::accumulate(new_shape.begin(), new_shape.end(), 1ULL, std::multiplies<size_t>());
    if (new_size != size_) {
        throw std::invalid_argument("New shape must have same number of elements");
    }
    shape_ = new_shape;
}

Tensor Tensor::view(const std::vector<size_t>& new_shape) const {
    // Verify new shape has same number of elements
    size_t new_size = std::accumulate(new_shape.begin(), new_shape.end(), 1ULL, std::multiplies<size_t>());
    if (new_size != size_) {
        throw std::invalid_argument("New shape must have same number of elements");
    }
    
    // Create a view that shares data with this tensor (no copy)
    Tensor result(new_shape, data_, false, device_id_);  // false means don't copy data
    return result;
}

// IO operations
Tensor Tensor::load_from_file(const std::string& filename, int device_id, ModelLoader* loader) {
    // If a specific loader is provided, use it
    if (loader) {
        return loader->load_tensor(filename, device_id);
    }
    
    // Otherwise, if global model loader is available, use it
    if (g_model_loader) {
        // The filename is the tensor name (e.g., "embed_tokens.weight")
        // No need to strip anything if properly passed
        return g_model_loader->load_tensor(filename, device_id);
    }
    
    // Fallback to individual file loading (if model.bin not used)
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    // Read number of dimensions
    uint32_t ndim;
    file.read(reinterpret_cast<char*>(&ndim), sizeof(uint32_t));
    
    // Read shape
    std::vector<size_t> shape(ndim);
    for (uint32_t i = 0; i < ndim; i++) {
        uint32_t dim;
        file.read(reinterpret_cast<char*>(&dim), sizeof(uint32_t));
        shape[i] = dim;
    }
    
    // Create tensor
    Tensor tensor(shape, device_id);
    
    // Read data
    std::vector<float> host_buf(tensor.size());
    file.read(reinterpret_cast<char*>(host_buf.data()), tensor.size() * sizeof(float));
    CHECK_CUDA(cudaSetDevice(device_id));
    std::vector<scalar_t> host_half(tensor.size());
    for (size_t i = 0; i < tensor.size(); ++i) {
        host_half[i] = __float2half(host_buf[i]);
    }
    CHECK_CUDA(cudaMemcpyAsync(tensor.data(), host_half.data(),
                               tensor.size() * sizeof(scalar_t),
                               cudaMemcpyHostToDevice, 0));
    CHECK_CUDA(cudaStreamSynchronize(0));
    
    file.close();
    return tensor;
}

void Tensor::save_to_file(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    // Write number of dimensions
    uint32_t ndim = shape_.size();
    file.write(reinterpret_cast<const char*>(&ndim), sizeof(uint32_t));
    
    // Write shape
    for (size_t dim : shape_) {
        uint32_t dim32 = dim;
        file.write(reinterpret_cast<const char*>(&dim32), sizeof(uint32_t));
    }
    
    // Write data
    std::vector<scalar_t> host_buf(size_);
    CHECK_CUDA(cudaSetDevice(device_id_));
    CHECK_CUDA(cudaMemcpyAsync(host_buf.data(), data_, size_ * sizeof(scalar_t),
                               cudaMemcpyDeviceToHost, 0));
    CHECK_CUDA(cudaStreamSynchronize(0));
    std::vector<float> host_fp32(size_);
    for (size_t i = 0; i < size_; ++i) {
        host_fp32[i] = __half2float(host_buf[i]);
    }
    file.write(reinterpret_cast<const char*>(host_fp32.data()), size_ * sizeof(float));
    
    file.close();
}

// Tensor operations
Tensor Tensor::copy() const {
    return Tensor(shape_, data_, true, device_id_);
}

void Tensor::fill(float value) {
    if (size_ == 0) return;
    CHECK_CUDA(cudaSetDevice(device_id_));
    const int threads = 256;
    int blocks = (size_ + threads - 1) / threads;
    fill_kernel<<<blocks, threads>>>(data_, value, size_);
    CHECK_CUDA(cudaGetLastError());
}

void Tensor::zero() {
    if (data_ != nullptr && size_ > 0) {
        CHECK_CUDA(cudaSetDevice(device_id_));
        CHECK_CUDA(cudaMemset(data_, 0, size_ * sizeof(scalar_t)));
    }
}

void Tensor::ones() {
    if (data_ != nullptr && size_ > 0) {
        CHECK_CUDA(cudaSetDevice(device_id_));
        const int threads = 256;
        int blocks = (size_ + threads - 1) / threads;
        fill_kernel<<<blocks, threads>>>(data_, 1.0f, size_);
        CHECK_CUDA(cudaGetLastError());
    }
}

Tensor Tensor::to(int new_device_id, cudaStream_t stream) const {
    Tensor result(shape_, new_device_id);
    tensor_copy_peer(result, *this, stream);
    return result;
}

void tensor_copy_peer(Tensor& dst, const Tensor& src, cudaStream_t stream) {
    if (dst.size() != src.size()) {
        throw std::runtime_error("tensor_copy_peer size mismatch");
    }
    CHECK_CUDA(cudaSetDevice(dst.device_id()));
    CHECK_CUDA(cudaMemcpyPeerAsync(dst.data(), dst.device_id(),
                                   src.data(), src.device_id(),
                                   dst.size() * sizeof(scalar_t), stream));
}

void copy_fp32_to_device_half(const float* host_src, size_t n, scalar_t* dst_dev, int device_id) {
    if (n == 0 || dst_dev == nullptr || host_src == nullptr) return;
    CHECK_CUDA(cudaSetDevice(device_id));
    float* tmp_dev = nullptr;
    CHECK_CUDA(cudaMalloc(&tmp_dev, n * sizeof(float)));
    CHECK_CUDA(cudaMemcpyAsync(tmp_dev, host_src, n * sizeof(float),
                               cudaMemcpyHostToDevice, 0));
    const int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    fp32_to_fp16_kernel<<<blocks, threads>>>(tmp_dev, dst_dev, n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaFree(tmp_dev));
    CHECK_CUDA(cudaStreamSynchronize(0));
}

float* load_tensor_fp32_device(const std::string& name, int device_id) {
    if (g_model_loader) {
        return g_model_loader->load_tensor_fp32_device(name, device_id);
    }

    // Fallback to file-based load (same format as Tensor::load_from_file)
    std::ifstream file(name, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + name);
    }

    uint32_t ndim;
    file.read(reinterpret_cast<char*>(&ndim), sizeof(uint32_t));
    std::vector<size_t> shape(ndim);
    for (uint32_t i = 0; i < ndim; ++i) {
        uint32_t dim;
        file.read(reinterpret_cast<char*>(&dim), sizeof(uint32_t));
        shape[i] = dim;
    }
    size_t numel = std::accumulate(shape.begin(), shape.end(), 1ULL, std::multiplies<size_t>());

    std::vector<float> host(numel);
    file.read(reinterpret_cast<char*>(host.data()), numel * sizeof(float));
    file.close();

    float* dev = nullptr;
    CHECK_CUDA(cudaSetDevice(device_id));
    CHECK_CUDA(cudaMalloc(&dev, numel * sizeof(float)));
    CHECK_CUDA(cudaMemcpyAsync(dev, host.data(), numel * sizeof(float),
                               cudaMemcpyHostToDevice, 0));
    CHECK_CUDA(cudaStreamSynchronize(0));
    return dev;
}
