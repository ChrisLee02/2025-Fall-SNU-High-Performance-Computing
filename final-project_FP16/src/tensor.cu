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

__global__ void fill_kernel(float* data, float value, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) data[idx] = value;
}

__global__ void float_to_half_kernel(const float* src, half* dst, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(src[idx]);
    }
}

__global__ void half_to_float_kernel(const half* src, float* dst, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __half2float(src[idx]);
    }
}

} // namespace

// Tensor constructors and destructors
Tensor::Tensor() : size_(0), data_(nullptr), owns_data_(false), dtype_(DType::kFloat32), device_id_(0) {}

Tensor::Tensor(const std::vector<size_t>& shape, int device_id, DType dtype) 
    : shape_(shape), size_(0), data_(nullptr), owns_data_(true), dtype_(dtype), device_id_(device_id) {
    size_ = compute_size();
    allocate();
}

Tensor::Tensor(const std::vector<size_t>& shape, void* data, bool copy, int device_id, DType dtype)
    : shape_(shape), size_(0), data_(nullptr), owns_data_(copy), dtype_(dtype), device_id_(device_id) {
    size_ = compute_size();
    if (copy) {
        allocate();
        cudaStream_t stream = 0;
        CHECK_CUDA(cudaSetDevice(device_id_));
        CHECK_CUDA(cudaMemcpyAsync(data_, data, nbytes(),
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
    : shape_(other.shape_), size_(other.size_), owns_data_(true), dtype_(other.dtype_), device_id_(other.device_id_) {
    if (other.size_ > 0) {
        allocate();
        CHECK_CUDA(cudaSetDevice(device_id_));
        CHECK_CUDA(cudaMemcpyAsync(data_, other.data_, nbytes(),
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
        dtype_ = other.dtype_;
        device_id_ = other.device_id_;
        if (other.size_ > 0) {
            allocate();
            CHECK_CUDA(cudaSetDevice(device_id_));
            CHECK_CUDA(cudaMemcpyAsync(data_, other.data_, nbytes(),
                                       cudaMemcpyDeviceToDevice, 0));
            CHECK_CUDA(cudaStreamSynchronize(0));
        }
    }
    return *this;
}

// Move constructor
Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)), size_(other.size_),
      data_(other.data_), owns_data_(other.owns_data_), dtype_(other.dtype_), device_id_(other.device_id_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.owns_data_ = false;
    other.dtype_ = DType::kFloat32;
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
        dtype_ = other.dtype_;
        device_id_ = other.device_id_;
        
        other.data_ = nullptr;
        other.size_ = 0;
        other.owns_data_ = false;
        other.dtype_ = DType::kFloat32;
        other.device_id_ = 0;
    }
    return *this;
}

void Tensor::allocate() {
    if (size_ > 0) {
        CHECK_CUDA(cudaSetDevice(device_id_));
        CHECK_CUDA(cudaMalloc(&data_, nbytes()));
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

size_t Tensor::element_size() const {
    switch (dtype_) {
        case DType::kFloat32: return sizeof(float);
        case DType::kFloat16: return sizeof(half);
        default: throw std::runtime_error("Unsupported dtype");
    }
}

size_t Tensor::compute_stride(int dim) const {
    size_t stride = 1;
    for (size_t i = dim + 1; i < shape_.size(); i++) {
        stride *= shape_[i];
    }
    return stride;
}

void Tensor::ensure_dtype(DType expected) const {
    if (dtype_ != expected) {
        throw std::runtime_error("Tensor dtype mismatch");
    }
}

// Element access
float& Tensor::at(size_t i) {
    ensure_dtype(DType::kFloat32);
    return static_cast<float*>(data_)[i];
}

float& Tensor::at(size_t i, size_t j) {
    ensure_dtype(DType::kFloat32);
    return static_cast<float*>(data_)[i * shape_[1] + j];
}

float& Tensor::at(size_t i, size_t j, size_t k) {
    ensure_dtype(DType::kFloat32);
    return static_cast<float*>(data_)[(i * shape_[1] + j) * shape_[2] + k];
}

float& Tensor::at(size_t i, size_t j, size_t k, size_t l) {
    ensure_dtype(DType::kFloat32);
    return static_cast<float*>(data_)[((i * shape_[1] + j) * shape_[2] + k) * shape_[3] + l];
}

const float& Tensor::at(size_t i) const {
    ensure_dtype(DType::kFloat32);
    return static_cast<const float*>(data_)[i];
}

const float& Tensor::at(size_t i, size_t j) const {
    ensure_dtype(DType::kFloat32);
    return static_cast<const float*>(data_)[i * shape_[1] + j];
}

const float& Tensor::at(size_t i, size_t j, size_t k) const {
    ensure_dtype(DType::kFloat32);
    return static_cast<const float*>(data_)[(i * shape_[1] + j) * shape_[2] + k];
}

const float& Tensor::at(size_t i, size_t j, size_t k, size_t l) const {
    ensure_dtype(DType::kFloat32);
    return static_cast<const float*>(data_)[((i * shape_[1] + j) * shape_[2] + k) * shape_[3] + l];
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
    Tensor result(new_shape, data_, false, device_id_, dtype_);  // false means don't copy data
    return result;
}

// IO operations
Tensor Tensor::load_from_file(const std::string& filename, int device_id, ModelLoader* loader, DType dtype) {
    // If a specific loader is provided, use it
    if (loader) {
        return loader->load_tensor(filename, device_id, dtype);
    }
    
    // Otherwise, if global model loader is available, use it
    if (g_model_loader) {
        // The filename is the tensor name (e.g., "embed_tokens.weight")
        // No need to strip anything if properly passed
        return g_model_loader->load_tensor(filename, device_id, dtype);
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
    Tensor tensor(shape, device_id, dtype);
    
    // Read data (always FP32 on disk)
    std::vector<float> host_buf(tensor.size());
    file.read(reinterpret_cast<char*>(host_buf.data()), tensor.size() * sizeof(float));
    CHECK_CUDA(cudaSetDevice(device_id));
    if (dtype == DType::kFloat32) {
        CHECK_CUDA(cudaMemcpyAsync(tensor.data(), host_buf.data(),
                                   tensor.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, 0));
        CHECK_CUDA(cudaStreamSynchronize(0));
    } else {
        float* tmp_fp32 = nullptr;
        CHECK_CUDA(cudaMalloc(&tmp_fp32, tensor.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpyAsync(tmp_fp32, host_buf.data(),
                                   tensor.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, 0));
        convert_fp32_to_fp16_device(tmp_fp32, tensor.data_half(), tensor.size(), device_id, 0);
        CHECK_CUDA(cudaStreamSynchronize(0));
        CHECK_CUDA(cudaFree(tmp_fp32));
    }
    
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
    
    // Write data (always as FP32)
    std::vector<float> host_buf(size_);
    CHECK_CUDA(cudaSetDevice(device_id_));
    if (dtype_ == DType::kFloat32) {
        CHECK_CUDA(cudaMemcpyAsync(host_buf.data(), data_, size_ * sizeof(float),
                                   cudaMemcpyDeviceToHost, 0));
    } else {
        float* tmp_fp32 = nullptr;
        CHECK_CUDA(cudaMalloc(&tmp_fp32, size_ * sizeof(float)));
        convert_fp16_to_fp32_device(static_cast<const half*>(data_), tmp_fp32, size_, device_id_, 0);
        CHECK_CUDA(cudaMemcpyAsync(host_buf.data(), tmp_fp32, size_ * sizeof(float),
                                   cudaMemcpyDeviceToHost, 0));
        CHECK_CUDA(cudaFree(tmp_fp32));
    }
    CHECK_CUDA(cudaStreamSynchronize(0));
    file.write(reinterpret_cast<const char*>(host_buf.data()), size_ * sizeof(float));
    
    file.close();
}

// Tensor operations
Tensor Tensor::copy() const {
    return Tensor(shape_, data_, true, device_id_, dtype_);
}

void Tensor::fill(float value) {
    ensure_dtype(DType::kFloat32);
    if (size_ == 0) return;
    CHECK_CUDA(cudaSetDevice(device_id_));
    const int threads = 256;
    int blocks = (size_ + threads - 1) / threads;
    fill_kernel<<<blocks, threads>>>(static_cast<float*>(data_), value, size_);
    CHECK_CUDA(cudaGetLastError());
}

void Tensor::zero() {
    if (data_ != nullptr && size_ > 0) {
        CHECK_CUDA(cudaSetDevice(device_id_));
        CHECK_CUDA(cudaMemset(data_, 0, nbytes()));
    }
}

void Tensor::ones() {
    ensure_dtype(DType::kFloat32);
    if (data_ != nullptr && size_ > 0) {
        CHECK_CUDA(cudaSetDevice(device_id_));
        const int threads = 256;
        int blocks = (size_ + threads - 1) / threads;
        fill_kernel<<<blocks, threads>>>(static_cast<float*>(data_), 1.0f, size_);
        CHECK_CUDA(cudaGetLastError());
    }
}

Tensor Tensor::to(int new_device_id, cudaStream_t stream) const {
    Tensor result(shape_, new_device_id, dtype_);
    tensor_copy_peer(result, *this, stream);
    return result;
}

Tensor Tensor::to_dtype(DType target_dtype, cudaStream_t stream) const {
    if (target_dtype == dtype_) {
        return Tensor(*this);
    }
    Tensor result(shape_, device_id_, target_dtype);
    CHECK_CUDA(cudaSetDevice(device_id_));
    if (dtype_ == DType::kFloat32 && target_dtype == DType::kFloat16) {
        convert_fp32_to_fp16_device(static_cast<const float*>(data_), result.data_half(), size_, device_id_, stream);
    } else if (dtype_ == DType::kFloat16 && target_dtype == DType::kFloat32) {
        convert_fp16_to_fp32_device(static_cast<const half*>(data_), result.data(), size_, device_id_, stream);
    } else {
        throw std::runtime_error("Unsupported dtype conversion");
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return result;
}

void tensor_copy_peer(Tensor& dst, const Tensor& src, cudaStream_t stream) {
    if (dst.size() != src.size()) {
        throw std::runtime_error("tensor_copy_peer size mismatch");
    }
    if (dst.dtype() != src.dtype()) {
        throw std::runtime_error("tensor_copy_peer dtype mismatch");
    }
    const void* src_ptr = (src.dtype() == DType::kFloat32)
                              ? static_cast<const void*>(src.data())
                              : static_cast<const void*>(src.data_half());
    void* dst_ptr = (dst.dtype() == DType::kFloat32)
                        ? static_cast<void*>(dst.data())
                        : static_cast<void*>(dst.data_half());
    CHECK_CUDA(cudaSetDevice(dst.device_id()));
    CHECK_CUDA(cudaMemcpyPeerAsync(dst_ptr, dst.device_id(),
                                   src_ptr, src.device_id(),
                                   dst.nbytes(), stream));
}

// Data accessors with dtype checks
float* Tensor::data() {
    ensure_dtype(DType::kFloat32);
    return static_cast<float*>(data_);
}

const float* Tensor::data() const {
    ensure_dtype(DType::kFloat32);
    return static_cast<const float*>(data_);
}

half* Tensor::data_half() {
    ensure_dtype(DType::kFloat16);
    return static_cast<half*>(data_);
}

const half* Tensor::data_half() const {
    ensure_dtype(DType::kFloat16);
    return static_cast<const half*>(data_);
}

float& Tensor::operator[](size_t idx) {
    ensure_dtype(DType::kFloat32);
    return static_cast<float*>(data_)[idx];
}

const float& Tensor::operator[](size_t idx) const {
    ensure_dtype(DType::kFloat32);
    return static_cast<const float*>(data_)[idx];
}

// Conversion helper implementations
void convert_fp32_to_fp16_device(const float* src, half* dst, size_t n,
                                 int device_id, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id));
    const int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    float_to_half_kernel<<<blocks, threads, 0, stream>>>(src, dst, n);
    CHECK_CUDA(cudaGetLastError());
}

void convert_fp16_to_fp32_device(const half* src, float* dst, size_t n,
                                 int device_id, cudaStream_t stream) {
    CHECK_CUDA(cudaSetDevice(device_id));
    const int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    half_to_float_kernel<<<blocks, threads, 0, stream>>>(src, dst, n);
    CHECK_CUDA(cudaGetLastError());
}
