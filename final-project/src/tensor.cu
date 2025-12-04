#include "tensor.h"
#include <cstring>
#include <stdexcept>
#include <fstream>
#include <iostream>
#include <numeric>
#include "model_loader.h"

extern std::unique_ptr<ModelLoader> g_model_loader;

Tensor::Tensor() : size_(0), data_(nullptr), owns_data_(false) {}

Tensor::Tensor(const std::vector<size_t>& shape) 
    : shape_(shape), owns_data_(true) {
    size_ = compute_size();
    allocate();
}

Tensor::Tensor(const std::vector<size_t>& shape, float* data, bool copy)
    : shape_(shape), owns_data_(copy) {
    size_ = compute_size();
    if (copy) {
        allocate();
        CHECK_CUDA(cudaMemcpy(data_, data, size_ * sizeof(float), cudaMemcpyDeviceToDevice));
    } else {
        data_ = data;
    }
}

Tensor::~Tensor() {
    deallocate();
}

Tensor::Tensor(const Tensor& other)
    : shape_(other.shape_), size_(other.size_), owns_data_(true) {
    if (other.size_ > 0) {
        allocate();
        CHECK_CUDA(cudaMemcpy(data_, other.data_, size_ * sizeof(float), cudaMemcpyDeviceToDevice));
    }
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        deallocate();
        shape_ = other.shape_;
        size_ = other.size_;
        owns_data_ = true;
        if (other.size_ > 0) {
            allocate();
            CHECK_CUDA(cudaMemcpy(data_, other.data_, size_ * sizeof(float), cudaMemcpyDeviceToDevice));
        }
    }
    return *this;
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)), size_(other.size_),
      data_(other.data_), owns_data_(other.owns_data_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.owns_data_ = false;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        deallocate();
        shape_ = std::move(other.shape_);
        size_ = other.size_;
        data_ = other.data_;
        owns_data_ = other.owns_data_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.owns_data_ = false;
    }
    return *this;
}

void Tensor::allocate() {
    if (size_ > 0) {
        CHECK_CUDA(cudaMalloc(&data_, size_ * sizeof(float)));
    }
}

void Tensor::deallocate() {
    if (owns_data_ && data_ != nullptr) {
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
    if (dim < 0 || static_cast<size_t>(dim) >= shape_.size()) throw std::out_of_range("Dimension out of range");
    return shape_[dim];
}

void Tensor::reshape(const std::vector<size_t>& new_shape) {
    size_t new_size = std::accumulate(new_shape.begin(), new_shape.end(), 1ULL, std::multiplies<size_t>());
    if (new_size != size_) throw std::invalid_argument("Reshape size mismatch");
    shape_ = new_shape;
}

Tensor Tensor::view(const std::vector<size_t>& new_shape) const {
    size_t new_size = std::accumulate(new_shape.begin(), new_shape.end(), 1ULL, std::multiplies<size_t>());
    if (new_size != size_) throw std::invalid_argument("View size mismatch");
    return Tensor(new_shape, data_, false);
}

Tensor Tensor::load_from_file(const std::string& filename, ModelLoader* loader) {
    if (g_model_loader) return g_model_loader->load_tensor(filename);

    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("Cannot open " + filename);
    
    uint32_t ndim;
    file.read(reinterpret_cast<char*>(&ndim), sizeof(uint32_t));
    std::vector<size_t> shape(ndim);
    for (uint32_t i = 0; i < ndim; i++) {
        uint32_t dim;
        file.read(reinterpret_cast<char*>(&dim), sizeof(uint32_t));
        shape[i] = dim;
    }
    
    size_t total_elements = std::accumulate(shape.begin(), shape.end(), 1ULL, std::multiplies<size_t>());
    std::vector<float> host_buffer(total_elements);
    file.read(reinterpret_cast<char*>(host_buffer.data()), total_elements * sizeof(float));
    file.close();

    Tensor tensor(shape); // Device allocation
    CHECK_CUDA(cudaMemcpy(tensor.data(), host_buffer.data(), total_elements * sizeof(float), cudaMemcpyHostToDevice));
    return tensor;
}

void Tensor::to_host(std::vector<float>& buffer) const {
    buffer.resize(size_);
    CHECK_CUDA(cudaMemcpy(buffer.data(), data_, size_ * sizeof(float), cudaMemcpyDeviceToHost));
}

void Tensor::from_host(const std::vector<float>& buffer) {
    if (buffer.size() != size_) throw std::invalid_argument("Size mismatch");
    CHECK_CUDA(cudaMemcpy(data_, buffer.data(), size_ * sizeof(float), cudaMemcpyHostToDevice));
}

void Tensor::zero() {
    if (size_ > 0 && data_) {
        CHECK_CUDA(cudaMemset(data_, 0, size_ * sizeof(float)));
    }
}