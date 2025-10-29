# HPC HW4 report 
**2021-18641 이하동**

## problem 1
(a)  
#### srun --partition=class1 --gres=gpu:4 nvidia-smi
![alt text](image.png)
class1 파티션의 노드에 GPU 4개를 할당받고, nvidia-smi 명령어를 실행하는 명령어  
nvidia-smi는 GPU 장치의 기본 정보를 보여줌 (Driver Version, CUDA Version, GPU Model, Memory Usage, Temperature 등).

#### srun --partition=class1 --gres=gpu:4 nvidia-smi -q
![alt text](image-1.png)
GPU의 모델명, 메모리 크기, 전력 제한, 클럭 속도 등 세부 정보가 길게 출력됨.

#### srun --partition=class1 --gres=gpu:4 clinfo
![alt text](image-2.png)
OpenCL 플랫폼 및 디바이스 정보를 출력함.  
Platform Vendor(NVIDIA), Device Name(GPU Model), Compute Units, Work-item dimension, Max work group size 등이 표시됨.  

(b)   
![alt text](image-3.png)
NVIDIA TITAN RTX, 4개

(c)   
24576MiB

(d)   
320.00W  
2100MHz

(e)  
Max work item dimensions                        3  
Max work item sizes                             1024x1024x64  
Max work group size                             1024  

c, d의 정보는 nvidia-smi -q로부터, e의 정보는 clinfo로부터 얻을 수 있다.

## problem 2


The NVIDIA TITAN RTX, based on the Turing architecture (Compute Capability 7.5), features a unified L1 cache and shared memory that totals 96 KB per streaming multiprocessor (SM). A developer can configure this memory allocation to prioritize either the L1 cache or shared memory, based on the specific needs of their CUDA kernel. 
Configurable shared memory and L1 cache 
For the TITAN RTX and other Turing-based GPUs, there are two possible configurations for the 96 KB L1/Shared Memory block per SM: 
64 KB shared memory / 32 KB L1 cache: This is the ideal configuration for compute kernels that need to maximize the use of fast on-chip shared memory.
32 KB shared memory / 64 KB L1 cache: This option favors kernels that rely more heavily on L1 cache for local data, such as graphics or texture-heavy applications. 
