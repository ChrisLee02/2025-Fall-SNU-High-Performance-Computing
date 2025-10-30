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
#### 병렬화 방식  
OpenCL API를 이용한 GPU
GPU의 work item 하나가 2x2의 C를 계산하도록 하고, work item을 work group으로 묶어 타일링하여 로컬 메모리 재활용을 극대화함.



나이브
![alt text](image-4.png)

타일링
![alt text](image-5.png)

타일링 + 마이크로 타일링
![alt text](image-6.png)
