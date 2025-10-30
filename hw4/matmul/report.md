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
OpenCL API를 통한 GPU 이종 컴퓨팅으로 행렬곱을 계산한다.  

GPU의 work item 하나가 2x2의 THREAD_TILE의 C를 계산하도록 하고,  
work item을 work group으로 묶어 32x32의 TILE로 A, B를 fetching하여 로컬 메모리 재활용을 극대화함.  
N * M / THREAD_TILE 개의 work item, (TILE/THREAD_TILE)*(TILE/THREAD_TILE) 개의 work item per work group  

위와 같이 워크로드를 분산하여 병렬화하였다.

#### matmul.c 코드에 대한 설명

##### matmul_initialize()
- **역할**: OpenCL 실행 환경을 설정하고 GPU에서 사용할 리소스를 준비함.  
- **흐름**:  
  1. 플랫폼 및 디바이스(GPU) 탐색  
  2. 컨텍스트 및 커맨드 큐 생성  
  3. `kernel.cl`을 읽고 프로그램 빌드  
  4. 커널 객체(`sgemm`) 생성  
  5. GPU 메모리 버퍼(A, B, C) 생성  

##### matmul()
- **역할**: 실제 행렬곱 연산을 GPU에서 수행함.  
- **흐름**:  
  1. CPU → GPU로 A, B 데이터 전송  
  2. 커널 인자(A, B, C, M, N, K) 설정  
  3. 워크사이즈(gws/lws) 설정 후 커널 실행  
  4. GPU → CPU로 결과 C 행렬 복사  
  5. 모든 연산 완료 대기(`clFinish`)  

##### matmul_finalize()
- **역할**: 사용한 OpenCL 리소스를 정리하고 종료함.  
- **흐름**:  
  1. GPU 메모리 버퍼 해제  
  2. 커널, 프로그램, 커맨드 큐, 컨텍스트 순으로 해제  


#### matmul.c에서 쓰이는 OpenCL API

##### matmul_initialize()
- **clGetPlatformIDs** : 사용 가능한 OpenCL 플랫폼 ID를 얻음.  
- **clGetDeviceIDs** : 선택한 플랫폼에서 GPU 디바이스를 검색함.  
- **clCreateContext** : 특정 디바이스에서 실행될 OpenCL 컨텍스트(실행 환경)를 생성함.  
- **clCreateCommandQueue** : 커맨드 큐를 만들어 커널 실행·메모리 복사 명령을 보낼 수 있게 함.  
- **clCreateProgramWithSource** : 커널 소스 파일(`kernel.cl`)을 읽어 프로그램 객체를 생성함.  
- **clBuildProgram** : 프로그램 객체를 컴파일 및 링크하여 실행 가능한 커널 바이너리를 만듦.  
- **clCreateKernel** : 빌드된 프로그램에서 특정 커널(`sgemm`) 객체를 추출함.  
- **clCreateBuffer** : GPU 메모리 공간(버퍼)을 생성하여 A, B, C 행렬 데이터를 저장할 준비를 함.

##### matmul()
- **clEnqueueWriteBuffer** : CPU의 메모리를 GPU 버퍼로 복사함 (A, B 행렬 전송).  
- **clSetKernelArg** : 커널 함수의 인자(버퍼, 스칼라 값 등)를 설정함.  
- **clEnqueueNDRangeKernel** : 지정된 global/local 워크사이즈로 커널 실행을 요청함.  
- **clFinish** : 커맨드 큐에 쌓인 모든 명령이 완료될 때까지 대기함.  
- **clEnqueueReadBuffer** : GPU 버퍼(C)를 CPU 메모리로 복사함 (결과 읽기).

##### matmul_finalize()
- **clReleaseMemObject** : GPU 메모리 버퍼(A, B, C)를 해제함.  
- **clReleaseKernel** : 커널 객체를 해제함.  
- **clReleaseProgram** : 프로그램 객체를 해제함.  
- **clReleaseCommandQueue** : 커맨드 큐를 해제함.  
- **clReleaseContext** : OpenCL 컨텍스트를 해제함.


#### 코드 최적화 실험
##### 나이브
N*M개의 work item을 생성하여 각각 C의 i,j를 계산하도록 했을 때
![alt text](image-4.png)

##### 타일링
나이브한 방식에서, 글로벌 메모리 접근이 비효율적이기에 로컬 메모리를 타일링하여 재사용하여 성능을 개선
![alt text](image-5.png)

##### 타일링 + 마이크로 타일링
개별 스레드들의 레지스터 재사용성을 개선하기 위해 하나의 스레드가 여러 개의 C를 계산하도록 변경
![alt text](image-6.png)
