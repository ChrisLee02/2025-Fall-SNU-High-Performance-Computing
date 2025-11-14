# HPC HW5 report 
**2021-18641 이하동**

## problem 1
#### 병렬화 방식  
- 단일 GPU 상에서 CUDA를 이용해 행렬 곱 C = A × B (M×K, K×N)을 계산
- 2차원 블록 구조 하에서 공유 메모리로 A, B를 가져온 뒤 블록의 스레드가 행렬곱을 누적
- 타일링 및 각 스레드가 마이크로 타일을을 담당하도록 구현하였다
- 타일을 fetch하는 코드에서 float4 자료형을 이용하여 load를 병렬화

#### 최적화를 위한 방법 및 고려사항 
##### 공유 메모리 타일링
- A_Tile, B_Tile에 32×32 크기의 서브 블록을 공유 메모리에 로드한다.
- 동일 타일 내에서 여러 번 재사용되는 데이터를 글로벌 메모리에서 매번 읽지 않고 공유 메모리에서 읽어, 글로벌 메모리 대역폭 사용량을 줄인다.

##### 마이크로 타일링(레지스터 블로킹)
- 각 스레드가 C의 4×8 원소(accum[4][8])를 레지스터에 유지하면서 계산한다.
- 동일한 A_Tile, B_Tile 값을 사용해 여러 C 원소를 한 번에 업데이트하여, 레지스터 재사용성을 극대화하고 연산당 메모리 접근 비율을 줄였다.
- 각 스레드가 32개의 C 원소를 담당하므로 32×32 전체 타일을 32개의 스레드로 채울 수 있으며, 1 warp가 32 스레드로 구성되므로 효율적이다.

##### 벡터화된 글로벌 메모리 접근 (float4)
- 글로벌 메모리에서 A, B를 로드할 때 float4 형태로 4개 원소를 한 번에 읽고 쓴다.
- 하나의 스레드가 4개 연속된 열을 담당하게 하여 coalesced access를 유도한다.

##### 루프 언롤링
- 내부 내용이 단순한 루프에 대해서, 루프를 언롤링하는 것이 더 효율적
- #pragma unroll을 사용하여 루프 오버헤드를 줄이고 컴파일러가 레지스터 및 연산 스케줄링을 더 잘 할 수 있게 한다.

##### 타일 크기와 스레드 구성 선택
- TILE_SIZE = 32, MICRO_TILE_M = 4, MICRO_TILE_N = 8로 설정하여
- 스레드 수: 32 (1 warp)
- 각 스레드의 작업량: 32개의 C 요소

##### 메모리 복사
- B 행렬의 경우 일반적으로 상수 배열인 경우가 많으며 (AI의 경우 weight) 따라서 1회만 fetch 후 재사용
- A 행렬도 재사용하면 속도가 빨라지나, 일반적인 AI 추론 상황에서 바뀌는 경우가 많기에 재사용하지 않음.

#### matmul_single.cu의 각 부분에 대한 설명 (CUDA API 리스팅 및 각 API 설명)
##### matmul initialize
- 역할: CUDA 디바이스를 확인하고, 단일 GPU에서 사용할 디바이스 메모리를 할당한다.
- 흐름:
    - cudaGetDeviceCount로 사용 가능한 GPU 수를 확인한다.
    - 하나 이상의 GPU가 존재하는지 검사하고, 없으면 프로그램을 종료한다.
    - a_d, b_d, c_d에 대해 cudaMalloc으로 각각 M×K, K×N, M×N 크기의 디바이스 메모리를 할당한다.
    - B 캐시 포인터와 차원 정보를 초기화한다.

##### matmul
- 역할: 단일 GPU에서 matmul_kernel을 호출하고, 호스트와 디바이스 간 데이터를 전송한다.
- 흐름:
    - cached_B_ptr, cached_B_K, cached_B_N을 이용하여 이전 호출과 B, K, N이 동일한지 확인한다.
    - need_upload_B가 참일 때만 B를 디바이스로 복사하고, 그렇지 않을 때는 기존 디바이스 B 버퍼를 재사용한다.
    - A 전체를 매 호출마다 cudaMemcpy를 통해 a_d로 복사한다. (H→D)
    - need_upload_B일 경우, B 전체를 b_d로 복사한다. (H→D)
    - blockDim, gridDim을 설정한 뒤 matmul_kernel을 런치한다.
    - cudaDeviceSynchronize로 커널 종료를 기다린 후, c_d에서 C로 결과를 복사한다. (D→H)
##### matmul finalize
- 역할: 디바이스에서 사용한 메모리를 해제한다.
- 흐름:
    - cudaFree(a_d), cudaFree(b_d), cudaFree(c_d)를 호출하여 디바이스 메모리를 반환한다.

##### matmul_single.cu에서 사용한 주요 CUDA API와 설명
- cudaGetDeviceCount
    - 시스템에 장착된 CUDA 지원 GPU의 개수를 가져온다.
- cudaMalloc
    - 지정한 크기만큼 디바이스 메모리를 할당하고, 디바이스 포인터를 반환한다.
- cudaMemcpy
    - 호스트와 디바이스 간 또는 디바이스 간 메모리 복사를 수행한다.
    - cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost 등의 방향 플래그를 사용한다.
- cudaDeviceSynchronize
    - 현재 디바이스에서 실행 중인 모든 작업(커널, 비동기 복사 등)이 완료될 때까지 호스트를 블록한다.
- cudaFree
    - cudaMalloc으로 할당한 디바이스 메모리를 해제한다.

#### OpenCL에 비해 CUDA의 장점 1문장, CUDA에 비해 OpenCL의 장점 1문장 
- OpenCL에 비한 CUDA의 장점: NVIDIA GPU에 특화된 생태계와 라이브러리, 비교적 단순한 API와 툴체인 덕분에 고성능 최적화를 빠르게 구현하고 디버깅하기 쉽다.
- CUDA에 비한 OpenCL의 장점: 특정 벤더에 종속되지 않고 다양한 GPU 및 CPU, 기타 가속기에서 동일한 코드 기반으로 실행 가능하므로, 이식성과 하드웨어 선택의 자유도가 높다.

#### 자신이 적용한 최적화 방식을 정리하고, 각각에 대한 성능 실험 결과. 
- 공유 메모리 타일링, 마이크로 타일링, 글로벌 메모리의 벡터접근, 루프 언롤링 등의 최적화를 적용
- 타일 크기에 대한 성능 실험  
16 * 16
![alt text](image.png)
32 * 32
![alt text](image-1.png)
64 * 64
![alt text](image-2.png)
72 * 72
![alt text](image-3.png)

64 * 64에서 최적의 성능을 가짐
- 마이크로 타일에 대한 성능 실험
2 * 2
![alt text](image-4.png)
4 * 4
![alt text](image-5.png)
8 * 8 
![alt text](image-6.png)
4 * 8
![alt text](image-8.png)
8 * 4
![alt text](image-7.png)

타일 크기 64 * 64에 대해, 8 * 4의 마이크로 타일이 최적의 성능을 가짐.

- 벡터 접근의 경우 그 결과가 명백하여 생략
- 루프 언롤링을 일괄적으로 주석처리하였음에도 성능 저하는 미비 (4727 GFLOPS)

## problem 2
#### 병렬화 방식  

#### 최적화를 위한 방법 및 고려사항 

#### matmul_multi.cu의 각 부분에 대한 설명 (CUDA API 리스팅 및 각 API 설명)

#### 자신이 적용한 최적화 방식을 정리하고, 각각에 대한 성능 실험 결과. 