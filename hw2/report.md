# HPC HW2 report 
**2021-18641 이하동**

## problem 1
srun -p class1 -N 1 lscpu로 계산 노드의 cpu 정보를 가져옴.

**a)**  
Intel(R) Xeon(R) Silver 4216 CPU

**b)**  
2

**c)**  
base clock frequency: 2.10GHz
boost clock frequency: 3.20GHz
- 일반적인 작업에 대해 모든 코어에 대한 최소 frequency를 안정적으로 보장하기 위해 base clock frequency를 정의하고, 일시적으로 부하가 큰 상황에 대해 추가 발열과 전력을 감수한 채로 더 높은 퍼포먼스를 제공하기 위해 boost clock frequency를 정의.
- 큰 부하가 주어졌으며 동시에 충분한 전력 및 냉각이 제공되는 상태일 때 boost clock frequency로 동작한다.

**d)**  
\# of Physical cores = Cores per socket = 16  
\# of Logical cores = Cores per socket * Threads per core = 16 * 2  = 32 

CPU의 FP32 theoretical peak performance은 FP32 연산 유닛에 대한 것이고, 이는 물리 코어 단위로 존재하기 때문에, 물리 코어 개수를 사용해야 한다. 

**e)**  
- Intel 공식 홈페이지에 따르면 a)의 cpu에서 코어 당 AVX512 FMA 유닛은 1개이다.
- AVX512 FMA 유닛의 벡터 폭이 512bit이므로, 한 번에 16개의 FP32 데이터를 처리한다.
- FMA instruction은 a*b+c를 한 단위로 처리한다. (2 FLOPs/instruction) 

따라서 하나의 코어가 한 clock cycle에 처리하는 FP32 연산량은
1 * 16 * 2 = 32 FLOPs (FLOPs/cycle)

**f)**  
2개의 소켓, 소켓 당 16개의 core, core 당 32 FLOPs/cycle, base clock frequency = 2.10GHz 이므로

2 * 16 * 32 * 2.10 GFLOPS = 2150.4 GFLOPS 

## problem 2

#### 병렬화 방식
- pthread 간의 data race condition을 방지하기 위해 하나의 C[i][j]를 하나의 스레드가 계산하도록 한다. 
    - A와 B는 read-only이므로 lock이 불필요.
    - C에 대해서는 하나의 요소에 하나의 스레드만이 접근하므로 lock이 불필요.
    - pthread 간의 동기화가 없어 오버헤드가 최소화됨.
- Spatial locality를 위해 행렬 곱 연산을 블록 단위로 분할하고, 블록을 스레드마다 균등하게 분배하였다. 블록 크기는 64*64로, 4096 * 4 = 16 KB로 L1캐시 사이즈가 1MiB에 충분히 들어감.
- 성능 최적화를 위해 B를 전치(transpose)하여 스레드 인자로 전달, 곱셈 시 연속된 메모리 접근 및 vectorize를 함.
- 계산 루프 내부에서는 AVX2 벡터 명령어를 활용하여 FP32에 대한 FMA연산을 8개씩 병렬로 수행하였다.

#### 스레드 개수에 따른 성능 측정
![alt text](image.png)
```
| Threads | GFLOPS   |
|---------|----------|
| 1       | 12.102   |
| 2       | 22.488   |
| 3       | 32.284   |
| 4       | 43.217   |
| 5       | 50.750   |
| 6       | 58.487   |
| 7       | 67.366   |
| 8       | 74.785   |
| 9       | 82.314   |
| 10      | 89.400   |
| 11      | 95.133   |
| 12      | 102.861  |
| 13      | 109.679  |
| 14      | 113.901  |
| 15      | 118.129  |
| 16      | 121.231  |
| 24      | 115.249  |
| 32      | 138.044  |
| 40      | 141.556  |
| 48      | 132.321  |
| 56      | 140.050  |
| 64      | 167.725  |
| 80      | 158.345  |
| 96      | 153.183  |
| 112     | 148.803  |
| 128     | 179.355  |
| 160     | 154.600  |
| 192     | 154.854  |
| 224     | 147.168  |
| 256     | 175.620  |
```
- 초기 구간 1~16까지는 선형적인 성능 증가가 관찰됨.
- 그 후에도 스레드 개수에 따른 성능의 진동이 나타났으나 확실한 증가추세는 32개까지 나타났다고 볼 수 있다.
- 실제 피지컬 코어의 개수가 2*16 = 32개라는 점에서 스레드 32개까지 단조증가가 나타난 것은 core scaling으로 볼 수 있다.
- 그 이후에도 스레드 개수에 따라 성능의 진동이 위아래로 일어난 이유는 하이퍼스레딩에 따른 idle time의 감소, 메모리 병목의 한계, 스레드 관리의 오버헤드 및 컴퓨팅 환경이 복합적으로 작용한 것으로 보임. 

#### 이론적 peak performance과의 비교 및 개선방안
- 위에서 완측된 peak performance는 175.620 GFLOPS였다. (256 threads)
- 이는 Problem 1에서 계산한 이론적 peak performance (2150.4 GFLOPS) 대비 8.1% 정도였다.
- 개선방안은 다음과 같다.
    - Makefile 상의 -mno-avx512f 플래그로 인해 CPU 물리 코어에 있는 AVX-512에 대한 instruction을 사용할 수 없었고, 256bit 단위의 병렬화만이 가능하였다. 만약 AVX-512에 대한 instruction을 사용할 수 있었다면 더 성능이 개선되었을 것으로 보임
    - 이론적인 FLOPS는 메모리 병목을 고려하지 않았으나, 실제 구동 환경은 메모리 bandwidth 병목이 존재하며 캐시가 아닌 DRAM으로만 내려가도 많은 사이클을 소모하게 됨. 따라서 캐시를 더 효율적으로 재사용할 수 있게 Block을 더 최적화할 필요가 있다. 




