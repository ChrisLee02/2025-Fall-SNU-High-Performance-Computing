# HPC HW3 report 
**2021-18641 이하동**

## problem 1

#### 병렬화 방식
- 과제 2번에서와 동일한 방식을 사용, B행렬을 전치한 후 ij루프를 블록화하고 k루프를 simd로 최적화하였다.
- B행렬 전치에서도 #pragma omp parallel for collapse(2) num_threads(num_threads)를 통해 병렬화
- 이전 과제에서는 1중 루프를 스레드마다 분배하고 이를 다시 ij루프의 블록으로 변환하는 트릭을 사용하였으나, openmp를 사용하기에 2중루프를 그대로 for collapse(2)로 병렬화하였음
- #pragma omp simd reduction(+ : sum)를 활용하여 k루프를 simd로 최적화하였음.

#### OpenMP에서 thread 생성
- 컴파일러  
    - #pragma omp parellel 등의 전처리 구문을 스레드 생성을 위한 런타임 호출 코드로 변환한다.
    - shared, private 변수 관리를 위해 스레드별로 복사본 생성하는 코드를 삽입
    - 동기화에 필요한 부분 (join 등)에 대해 런타임 호출 삽입 

- 런타임 시스템
    - 스레드 풀을 미리 생성해둔다
    - 메인 스레드가 스레드를 생성하는 런타임 호출을 하면, 스레드 풀의 워커 스레드들을 깨워 병렬 영역을 실행시킨다.
    - 워커 스레드들에게 작업을 분배한다.
    - 작업이 종료된 워커 스레드들을 다시 회수하여 재사용 가능하게 정리한다.

#### 스레드 개수에 따른 성능 측정
![alt text](image.png)

| Threads |   GFLOPS   |
|:--------:|:----------:|
|     1    |   12.455   |
|     2    |   24.192   |
|     3    |   35.739   |
|     4    |   47.484   |
|     5    |   58.393   |
|     6    |   67.842   |
|     7    |   78.825   |
|     8    |   88.975   |
|     9    |   99.156   |
|    10    |  109.396   |
|    11    |  120.879   |
|    12    |  131.158   |
|    13    |  140.859   |
|    14    |  150.801   |
|    15    |  160.812   |
|    16    |  159.809   |
|    24    |  205.484   |
|    32    |  202.756   |
|    40    |  290.211   |
|    48    |  269.285   |
|    56    |  237.595   |
|    64    |  168.362   |
|    80    |  194.202   |
|    96    |  197.672   |
|   112    |  202.576   |
|   128    |  194.047   |
|   160    |  209.343   |
|   192    |  207.637   |
|   224    |  203.484   |
|   256    |  213.113   |

- 초기 구간 1~16까지는 선형적인 성능 증가가 관찰됨.
- 구간이 다소 불연속적이긴 하나, 40 스레드까지도 선형적인 증가 추세를 유지하였음.
- 그 후부터는 스레드 개수가 증가함에 따라 성능이 점차 감소하다가 다시 200 GFLOPS로 수렴하는 것을 확인
- 실제 피지컬 코어의 개수가 2*16 = 32개라는 점에서 스레드 32개까지 단조증가가 나타난 것은 core scaling으로 볼 수 있다.
- 그 이후에도 40개까지 증가가 일어난 것은 논리 코어까지 활용하여 cpu의 idle time을 최소화한 것으로 볼 수 있다.
- 그 이후에 스레드 개수에 따라 성능의 진동이 위아래로 일어난 이유는 하이퍼스레딩에 따른 idle time의 감소, 메모리 병목의 한계, 스레드 관리의 오버헤드 및 컴퓨팅 환경이 복합적으로 작용한 것으로 보임. 
- 다만 openMP라는 라이브러리가 제공하는 최적화 덕분에, hw2 때보다 훨씬 더 많은 스레드를 유효하게 지원하는 것을 확인함.

#### OpenMP의 loop scheduling 분석
- **static**  
  - 반복문을 컴파일 시점에 균등하게 분배하여 각 스레드에 미리 할당
  - 스케줄링 오버헤드가 거의 없음. 연산량이 균등한 루프에 대해 효율적이다.
  - 반복마다 수행 시간이 다를 경우 부하 불균형이 발생

- **dynamic**  
  - 반복문을 작은 청크 단위로 나누고, 스레드가 청크를 끝낼 때마다 다음 청크를 런타임에 요청함
  - 부하 분산이 잘되어 연산량이 균등하지 않은 루프에 대해 효율적이다.  
  - 청크 요청이 런타임에 이뤄지므로 오버헤드가 존재한다.  

- **guided**
  - dynamic 방식과 유사하지만, chunk 크기를 점점 줄여가며 분배하는 방식임  
  - 초기에 큰 단위의 chunk를 각 스레드에 할당하고, 남은 작업량이 줄어들수록 chunk 크기도 작아짐. 즉, 초반엔 빠르게 많은 일을 분배하고 후반에는 세밀하게 부하를 조정
  - 스케줄링 오버헤드를 줄이면서도 동적 부하 분산이 가능함  

- 실험  
    - matmul.c에서, 행렬곱 연산을 수행하는 병렬 영역을 static, dynamic, guided로 각각 스케줄링하여 성능을 비교한다.
    ```
    #pragma omp parallel for collapse(2) num_threads(num_threads) schedule(dynamic)
    ```

    - 결과는 아래와 같다.
    - static 
    ![alt text](image-1.png)
    - dynamic
    ![alt text](image-2.png)
    - guided
    ![alt text](image-3.png)

    - static의 경우 낮은 성능이 명확히 드러났고, dynamic과 guided 사이의 차이는 크지 않았다.
    - static의 경우 iteration들에 대해서도 표준편차가 큰 것을 확인할 수 있다.


## problem 2

실험 방법 
- 우선 matmul.c 코드에서 B_T 전치를 제거하고, Blocking + ikj 접근을 통해 표준화한다. (기타 오버헤드를 제거하고 메모리 접근 패턴을 표준화)
- 이때 블럭 하나의 메모리 크기는 Footprint = 4*(BN * BM + BN * BK + BM * BK)로 계산 가능하다.
- 블럭 크기를 증가시켜서 Footprint 값에 따른 throughput을 기록, Footprint = cache size * 70%에서 캐시 포화로 인해 성능 변곡점이 올 것이므로 이를 통해 역산 가능


#### L1 캐시

```
#!/bin/bash

for i in {1..64}; do
    bk=$((i * 8))
    echo "Running with block size BK=$bk"
    srun --nodes=1 --exclusive numactl --physcpubind 0-31 ./main -v -t 1 -n 5 -M 32 -N 32 -K $bk 1024 1024 1024
done


#!/bin/bash

for i in {1..64}; do
    bk=$((i * 8))
    echo "Running with block size BK=$bk (2 threads on different cores)"
    OMP_PLACES=cores OMP_PROC_BIND=spread \
    srun --nodes=1 --exclusive numactl --physcpubind=0,1 \
        ./main -v -t 2 -n 5 -M 32 -N 32 -K $bk 1024 1024 1024
done
```

![alt text](image-5.png)
BK = 72에서 변곡점이 발견됨.  
4KB + 0.25KB * BK = 22KB, 32KB의 70%, L1 캐시의 사이즈가 32KB라고 추산

![alt text](image-6.png)
본 그래프에서 한 소켓 내의 두 코어에 스레드를 할당하였을 때도 스레드 당 Footprint의 변곡점이 바뀌지 않았으므로, private 캐시라고 볼 수 있다.

#### L2 캐시

```
# #!/bin/bash

for ((bk=32; bk<=512; bk+=16)); do
    echo "Running with block size BK=$bk"
    srun --nodes=1 --exclusive numactl --physcpubind 0-31 ./main -v -t 1 -n 5 -M 256 -N 256 -K $bk 2048 2048 2048
done


#!/bin/bash

for ((bk=32; bk<=512; bk+=16)); do
    echo "Running with block size BK=$bk (2 threads on different cores)"
    OMP_PLACES=cores OMP_PROC_BIND=spread \
    srun --nodes=1 --exclusive numactl --physcpubind=0,1 \
        ./main -v -t 2 -n 5 -M 256 -N 256 -K $bk 2048 2048 2048
done
```

![alt text](image-7.png)
마찬가지로
1MB의 70~80% 수준의 footprint에서 변곡점이 발견됨.
L2 캐시의 사이즈가 1MB라고 추산

![alt text](image-8.png)
그림 2에서 한 소켓 내의 두 코어에 스레드를 할당하였을 때도 스레드 당 Footprint의 변곡점이 바뀌지 않았으므로, private 캐시라고 볼 수 있다.

#### L3 캐시

```
# #!/bin/bash

for ((bk=64; bk<=1024; bk+=64)); do
    echo "Running with block size BK=$bk (2 threads on different cores)"
    OMP_PLACES=cores OMP_PROC_BIND=spread \
    srun --nodes=1 --exclusive numactl --physcpubind=0,1 \
        ./main -v -t 2 -n 3 -M 1024 -N 1024 -K $bk 4096 4096 4096
done

#!/bin/bash

for ((bk=64; bk<=1024; bk+=64)); do
    echo "Running with block size BK=$bk (2 threads on different cores)"
    OMP_PLACES=cores OMP_PROC_BIND=spread \
    srun --nodes=1 --exclusive numactl --physcpubind=0,1,2,3 \
        ./main -v -t 4 -n 3 -M 512 -N 512 -K $bk 4096 4096 4096
done
```

![alt text](image-9.png)
![alt text](image-10.png)

스레드가 2에서 4가 되었을 때, 스레드 당 변곡점인 Footprint 값이 감소한 것을 확인할 수 있다. 따라서 L3 캐시는 shared 캐시라고 볼 수 있다.

Footprint = 6MB 근처에서 변곡점을 갖고, 2 threads 이므로 12MB,
12MB = 17.14MB * 0.7 이므로 L3 캐시 사이즈를 17.14MB로 추산 가능

![alt text](image-4.png)
코어의 개수가 32개, 소켓의 개수가 2개이므로
- L1 data - 32KB (per core)
- L2 - 1MB (per core)
- L3 - 22MB (per socket)

L1, L2 캐시의 값은 정확히 추산되었으나, L3의 경우 다소 오차가 있었다.
캐시가 공유됨에 따라 스레드 간 간섭, conflict miss 등으로 인해 throughput이 더 일찍 꺾이는 것을 원인으로 추정해볼 수 있다.