# HPC HW1 report 
**2021-18641 이하동**

## problem 1.1
**a)**  
stdio.h -> /usr/include/stdio.h, 875 Lines
![alt text](image.png)
math.h -> /usr/include/math.h, 1341 Lines
![alt text](image-1.png)

**b)**  
![alt text](image-2.png)
![alt text](image-3.png)
![alt text](image-4.png)

**c)**  
scanf, printf, sqrt 의 실제 구현은 전처리 결과에 포함되지 않는다.
실제 구현은 외부 바이너리 파일(libc, libm 등)에 존재하며, 전처리 단계에서는 함수들의 선언부만이 포함된다. 
실제 구현은 preprocess가 아닌 linking 단계에서 결합된다.

## problem 1.2
![alt text](image-5.png)
**a)**  
gcc -c sqrt.c
-c 옵션은 컴파일까지만 수행하고 링크하지 않아서 sqrt.o라는 오브젝트 파일이 생성된다.

> "-c  Compile or assemble the source files, but do not link. The linking stage simply is not done. The ultimate output is in the form of an object file for each source file."

**b)**  
파일 형식:ELF 64-bit LSB relocatable, x86-64, version 1 (SYSV), not stripped  
(ELF relocatable object 파일 형식으로 생성됨.)  
방법: file sqrt.o를 이용

## problem 1.3
**a)**  
math.h에 선언된 sqrt 함수의 실제 구현은 libm 바이너리에 포함됨.  
이를 명시적으로 gcc의 인자로 포함시키지 않아 링크 단계에서 sqrt의 구현부를 찾지 못하여 에러가 발생함.  
해결방법은 -lm으로 libm을 명시적으로 링킹

**b)**  
![alt text](image-7.png)

## problem 2.1
**a)**  
+16의 32비트 2의 보수 체계에서의 표현법 = 00000000 00000000 00000000 00010000  
-16의 32비트 2의 보수 체계에서의 표현법은 = 11111111 11111111 11111111 11110000    
(+16의 비트 반전 시 11111111 11111111 11111111 11101111, +1 하면 11110000 )  
**b)**  
a가 signed int이고 음수이므로 arithmetic right shift(부호 비트를 유지)  
따라서 상위 두 비트로 1이 채워져 결과는  
11111111 11111111 111111111 1111100  
**c)**  
ua가 unsigned int이므로 logical right shift(0으로 채움)  
따라서 상위 두 비트로 0이 채워져 결과는  
00111111 11111111 11111111 11111100    
**d)**  
Arithmetic Shift: 부호 있는 정수에서 사용되며, 부호 비트를 유지하기 위해 상위 비트를 부호 비트로 채운다.  
Logical Shift: 부호 없는 정수에서 사용되며, 상위 비트를 무조건 0으로 채운다.

## problem 2.2
submitted with shcp-submit

## problem 3
**a)**  
![alt text](image-8.png)
sinfo는 Slurm 클러스터의 파티션(큐) 상태와 각 노드들의 사용 가능 상태를 보여주는 명령어이다. 출력이 같는 의미는 아래와 같다.
- PARTITION: 잡을 제출할 수 있는 큐 이름. 여기서는 class1 하나만 있음.
- AVAIL: 파티션의 사용 가능 상태. up = 사용 가능
- TIMELIMIT: 잡 하나가 최대로 쓸 수 있는 시간, 1분
- NODES: 해당 상태에 있는 노드 수.
- STATE: 노드 상태, alloc -> 모든 코어 사용 중, mix → 일부 코어 사용 중, idle → 노드 전체가 free 
- NODELIST: 해당 상태의 노드 이름들.  

현재 출력 결과는 class1 파티션이 사용 가능한 노드가 a01 - a11까지 있으며, 모든 노드에 대해 하나의 job은 1분의 시간제한을 가지며, a00-01노드는 코어가 모두 할당된 alloc state, a04노드는 일부 코어가 사용중인 mix state, 나머지는 완전히 빈 idle 상태임을 알 수 있다.

**b)**  
![alt text](image-9.png)  
squeue는 현재 클러스터에서 실행 중이거나 대기 중인 작업(job)들의 상태를 보여준다.

- JOBID: Slurm이 부여한 작업 ID (1648283_0 등, 하나의 Job array일 수 있음).
- PARTITION: 작업이 제출된 파티션 (P1).
- NAME: 작업 이름 (sample).
- USER: 작업 제출자 (gyeongje).
- ST: 상태 (R = Running).
- TIME: 실행된 시간 (4분 15초).
- NODES: 해당 작업이 점유하는 노드 수.
- NODELIST: 실제 실행 중인 노드 이름.

현재 출력 결과는 gyeongje라는 사용자가 sample이라는 이름의 Job array를 제출했고, 5개의 job이 동시에 실행 중이며, 각각 a04, a00, a01 노드에 배정되어 돌고 있음을 알 수 있다.

**c)**  
![alt text](image-10.png)
srun 은 Slurm에서 job을 노드에 올려 실행하는 명령어.  
-p class1: 실행할 파티션을 class1으로 지정.  
-N 2: 두 개의 노드를 할당받아 실행.  
hostname: 각 노드에서 자기 자신의 호스트 이름을 출력.

위 출력은 Slurm이 class1 파티션에 두 개의 노드 a02, a03를 배정해 주었고, 각 노드에서 hostname이 실행되어 그 이름이 출력된 것을 의미한다.  

**d)**  
![alt text](image-11.png)
![alt text](image-12.png)
lscpu는 cpu 정보를 출력하는 명령어로, lscpu만 입력할 시 로그인 노드의 cpu가, srun -p class1 -N 1 lscpu의 경우 계산 노드의 cpu 정보가 출력된다.  
두 노드의 하드웨어 구성이 다르기에 출력 결과도 달라지며, 구체적으로는 CPU의 개수, 모델, 스레드/소켓/코어, 캐시 사이즈 등이 다른 것을 확인할 수 있다.  
