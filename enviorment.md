(base) yihan_tong@dell-PowerEdge-T640:~/nsga3drl$ echo "=== CPU ==="; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket"
=== CPU ===
(base) yihan_tong@dell-PowerEdge-T640:~/nsga3drl$ echo "=== MEM ==="; free -h | head -2
=== MEM ===
              总计         已用        空闲      共享    缓冲/缓存可用
内存：       251Gi        24Gi       102Gi        28Mi       124Gi   224Gi
(base) yihan_tong@dell-PowerEdge-T640:~/nsga3drl$ echo "=== OS ==="; cat /etc/os-release | grep PRETTY
=== OS ===
PRETTY_NAME="Ubuntu 20.04.6 LTS"
(base) yihan_tong@dell-PowerEdge-T640:~/nsga3drl$     echo "=== GPU ==="; (nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "NO_GPU_OR_NO_DRIVER")
=== GPU ===
NVIDIA A100 80GB PCIe, 81920 MiB
NVIDIA A100 80GB PCIe, 81920 MiB
(base) yihan_tong@dell-PowerEdge-T640:~/nsga3drl$     echo "=== ENV ==="; conda run -n nsga3drl python -c "import sys,numpy,scipy,torch; print(sys.version.split()[0], numpy.__versio
> 
base) yihan_tong@dell-PowerEdge-T640:~/nsga3drl$ lscpu | head -20
架构：                                x86_64
CPU 运行模式：                        32-bit, 64-bit
字节序：                              Little Endian
Address sizes:                        46 bits physical, 48 bits virtual
CPU:                                  96
在线 CPU 列表：                       0-95
每个核的线程数：                      2
每个座的核数：                        24
座：                                  2
NUMA 节点：                           2
厂商 ID：                             GenuineIntel
CPU 系列：                            6
型号：                                85
型号名称：                            Intel(R) Xeon(R) Gold 6240R CPU@ 2.40GHz
步进：                                7
CPU MHz：                             1124.288
CPU 最大 MHz：                        4000.0000
CPU 最小 MHz：                        1000.0000
BogoMIPS：                            4800.00
虚拟化：                              VT-x
(base) yihan_tong@dell-PowerEdge-T640:~/nsga3drl$ conda run -n nsga3drl python -c "import sys; print(sys.version)"
3.11.9 | packaged by conda-forge | (main, Apr 19 2024, 18:36:13) [GCC 12.3.0]
(base) yihan_tong@dell-PowerEdge-T640:~/nsga3drl$     conda run -n nsga3drl python -c "import numpy, scipy, torch; print(numpy.__version__, scipy.__version__, torch.__version__)"
1.26.4 1.11.4 2.2.2