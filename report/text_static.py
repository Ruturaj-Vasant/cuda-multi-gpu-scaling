"""Report sections that do not depend on measured numbers (introduction, survey, idea, references).
Each value is a list of ("h2"|"p"|"b", text) items consumed by make_report.py."""
from numbering import S

SURVEY = [
    ("p", "Work related to deciding between one and several GPUs falls into five categories. We describe what each "
          "category does, its strengths and weaknesses, and why it does not answer our question: <i>for a given "
          "program on a given commodity machine, is a second GPU worth it, how should the work be split, and how "
          "should the GPUs exchange data?</i>"),
    ("h2", "2.1 Predicting multi-GPU performance"),
    ("p", "Schaa and Kaeli [1] predict the execution time of a program on several GPUs, without writing the "
          "multi-GPU version, from single-GPU measurements and PCIe transfer models, and report about 11% average "
          "error over six applications. Spampinato et al. [2] extend the Hockney latency-bandwidth model [12] to "
          "multi-GPU Laplace solvers. Matz and Fr&ouml;ning [3] trace the memory accesses of partitioned kernels and "
          "derive how much data GPUs would have to exchange under different partitionings. Choi et al. [4] combine a "
          "roofline kernel model with a trace-driven network simulator for distributed GPU applications. "
          "<b>Strengths:</b> these models need little or no multi-GPU code. <b>Weaknesses:</b> [1, 2] target 2009-era "
          "hardware where every transfer went through the host; [3] counts bytes but does not predict time on real "
          "hardware; [4] needs traces and a simulator and targets supercomputers. None of them chooses the copy "
          "method or the work split, and none considers a GPU slowed down by other users."),
    ("h2", "2.2 Single-GPU performance models"),
    ("p", "Analytical models such as the MWP-CWP model of Hong and Kim [5] and the roofline model [6], and "
          "machine-learning predictors [7], estimate kernel time from memory and compute demand. They are accurate "
          "for one device and are the natural building block for our compute term, but they ignore host and "
          "inter-GPU transfers, which is exactly what decides the multi-GPU question."),
    ("h2", "2.3 Communication models and interconnect studies"),
    ("p", "The Hockney (alpha-beta) model [12], LogP [13] and LogGP [14] describe message cost with a latency and a "
          "bandwidth term. G&oacute;mez-Luna et al. [8] model asynchronous transfers and their overlap on consumer "
          "GPUs. Li et al. [9] measure PCIe, NVLink and NVSwitch on modern multi-GPU servers. These works measure "
          "or model links very well, but they do not connect link cost to the decision of how many GPUs an "
          "application should use. Our link term is an alpha-beta model fitted per copy method on each machine."),
    ("h2", "2.4 Multi-GPU programming systems and partitioned applications"),
    ("p", "Systems such as automatic multi-GPU kernel partitioning [10] and Groute [11] split work across all "
          "available GPUs, and application papers such as the multi-GPU merge sort of Tanasic et al. [15] design "
          "inter-GPU communication carefully for one algorithm. They show that communication design matters, but "
          "they always use all GPUs and assume the GPUs are equally fast; they do not ask whether the second GPU "
          "helps for a given input size or what to do when one GPU is shared."),
    ("h2", "2.5 Benchmark suites"),
    ("p", "Rodinia [16] and SHOC [17] provide many single-GPU kernels; Tartan [18] measures multi-GPU "
          "interconnects. None is organized by the characteristics that decide the multi-GPU question "
          "(independent work, intra-block sharing, sharing through global memory, host traffic). Our suite is "
          "organized exactly by these characteristics, as the project asks."),
    ("h2", "2.6 Why a new study is needed"),
    ("p", "Commodity multi-GPU machines (like the CIMS servers) have no NVLink, and their two GPUs often sit on "
          "different CPU sockets. On such machines the textbook advice (use direct peer-to-peer copies, split the "
          "work evenly) can be wrong, and GPUs are often shared with other users. We need a model that is cheap to "
          "set up (a few one-time probes per machine), that uses simple traits of the program, and that answers "
          "three practical questions at once: how many GPUs, which copy method, and how to split the work."),
]

REFERENCES = [
    "D. Schaa and D. Kaeli, \"Exploring the multiple-GPU design space,\" in Proc. IEEE International Parallel and Distributed Processing Symposium (IPDPS), 2009.",
    "D. G. Spampinato, A. C. Elster and T. Natvig, \"Modeling multi-GPU systems,\" in Parallel Computing: From Multicores and GPU's to Petascale (ParCo 2009), IOS Press, 2010.",
    "A. Matz and H. Fr&ouml;ning, \"Quantifying the NUMA behavior of partitioned GPGPU applications,\" in Proc. 12th Workshop on General Purpose Processing Using GPUs (GPGPU), 2019.",
    "J. Choi, D. F. Richards, L. V. Kale and A. Bhatele, \"End-to-end performance modeling of distributed GPU applications,\" in Proc. ACM International Conference on Supercomputing (ICS), 2020.",
    "S. Hong and H. Kim, \"An analytical model for a GPU architecture with memory-level and thread-level parallelism awareness,\" in Proc. International Symposium on Computer Architecture (ISCA), 2009.",
    "S. Williams, A. Waterman and D. Patterson, \"Roofline: an insightful visual performance model for multicore architectures,\" Communications of the ACM, 52(4), 2009.",
    "G. Wu, J. L. Greathouse, A. Lyashevsky, N. Jayasena and D. Chiou, \"GPGPU performance and power estimation using machine learning,\" in Proc. IEEE International Symposium on High Performance Computer Architecture (HPCA), 2015.",
    "J. G&oacute;mez-Luna, J. M. Gonz&aacute;lez-Linares, J. I. Benavides and N. Guil, \"Performance models for asynchronous data transfers on consumer graphics processing units,\" Journal of Parallel and Distributed Computing, 72(9), 2012.",
    "A. Li, S. L. Song, J. Chen, J. Li, X. Liu, N. R. Tallent and K. J. Barker, \"Evaluating modern GPU interconnect: PCIe, NVLink, NV-SLI, NVSwitch and GPUDirect,\" IEEE Transactions on Parallel and Distributed Systems, 31(1), 2020.",
    "J. Cabezas, L. Vilanova, I. Gelado, T. B. Jablin, N. Navarro and W. W. Hwu, \"Automatic parallelization of kernels in shared-memory multi-GPU nodes,\" in Proc. ACM International Conference on Supercomputing (ICS), 2015.",
    "T. Ben-Nun, M. Sutton, S. Pai and K. Pingali, \"Groute: an asynchronous multi-GPU programming model for irregular computations,\" in Proc. ACM Symposium on Principles and Practice of Parallel Programming (PPoPP), 2017.",
    "R. W. Hockney, \"The communication challenge for MPP: Intel Paragon and Meiko CS-2,\" Parallel Computing, 20(3), 1994.",
    "D. Culler, R. Karp, D. Patterson, A. Sahay, K. E. Schauser, E. Santos, R. Subramonian and T. von Eicken, \"LogP: towards a realistic model of parallel computation,\" in Proc. ACM Symposium on Principles and Practice of Parallel Programming (PPoPP), 1993.",
    "A. Alexandrov, M. F. Ionescu, K. E. Schauser and C. Scheiman, \"LogGP: incorporating long messages into the LogP model,\" in Proc. ACM Symposium on Parallel Algorithms and Architectures (SPAA), 1995.",
    "I. Tanasic, L. Vilanova, M. Jord&agrave;, J. Cabezas, I. Gelado, N. Navarro and W. Hwu, \"Comparison based sorting for systems with multiple GPUs,\" in Proc. 6th Workshop on General Purpose Processing Using GPUs (GPGPU), 2013.",
    "S. Che, M. Boyer, J. Meng, D. Tarjan, J. W. Sheaffer, S.-H. Lee and K. Skadron, \"Rodinia: a benchmark suite for heterogeneous computing,\" in Proc. IEEE International Symposium on Workload Characterization (IISWC), 2009.",
    "A. Danalis, G. Marin, C. McCurdy, J. S. Meredith, P. C. Roth, K. Spafford, V. Tipparaju and J. S. Vetter, \"The Scalable HeterOgeneous Computing (SHOC) benchmark suite,\" in Proc. 3rd Workshop on General-Purpose Computation on Graphics Processing Units (GPGPU-3), 2010.",
    "A. Li, S. L. Song, J. Chen, X. Liu, N. Tallent and K. Barker, \"Tartan: evaluating modern GPU interconnect via a multi-GPU benchmark suite,\" in Proc. IEEE International Symposium on Workload Characterization (IISWC), 2018.",
    "L. Page, S. Brin, R. Motwani and T. Winograd, \"The PageRank citation ranking: bringing order to the web,\" Technical Report, Stanford InfoLab, 1999.",
    "D. Chakrabarti, Y. Zhan and C. Faloutsos, \"R-MAT: a recursive model for graph mining,\" in Proc. SIAM International Conference on Data Mining (SDM), 2004.",
    "J. Leskovec and A. Krevl, \"SNAP Datasets: Stanford large network dataset collection,\" 2014.",
]


# ----------------------------------------------------------------------------- 3. Proposed Idea
# 3.1 (the kinds of GPU work, with its table) has numbers in it and is built by make_report.kinds_section().
IDEA_INTRO = [
    ("p", "Every parallel program has (1) work that can run independently, (2) data its parts must share, and (3) some "
          "computation per step; whether splitting it across GPUs pays depends on these three and on (4) the link the "
          "shared data must cross. Our idea has four parts. We sort GPU work into kinds by how it communicates "
          f"(Section {S['kinds']}); we write seven programs, one or two of each kind, that run the same kernels on one GPU "
          f"or several and check their answers (Section {S['programs']}); we give the GPUs several ways to exchange data, "
          f"inside a machine and across machines (Section {S['exchange']}); and we build a small analytical model that "
          "predicts, from kernel characteristics and a few measured numbers of the machine, whether more GPUs pay off, "
          f"and if so how to split the work and which copy method to use (Section {S['model']})."),
]

PROGRAMS = [
    ("p", "All seven programs follow one rule: the same kernels run on one GPU or on several, only the range of data "
          "each GPU owns changes, and each program checks its own answer. Every speedup in this report compares a "
          "program with itself on one GPU."),
    ("p", "<b>PageRank.</b> PageRank [19] repeats r<sub>new</sub>[v] = (1-d)/n + d(&Sigma;<sub>u&rarr;v</sub> r[u]/deg<sub>out</sub>(u) + D/n), "
          "where D is the rank held by vertices without out-edges. We store the graph as in-edge CSR (\"pull\"): "
          "each vertex reads the contributions x[u] = r[u]/deg<sub>out</sub>(u) of its in-neighbours. One warp "
          "handles one vertex: its 32 threads read the vertex's in-edges in parallel and add them with warp "
          "shuffles, so the index reads are coalesced while the reads of x are random gathers. A second kernel "
          "computes x for the next step and per-block partial sums of the dangling mass and of the change |r<sub>new</sub> - r|."),
    ("p", "<b>Splitting PageRank.</b> Each GPU owns a contiguous range of vertices and all of their in-edges, so "
          "the kernels are unchanged; only the range differs. By default the ranges hold equal numbers of edges; "
          "a split parameter gives GPU0 any fraction F of the edges. Every step, every GPU "
          "needs the whole vector x, but computes only its own slice, so after each step the GPUs swap their "
          "slices (4 bytes per owned vertex). The swap is the only traffic between GPUs. "
          "The CPU version (OpenMP, double precision) is the reference: every GPU run is compared with it. The "
          "same binary also converts SNAP edge lists and generates R-MAT graphs [20] of any size."),
    ("p", "<b>The benchmark suite.</b> Four programs form a suite built for the traits the course project lists, one "
          "program per trait. Each runs the same kernels on one or two GPUs "
          "and checks its answer: <b>Monte Carlo option pricing</b> (embarrassingly parallel, compute bound, one "
          "number exchanged per step; checked against the Black-Scholes price); <b>segmented prime sieve</b> "
          "(heavy sharing among the threads of a block through shared memory and shared-memory atomics; checked "
          "against known prime counts); <b>2D heat stencil</b> (threads share data through global memory, GPUs "
          "swap one halo row each way per step; the 1- and 2-GPU checksums must match); and <b>streaming</b> "
          "(every step moves a batch host&rarr;GPU&rarr;host, so host traffic dominates; with or without "
          "overlapping copies and compute)."),
    ("p", "<b>Two blind-test programs.</b> All-pairs n-body (every GPU needs every position each step) and data-parallel "
          "training of a small neural network (the GPUs sum their gradients each step) were added last, to test the "
          "model on programs it was not built from; they run only in the multi-machine program and are described with "
          f"their results (Sections {S['train']} and {S['nbody']}). The training program is our own CUDA code, not a "
          "framework (PyTorch and NCCL are not installed on the CIMS machines, where the course requires the project to "
          "run), and it measures time per step, not time to reach a given accuracy."),
]

EXCHANGE = [
    ("p", "<b>Inside one machine.</b> The two GPUs of a CIMS machine are joined only by PCIe, so a byte can travel "
          "through the CPU's memory (staged) or directly from one GPU to the other. PageRank and the heat stencil can "
          "use any of four interchangeable copy methods, and the method is one of the things we vary:"),
    ("b", "<b>plain</b>: GPU&rarr;pinned host buffer, then host&rarr;other GPU, each as one copy;"),
    ("b", "<b>chunk</b>: the same path cut into 4 MB pieces, so the GPU&rarr;host copy of piece i+1 overlaps the "
          "host&rarr;GPU copy of piece i (CUDA events order the pieces across the two GPUs);"),
    ("b", "<b>peer</b>: cudaMemcpyPeerAsync without enabling peer access, so the driver chooses the path;"),
    ("b", "<b>p2p</b>: cudaMemcpyPeerAsync with peer access enabled, i.e. direct PCIe peer-to-peer copies (only where "
          "the hardware allows it)."),
    ("p", "<b>Across machines.</b> To go beyond two GPUs we run the same kernels on several machines at once "
          "(multinode/mn.cu): one process per machine drives that machine's GPUs, and the processes form a ring of TCP "
          "connections. The machines work as equals: each talks only to its two neighbours in the ring and no central "
          "server collects or hands out data (this machine-level peer-to-peer design is separate from the GPU-to-GPU "
          "p2p copies above). PageRank exchanges x with a "
          "ring all-gather: in each of N-1 rounds every machine forwards one machine's block to the next, so each link "
          "carries (N-1)/N of the vector, and a round lasts as long as its biggest block. Inside a machine the slices go "
          "through host memory, which the network needs anyway. The heat stencil sends one row to each neighbouring machine "
          "and Monte Carlo one number; n-body uses the same all-gather as PageRank, and training a ring all-reduce "
          f"(Section {S['train']}). The work of each GPU is set by a weight per GPU, so a faster GPU can get more."),
]

MODEL = [
    ("p", "The model predicts, before the program is run, whether more GPUs pay off. "
          "<b>Inputs from the program</b> (kernel characteristics): the work per step and how it divides "
          "between GPUs (for PageRank: edges m<sub>k</sub> and vertices n<sub>k</sub> of each GPU, and the size of "
          "the gathered table, 4n bytes); the bytes each GPU sends per step (4n<sub>k</sub>); the number of "
          "steps K. <b>Inputs from the machine</b>, measured once per machine by two small probe programs and "
          "never by running the program: streaming bandwidth; the cost of one random gather as a function "
          "of table size (which captures the L2 cache); the cost of one warp-per-row task; the launch-plus-sync "
          "latency; the two-way swap time as a function of message size for each copy method; and the cost of "
          "starting a second GPU."),
    ("p", "<b>Form.</b> For N GPUs with work shares s<sub>k</sub>, the time per step is "
          "T<sub>N</sub> = c<sub>0</sub>(N) + max<sub>k</sub> C(s<sub>k</sub>) + X<sub>method</sub>(max<sub>k</sub> bytes<sub>k</sub>), "
          "where C is the compute time of one GPU's share, X the measured swap time, and c<sub>0</sub> the fixed "
          "per-step cost. A whole run costs S + (N-1)&middot;ctx + K&middot;T<sub>N</sub>, so a second GPU pays "
          "off only when K(T<sub>1</sub> - T<sub>2</sub>) &gt; ctx: the break-even number of steps is "
          "K* = ctx / (T<sub>1</sub> - T<sub>2</sub>). The model evaluates every configuration (1 GPU; 2 GPUs "
          "with each copy method and a range of splits) and returns the cheapest. A GPU that is shared with other "
          "work, a straggler, is handled by one more input, its slowdown factor &sigma;, which divides its rate; the best "
          "split then follows from making both GPUs finish at the same time."),
    ("p", "<b>The model across machines</b> keeps the form max<sub>k</sub> C<sub>k</sub> + X + L, with three changes. "
          "The compute of GPU k is the larger of its share of a measured single-GPU step on that GPU type and its busiest "
          f"warp's critical path (Section {S['pagerank']}). The exchange X uses a network probe, T(N, B) = (N-1)(&alpha; + B/&beta;), with "
          "B the biggest machine's block, computed from the exact vertex ranges the program will cut (an equal share of the "
          "edges can be a very unequal share of the vertices). L is the PCIe copy of each GPU's slice to and from the host. "
          "Because the model predicts any split, a search over the cut points gives a <i>model-guided split</i> that "
          "balances compute and traffic together, and changing &beta; alone answers the question how slow the link may be "
          "before more machines stop paying off."),
    ("p", "<b>Accuracy</b> is reported as the mean absolute percentage error (MAPE) of the predicted time per step, "
          "the fraction of cases where the model picks the truly fastest configuration, and the extra time "
          f"(regret) when it does not (Section {S['accuracy']})."),
]

# ----------------------------------------------------------------------------- 1. Introduction
INTRO = [
    ("p", "Servers with two or more GPUs are now common, from university clusters to rented cloud machines. "
          "Having a second GPU does not mean a program should use it. Splitting a program across GPUs adds work "
          "that a single GPU never does: starting a second GPU, moving data between the GPUs every step, and "
          "waiting for the slowest of them. Programmers usually decide by trial and error or use all GPUs by default."),
    ("p", "Whether splitting pays depends on four things. Three belong to the program: (1) how much of its work can run "
          "independently, (2) how much data its parts must share, and (3) how much it computes per step between two "
          "exchanges. The fourth belongs to the machine: (4) the link the shared data must cross. Programs differ most "
          "in the second point, so we sort GPU work by how it communicates: independent work, work that shares only with "
          "its neighbours, work in which every part needs every other part's results, work that combines its results "
          "and shares the sum (an all-reduce), and work dominated by copies between the CPU and the GPU "
          f"(Section {S['kinds']})."),
    ("p", "We study this on <i>commodity</i> machines: consumer GPUs rather than datacenter accelerators, joined inside a "
          "machine only by PCIe rather than NVLink, and between machines by ordinary 1 Gb/s Ethernet rather than "
          "InfiniBand. This is what a university lab or a small team has at hand, including the CIMS servers used in this "
          "course, whose two GPUs often sit on different CPU sockets. On such machines the standard advice can be wrong: "
          "we show that a direct GPU-to-GPU copy can be no faster than going through host memory, and that splitting the "
          "work into equal parts can be slower than an unequal split."),
    ("p", "We test seven programs, one or two of each kind. Four form a benchmark suite built for the traits the course "
          "project lists; PageRank also carries the detailed study of copy methods and work splits. Every speedup is "
          "measured against one GPU. A small analytical model, fed by the kernels' characteristics and a few numbers "
          "measured once per machine, answers before a run: <b>(1)</b> one GPU or several, <b>(2)</b> which copy "
          "method, <b>(3)</b> how to split the work."),
    ("p", "A split is only as fast as its slowest GPU, the <i>straggler</i>. On one machine we slow a GPU on purpose "
          "with other jobs, as on a shared server; across machines the older GPUs are permanent stragglers, so we split "
          "the work by each GPU's measured speed."),
    ("p", "Beyond one machine, the programs run on up to seven GPUs of four generations in four machines, and we slow "
          "the network on purpose to find how fast it must be for more machines to pay. The results follow the path of a "
          "byte: between two GPUs in one machine, between machines on one network, and over slower networks."),
]
