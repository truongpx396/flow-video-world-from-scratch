"""Flow-Video-World-from-Scratch: the small library that grows with the course."""

import os
import sys

# Some Intel processors have special commands for 16-bit matrices, called AMX. On Windows, we saw
# them stop PyTorch 2.16 with "Illegal instruction" (Xeon 8573C, chapter 08). Without them, all is
# fine. PyTorch's math library reads this setting when it is first used.
if sys.platform == "win32":
    os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX512_CORE_BF16")
