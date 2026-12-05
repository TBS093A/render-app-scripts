"""xgpu node agent: registers a GPU node with the render-app backend and runs its attempts in containers.

Layout: ``protocol`` (wire format + HTTP client), pure logic (``progress``, ``attempt``, ``slots``),
I/O adapters (``runner``, ``transfer``, ``sysinfo``) and orchestration (``agent``).
"""

__version__ = "0.1.0"
