import os
import asyncio
import json
import websockets
import aiohttp
import GPUtil
import psutil
from typing import Dict, Optional
from dotenv import load_dotenv

# Załaduj zmienne środowiskowe
load_dotenv()

# Konfiguracja
BACKEND_MASTER_URL = os.getenv("BACKEND_MASTER_URL", "http://localhost:9090")
SERVER_TOKEN = os.getenv("SERVER_TOKEN")

class ServerWorker:
    def __init__(self):
        self.server_id = None
        self.server_info = None
        self.current_task = None
        self.is_processing = False
        self.health_websocket = None
        self.task_websocket = None
        self.notifications_websocket = None

    def get_gpu_info(self) -> list:
        """Pobiera informacje o GPU."""
        gpus = GPUtil.getGPUs()
        gpu_info = []
        for gpu in gpus:
            gpu_info.append({
                "name": gpu.name,
                "memory": gpu.memoryTotal
            })
        return gpu_info

    def get_cpu_info(self) -> Dict:
        """Pobiera informacje o CPU."""
        return {
            "name": psutil.cpu_freq().current if psutil.cpu_freq() else "Unknown",
            "logical_cores": psutil.cpu_count(logical=True),
            "physical_cores": psutil.cpu_count(logical=False),
            "frequency": psutil.cpu_freq().current if psutil.cpu_freq() else None
        }

    def get_ram_info(self) -> str:
        """Pobiera informacje o RAM."""
        ram = psutil.virtual_memory()
        return f"{round(ram.total / 1024**3, 2)}GB"

    async def update_server_info(self):
        """Aktualizuje informacje o serwerze w backendzie."""
        server_data = {
            "gpu": self.get_gpu_info(),
            "cpu": self.get_cpu_info(),
            "ram": self.get_ram_info()
        }

        async with aiohttp.ClientSession() as session:
            headers = {"Authorization": f"Bearer {SERVER_TOKEN}"}
            async with session.put(
                f"{BACKEND_MASTER_URL}/servers/{self.server_id}/self",
                json=server_data,
                headers=headers
            ) as response:
                if response.status == 200:
                    self.server_info = await response.json()
                else:
                    print(f"Błąd podczas aktualizacji informacji o serwerze: {response.status}")

    async def send_health_metrics(self):
        """Wysyła metryki zdrowia serwera przez WebSocket."""
        while True:
            if self.health_websocket:
                metrics = {
                    "gpu": self.get_gpu_info(),
                    "cpu": self.get_cpu_info(),
                    "ram": self.get_ram_info()
                }
                await self.health_websocket.send(json.dumps(metrics))
            await asyncio.sleep(1)

    async def process_task(self, task_data: Dict):
        """Przetwarza otrzymany task."""
        self.is_processing = True
        try:
            if task_data["task_type"] == "AI":
                await self.process_ai_task(task_data)
            elif task_data["task_type"] == "3D":
                await self.process_3d_task(task_data)
        finally:
            self.is_processing = False
            self.current_task = None

    async def process_ai_task(self, task_data: Dict):
        """Przetwarza task typu AI."""
        if self.server_info["worker_type"] == "MASTER":
            cmd = [
                "torchrun",
                f"--nnodes={task_data['params'].get('min_servers_count', 1)}:{task_data['params'].get('max_servers_count', 1)}",
                f"--nproc_per_node={task_data['params'].get('nproc_per_node', 1)}",
                f"--rdzv_backend={task_data['params'].get('master_backend', 'c10d')}",
                f"--rdzv_endpoint={task_data['params'].get('master_ip', 'localhost')}:{task_data['params'].get('master_port', '29500')}",
                "train.py"
            ]
        else:  # SLAVE
            cmd = [
                "torchrun",
                f"--nnodes={task_data['params'].get('min_servers_count', 1)}:{task_data['params'].get('max_servers_count', 1)}",
                f"--nproc_per_node={task_data['params'].get('nproc_per_node', 1)}",
                f"--rdzv_endpoint={task_data['params'].get('master_ip', 'localhost')}:{task_data['params'].get('master_port', '29500')}",
                "train.py"
            ]

        await self.run_task_process(cmd, task_data)

    async def process_3d_task(self, task_data: Dict):
        """Przetwarza task typu 3D."""
        cmd = [
            "blender",
            "-b",
            f"3D_MODELS/{task_data['params'].get('model_name')}",
            "--render-output",
            f"$(pwd)/3D_RENDERS/{task_data['params'].get('render_name')}",
            "--python",
            "$(pwd)/enable_gpu.py"
        ]
        await self.run_task_process(cmd, task_data)

    async def run_task_process(self, cmd: list, task_data: Dict):
        """Uruchamia proces taska i wysyła logi przez WebSocket."""
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )

        async def read_stream(stream, name):
            while True:
                line = await stream.readline()
                if not line:
                    break
                line = line.decode().strip()
                print(f"[{name}] {line}")
                
                # Aktualizuj task w MongoDB i wysyłaj przez WebSocket
                if self.task_websocket:
                    task_update = {
                        **task_data,
                        "progress": self.extract_progress(line, task_data["task_type"]),
                        "logs": line
                    }
                    await self.task_websocket.send(json.dumps(task_update))

        stdout_task = asyncio.create_task(read_stream(process.stdout, "STDOUT"))
        stderr_task = asyncio.create_task(read_stream(process.stderr, "STDERR"))

        await process.wait()
        await stdout_task
        await stderr_task

    def extract_progress(self, log_line: str, task_type: str) -> float:
        """Ekstrahuje postęp z linii logu w zależności od typu taska."""
        if task_type == "AI":
            # Przykładowy regex dla AI training
            import re
            progress_match = re.search(r"progress: (\d+\.?\d*)%", log_line)
            if progress_match:
                return float(progress_match.group(1)) / 100
        elif task_type == "3D":
            # Przykładowy regex dla 3D rendering
            import re
            progress_match = re.search(r"Fra:(\d+)/(\d+)", log_line)
            if progress_match:
                current, total = map(int, progress_match.groups())
                return current / total
        return 0.0

    async def connect_to_backend(self):
        """Nawiązuje połączenie z backendem i inicjalizuje WebSockety."""
        # Połączenie z WebSocket dla metryk zdrowia
        self.health_websocket = await websockets.connect(
            f"{BACKEND_MASTER_URL.replace('http', 'ws')}/servers/ws/health/{self.server_id}",
            extra_headers={"Authorization": f"Bearer {SERVER_TOKEN}"}
        )

        # Połączenie z WebSocket dla tasków
        self.task_websocket = await websockets.connect(
            f"{BACKEND_MASTER_URL.replace('http', 'ws')}/servers/ws/tasks/{self.server_id}",
            extra_headers={"Authorization": f"Bearer {SERVER_TOKEN}"}
        )

        # Połączenie z WebSocket dla notyfikacji
        self.notifications_websocket = await websockets.connect(
            f"{BACKEND_MASTER_URL.replace('http', 'ws')}/tasks/ws/notifications",
            extra_headers={"Authorization": f"Bearer {SERVER_TOKEN}"}
        )

    async def handle_notifications(self):
        """Obsługuje notyfikacje o nowych taskach."""
        while True:
            if self.notifications_websocket:
                try:
                    message = await self.notifications_websocket.recv()
                    if not self.is_processing:
                        # Pobierz task z backendu
                        async with aiohttp.ClientSession() as session:
                            headers = {"Authorization": f"Bearer {SERVER_TOKEN}"}
                            async with session.post(
                                f"{BACKEND_MASTER_URL}/tasks/pop",
                                headers=headers
                            ) as response:
                                if response.status == 200:
                                    task_data = await response.json()
                                    self.current_task = task_data
                                    await self.process_task(task_data)
                except Exception as e:
                    print(f"Błąd podczas obsługi notyfikacji: {e}")
            await asyncio.sleep(1)

    async def run(self):
        """Główna pętla aplikacji."""
        try:
            # Aktualizuj informacje o serwerze
            await self.update_server_info()

            # Połącz się z backendem
            await self.connect_to_backend()

            # Uruchom zadania asynchroniczne
            health_task = asyncio.create_task(self.send_health_metrics())
            notifications_task = asyncio.create_task(self.handle_notifications())

            # Czekaj na zakończenie zadań
            await asyncio.gather(health_task, notifications_task)

        except Exception as e:
            print(f"Błąd podczas uruchamiania serwera: {e}")

if __name__ == "__main__":
    worker = ServerWorker()
    asyncio.run(worker.run())