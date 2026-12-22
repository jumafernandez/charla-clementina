"""Carga Llama 3.1 8B en un tile sin entrenar e imprime la memoria de GPU y el tiempo de carga.
Uso:  python demo_memoria_llama.py [bf16|4bit]      (ruta del modelo en la variable MODEL_PATH)
"""
import os, sys, time
import torch
from transformers import AutoModelForCausalLM

modo = sys.argv[1] if len(sys.argv) > 1 else "bf16"
ruta = os.environ["MODEL_PATH"]
GB = 1024**3

extra = {}
if modo == "4bit":
    from transformers import BitsAndBytesConfig
    extra["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)

print(f"Dispositivos visibles: {torch.xpu.device_count()} ({torch.xpu.get_device_name(0)})", flush=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(ruta, torch_dtype=torch.bfloat16, device_map="xpu:0", **extra)
torch.xpu.synchronize()
print(f"Modo {modo}: cargado en {time.time() - t0:.1f} s")
print(f"memory_allocated:     {torch.xpu.memory_allocated() / GB:.2f} GB")
print(f"max_memory_allocated: {torch.xpu.max_memory_allocated() / GB:.2f} GB")
print(f"memory_reserved:      {torch.xpu.memory_reserved() / GB:.2f} GB")
print(f"Total del tile:       {torch.xpu.get_device_properties(0).total_memory / GB:.1f} GB", flush=True)

