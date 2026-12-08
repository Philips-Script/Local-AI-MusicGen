import os
import torch
from datetime import datetime
from transformers import AutoProcessor, MusicgenForConditionalGeneration
import scipy.io.wavfile

# 1. 定义提示词池
prompts = [
    "canon rock, distorted electric guitar, fast rock drums, energetic, 190 bpm, instrumental",
    "canon in D major, electronic dance, DJ remix, heavy bass, upbeat",
    "japanese anime opening, upbeat, sweet female vocal, cheerful",
    "epic orchestral, cinematic, dramatic"
]
prompt = prompts[datetime.now().day % len(prompts)]

print(f"正在加载模型，提示词: {prompt}...")
# 2. 加载模型
processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")

# 3. 生成音频 (开启采样模式提升音质)
inputs = processor(text=[prompt], padding=True, return_tensors="pt")
# 增加 do_sample=True 和 temperature 参数让音乐更好听
audio_values = model.generate(**inputs, max_new_tokens=1500, do_sample=True, temperature=1.0)

# 4. 保存为 WAV 文件
filename = f"music_{datetime.now().strftime('%Y%m%d')}.wav"
sample_rate = model.config.audio_encoder.sampling_rate

# 提取数据并转换为 numpy，确保数据在 CPU 上
audio_data = audio_values[0, 0].cpu().numpy()

# 写入文件
scipy.io.wavfile.write(filename, rate=sample_rate, data=audio_data)
print(f"音频已生成: {filename}")
