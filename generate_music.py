import os
import torch
from datetime import datetime
from transformers import AutoProcessor, MusicgenForConditionalGeneration

# 1. 定义提示词池（你可以随意扩充）
prompts = [
    "cyberpunk synthwave, electronic, upbeat",
    "lo-fi hip hop beat, relaxing, study music",
    "epic orchestral, cinematic, dramatic",
    "ambient space music, slow, atmospheric"
]
# 随机或按日期选择一个提示词
prompt = prompts[datetime.now().day % len(prompts)]

# 2. 加载模型（首次运行会下载，后续可配合 Actions 缓存）
print(f"正在加载模型，提示词: {prompt}")
processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")

# 3. 生成音频
inputs = processor(text=[prompt], padding=True, return_tensors="pt")
audio_values = model.generate(**inputs, max_new_tokens=512) # 生成约10-20秒音频

# 4. 保存为 WAV 文件
import scipy.io.wavfile
filename = f"music_{datetime.now().strftime('%Y%m%d')}.wav"
sample_rate = model.config.audio_encoder.sampling_rate
scipy.io.wavfile.write(filename, rate=sample_rate, data=audio_values[0, 0].cpu().numpy())
print(f"音频已生成: {filename}")
